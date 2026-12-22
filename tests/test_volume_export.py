from concurrent.futures import CancelledError
import json
from threading import Event
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import pytest
import tifffile

from neutron_imaging_gui.volume_export import save_volume_hdf5, save_volume_tiff


class _TrackedVolume:
    def __init__(self, values):
        self.values = values
        self.shape = values.shape
        self.dtype = values.dtype
        self.reads = []

    def __getitem__(self, key):
        assert isinstance(key[0], int)
        self.reads.append(key)
        return self.values[key]


class _ChunkedVolume(_TrackedVolume):
    chunks = (4, 2, 2)

    def __getitem__(self, key):
        assert isinstance(key[0], slice)
        self.reads.append(key[0])
        return self.values[key]


def _handle(run_dir, volume, **overrides):
    fields = dict(
        volume=volume, run_dir=run_dir, reconstruction_stage="volume-postprocessed-from-crop",
        volume_spacing_mm=(0.4, 0.25, 0.2), volume_index_origin=(7, 5, 12),
        volume_world_origin_mm=(4.5, -1.0, 0.15), recipe={},
        volume_metadata={"units": "inverse_mm", "volume_postprocessing": {
            "method": "median", "parameters": {"width": 3}, "source_stage": "volume-crop-example",
        }},
    )
    return SimpleNamespace(**{**fields, **overrides})


def test_stack_tiff_round_trip_reads_one_slice_at_a_time(tmp_path):
    source = np.arange(3 * 5 * 6, dtype=np.float64).reshape(3, 5, 6)
    volume = _TrackedVolume(source)
    handle = _handle(tmp_path, volume)
    progress = []
    output = tmp_path / "selected.tif"
    assert save_volume_tiff(handle, output, progress=lambda *event: progress.append(event)) == output
    with tifffile.TiffFile(output) as result:
        np.testing.assert_array_equal(result.asarray(), source)
        assert result.series[0].dtype == source.dtype
        assert result.series[0].axes == "ZYX"
        tags = result.pages[0].tags
        assert tags["XResolution"].value == (50, 1)
        assert tags["YResolution"].value == (40, 1)
        metadata = json.loads(tags["ImageDescription"].value)
        assert metadata["source_stage"] == handle.reconstruction_stage
        assert metadata["reconstruction_metadata"] == handle.volume_metadata
        assert metadata["volume_world_origin_mm"] == list(handle.volume_world_origin_mm)
        assert metadata["volume_index_origin"] == list(handle.volume_index_origin)
        assert metadata["voxel_spacing_mm"] == list(handle.volume_spacing_mm)
        assert not result.is_bigtiff
    assert volume.reads == [(z, slice(None), slice(None)) for z in range(3)]
    assert [message for _, message in progress] == [f"Exported slice {z}/3" for z in (1, 2, 3)]


def test_canceled_stack_preserves_destination_and_protects_inputs(tmp_path):
    raw = tmp_path / "acquisition.tif"
    raw.write_bytes(b"raw input")
    alias = tmp_path / "alias.tif"
    alias.hardlink_to(raw)
    volume = _TrackedVolume(np.ones((3, 5, 6), np.float32))
    handle = _handle(tmp_path, volume, recipe={"input": {"projection_files": [str(raw)]}})
    with pytest.raises(ValueError, match="input acquisition"):
        save_volume_tiff(handle, alias)
    checkpoints = tmp_path / "checkpoints"
    other = tmp_path / "data"
    other.mkdir()
    checkpoints.symlink_to(other, target_is_directory=True)
    with pytest.raises(ValueError, match="immutable checkpoints"):
        save_volume_tiff(handle, other / "overwrite.tif")
    assert volume.reads == []
    assert raw.read_bytes() == b"raw input"

    cancel = Event()
    output = tmp_path / "existing.tif"
    output.write_bytes(b"previous output")
    with pytest.raises(CancelledError):
        save_volume_tiff(handle, output, cancel_event=cancel, progress=lambda *_: cancel.set())
    assert output.read_bytes() == b"previous output"
    assert not list(tmp_path.glob(".volume-export-*"))


def test_large_volume_requests_bigtiff_without_materializing_it(tmp_path, monkeypatch):
    handle = _handle(tmp_path, SimpleNamespace(shape=(100, 8192, 8192), dtype=np.float32))
    options = []

    def imwrite(path, **kwargs):
        options.append(kwargs)
        path.write_bytes(b"test")

    monkeypatch.setattr(tifffile, "imwrite", imwrite)
    save_volume_tiff(handle, tmp_path / "large.tif")
    assert options[0]["bigtiff"] is True
    assert options[0]["shape"] == handle.volume.shape


def test_queued_export_does_not_replace_file_created_during_export(tmp_path):
    handle = _handle(tmp_path, _TrackedVolume(np.ones((3, 5, 6), np.float32)))
    output = tmp_path / "finished.tif"

    def progress(*_):
        if not output.exists():
            output.write_bytes(b"another export won the destination")

    with pytest.raises(FileExistsError):
        save_volume_tiff(handle, output, progress=progress, overwrite=False)
    assert output.read_bytes() == b"another export won the destination"
    assert not list(tmp_path.glob(".volume-export-*"))


@pytest.mark.parametrize("compression", ["lzw", "deflate"])
def test_compressed_ome_tiff_embeds_xyz_voxel_sizes(tmp_path, compression):
    if compression == "lzw":
        pytest.importorskip("imagecodecs")
    source = np.arange(5 * 5 * 6, dtype=np.float32).reshape(5, 5, 6)
    volume = _ChunkedVolume(source)
    handle = _handle(tmp_path, volume)
    output = save_volume_tiff(handle, tmp_path / "volume.ome.tif", compression=compression, ome=True)
    with tifffile.TiffFile(output) as result:
        assert result.series[0].axes == "ZYX"
        np.testing.assert_array_equal(result.asarray(), source)
        assert result.pages[0].compression.name == compression.upper()
        assert result.pages[0].tags["XResolution"].value == (50, 1)
        assert result.pages[0].tags["YResolution"].value == (40, 1)
        xml = ElementTree.fromstring(result.ome_metadata)
        pixels = xml.find(".//{*}Pixels")
        assert pixels is not None
        for axis, expected in zip("XYZ", (200, 250, 400)):
            assert float(pixels.get(f"PhysicalSize{axis}")) == expected
            assert pixels.get(f"PhysicalSize{axis}Unit") == "µm"
        entries = {entry.get("K"): json.loads(entry.text) for entry in xml.findall(".//{*}M")}
        assert entries["source_stage"] == handle.reconstruction_stage
        assert entries["volume_world_origin_mm"] == list(handle.volume_world_origin_mm)
    assert volume.reads == [slice(0, 4), slice(4, 5)]


@pytest.mark.parametrize("compression", [None, "gzip", "lzf"])
def test_chunked_hdf5_round_trip_with_calibrated_metadata(tmp_path, compression):
    h5py = pytest.importorskip("h5py")
    source = np.arange(5 * 5 * 6, dtype=np.float32).reshape(5, 5, 6)
    source.view(np.uint32)[0, 0, :3] = [0x80000000, 0x7fc12345, 0x7f800000]
    volume = _ChunkedVolume(source)
    handle = _handle(tmp_path, volume)
    path = tmp_path / "volume.h5"
    assert save_volume_hdf5(handle, path, compression=compression) == path
    with h5py.File(path) as result:
        dataset = result["volume"]
        assert dataset.compression == compression
        assert dataset.fletcher32
        assert dataset.chunks == (4, 5, 6)
        np.testing.assert_array_equal(dataset[:].view(np.uint32), source.view(np.uint32))
        assert tuple(dim.label for dim in dataset.dims) == ("z", "y", "x")
        assert dataset.attrs["axes"] == "ZYX"
        assert dataset.attrs["voxel_unit"] == "mm"
        assert dataset.attrs["source_stage"] == handle.reconstruction_stage
        assert json.loads(dataset.attrs["reconstruction_metadata"]) == handle.volume_metadata
        np.testing.assert_array_equal(dataset.attrs["voxel_spacing_mm"], (0.4, 0.25, 0.2))
        np.testing.assert_array_equal(dataset.attrs["voxel_spacing_um"], (400, 250, 200))
    assert volume.reads == [slice(0, 4), slice(4, 5)]


def test_canceled_hdf5_export_preserves_existing_output(tmp_path):
    pytest.importorskip("h5py")
    output = tmp_path / "existing.h5"
    output.write_bytes(b"previous output")
    handle = _handle(tmp_path, _ChunkedVolume(np.ones((5, 5, 6), np.float32)))
    cancel = Event()
    with pytest.raises(CancelledError):
        save_volume_hdf5(handle, output, progress=lambda *_: cancel.set(), cancel_event=cancel)
    assert output.read_bytes() == b"previous output"
    assert not list(tmp_path.glob(".volume-export-*"))
