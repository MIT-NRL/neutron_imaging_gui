"""Stream reconstructed volumes to scientific TIFF and HDF5 files."""

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import tifffile

from neutron_imaging_tools.workflow_runner import _cancel

from .exporting import protect_input_files


_SLAB_BYTES = 64 * 1024**2


def protect_volume_export(path, handle):
    """Keep output off the run's immutable checkpoints and original inputs."""
    checkpoints = (Path(handle.run_dir) / "checkpoints").resolve()
    if Path(path).expanduser().resolve().is_relative_to(checkpoints):
        raise ValueError("Choose a location outside the immutable checkpoints.")
    inputs = (handle.recipe or {}).get("input", {})
    protect_input_files((path,), (inputs.get(key, ()) for key in
                                 ("projection_files", "white_files", "dark_files")))


def volume_world_origin(handle):
    if handle.volume_world_origin_mm is not None:
        return handle.volume_world_origin_mm
    return tuple(index * spacing for index, spacing in
                 zip(handle.volume_index_origin, handle.volume_spacing_mm))


def _export_volume(handle):
    volume = handle.volume
    if volume is None or len(volume.shape) != 3 or min(volume.shape) < 1:
        raise ValueError("Open a reconstructed volume before exporting.")
    return volume


def _metadata(handle):
    return {
        "schema": "neutron-imaging-gui/volume-stack-v1",
        "axes": "ZYX",
        "source_run_dir": str(handle.run_dir),
        "source_stage": handle.reconstruction_stage,
        "voxel_spacing_mm": list(handle.volume_spacing_mm),
        "volume_index_origin": list(handle.volume_index_origin),
        "volume_world_origin_mm": list(volume_world_origin(handle)),
        "reconstruction_metadata": handle.volume_metadata,
    }


def _slab_depth(volume):
    chunks = getattr(volume, "chunks", None)
    if not chunks:
        return 1
    plane_bytes = math.prod(volume.shape[1:]) * np.dtype(volume.dtype).itemsize
    return max(1, min(volume.shape[0], chunks[0], _SLAB_BYTES // plane_bytes))


def _slabs(volume, depth, cancel_event):
    nz = volume.shape[0]
    for start in range(0, nz, depth):
        _cancel(cancel_event)
        end = min(start + depth, nz)
        if depth == 1:
            data = np.asarray(volume[start, :, :])[None, ...]
        else:
            data = np.asarray(volume[start:end, :, :])
        yield start, end, data


@contextmanager
def _export_file(handle, destination, cancel_event, *, overwrite):
    protect_volume_export(destination, handle)
    _cancel(cancel_event)
    if not overwrite and destination.exists():
        raise FileExistsError(f"Export destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=".volume-export-", suffix=destination.suffix,
                                     dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        _cancel(cancel_event)
        protect_volume_export(destination, handle)
        if overwrite:
            os.replace(temporary, destination)
        else:
            os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _ome_metadata(metadata):
    dz, dy, dx = metadata["voxel_spacing_mm"]
    return {
        "axes": "ZYX",
        "PhysicalSizeX": 1000 * dx, "PhysicalSizeXUnit": "µm",
        "PhysicalSizeY": 1000 * dy, "PhysicalSizeYUnit": "µm",
        "PhysicalSizeZ": 1000 * dz, "PhysicalSizeZUnit": "µm",
        "MapAnnotation": {
            "Namespace": metadata["schema"],
            "Value": {key: json.dumps(value, ensure_ascii=False) for key, value in metadata.items()},
        },
    }


def save_volume_tiff(handle, path, *, compression=None, ome=False, progress=None,
                     cancel_event=None, overwrite=True):
    """Write one multi-page lossless TIFF, optionally with OME-XML voxel sizes."""
    volume = _export_volume(handle)
    destination = Path(path).expanduser().resolve()
    nz, ny, nx = volume.shape
    dtype = np.dtype(volume.dtype)
    metadata = _metadata(handle)
    _, dy, dx = metadata["voxel_spacing_mm"]
    if compression not in (None, "lzw", "deflate"):
        raise ValueError(f"Unsupported TIFF compression: {compression!r}.")
    if ome:
        metadata = _ome_metadata(metadata)

    def planes():
        for start, _, slab in _slabs(volume, _slab_depth(volume), cancel_event):
            for index, plane in enumerate(slab, start + 1):
                _cancel(cancel_event)
                yield np.ascontiguousarray(plane)
                if progress is not None:
                    progress(0.98 * index / nz, f"Exported slice {index}/{nz}")

    # LZW may emit 12-bit codes for 8-bit inputs, plus dictionary reset codes.
    payload_bytes = math.prod((nz, ny, nx)) * dtype.itemsize
    if compression == "lzw":
        payload_bytes = (payload_bytes * 8 + 4) // 5
    bigtiff = payload_bytes + nz * 4096 >= 2**32 - 2**25
    with _export_file(handle, destination, cancel_event, overwrite=overwrite) as temporary:
        tifffile.imwrite(temporary, data=planes(), shape=(nz, ny, nx), dtype=dtype,
                         photometric="minisblack", bigtiff=bigtiff, ome=ome,
                         compression=compression, metadata=metadata,
                         resolution=(10 / dx, 10 / dy), resolutionunit="CENTIMETER")
    return destination


def save_volume_hdf5(handle, path, *, compression=None, progress=None, cancel_event=None, overwrite=True):
    """Write a chunked /volume HDF5 dataset with physical spacing and provenance."""
    volume = _export_volume(handle)
    if compression not in (None, "gzip", "lzf"):
        raise ValueError(f"Unsupported HDF5 compression: {compression!r}.")
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("HDF5 export requires h5py in the GUI's Python environment.") from exc

    destination = Path(path).expanduser().resolve()
    metadata = _metadata(handle)
    nz, ny, nx = volume.shape
    depth = _slab_depth(volume)
    options = {"compression": compression, "shuffle": compression is not None}
    if compression == "gzip":
        options["compression_opts"] = 4
    with _export_file(handle, destination, cancel_event, overwrite=overwrite) as temporary:
        with h5py.File(temporary, "w") as output:
            dataset = output.create_dataset(
                "volume", shape=volume.shape, dtype=volume.dtype,
                chunks=(depth, min(ny, 256), min(nx, 256)), fletcher32=True, **options,
            )
            for axis, label in enumerate("zyx"):
                dataset.dims[axis].label = label
            for key, value in metadata.items():
                dataset.attrs[key] = json.dumps(value) if isinstance(value, dict) else value
            dataset.attrs["voxel_spacing_um"] = 1000 * np.asarray(metadata["voxel_spacing_mm"])
            dataset.attrs["voxel_unit"] = "mm"
            for start, end, slab in _slabs(volume, depth, cancel_event):
                dataset[start:end] = slab
                if progress is not None:
                    progress(0.98 * end / nz, f"Exported {end}/{nz} slices")
    return destination


def save_volume_export(handle, path, *, format_name, **options):
    if format_name == "hdf5":
        return save_volume_hdf5(handle, path, **options)
    if format_name in ("ome-tiff", "tiff"):
        return save_volume_tiff(handle, path, ome=format_name == "ome-tiff", **options)
    raise ValueError(f"Unsupported volume export format: {format_name!r}.")
