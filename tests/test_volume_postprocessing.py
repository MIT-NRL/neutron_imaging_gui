import json
import os
from concurrent.futures import CancelledError
from threading import Event
from types import SimpleNamespace
import unittest

import numpy as np
import pytest
import tifffile
from qtpy import QtTest, QtWidgets
from scipy import ndimage

from neutron_imaging_gui.volume_postprocessing import (
    POSTPROCESS_STAGE_PREFIX,
    VolumeFilterPanel,
    VolumePostprocessingDialog,
    _initial_center,
    _plane_filter,
    postprocessing_capabilities,
    preview_volume_postprocessing,
    save_volume_postprocessing,
    save_volume_steps,
)
from neutron_imaging_tools.workflow import StageStore

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _volume_handle(run, *, cropped=False, original=None):
    store = StageStore(run / "checkpoints")
    stage = "reconstruction-example"
    if original is None:
        original = np.zeros((2, 18, 20), dtype=np.float32)
        original[:, 12, 10] = (9, 20)
    metadata = {"units": "inverse_mm", "voxel_spacing_mm": [2, 1, 1], "index_origin": [0, 0, 0]}
    store.write_stage(stage, {"volume": original}, metadata)
    spacing = (2, 1, 1)
    origin = (0, 0, 0)
    world = None
    if cropped:
        parent = stage
        stage = "volume-crop-example"
        origin = (0, 2, 4)
        world = (0, 2, 4)  # Legacy crop's synthesized coordinates
        metadata = {
            **metadata,
            "volume_crop": {"source_stage": parent, "bounds": [[0, 2], [2, 15], [4, 17]]},
            "index_origin": list(origin),
            "world_origin_mm": list(world),
        }
        store.write_stage(stage, {"volume": original[:, 2:15, 4:17]}, metadata, parent=parent)
    return SimpleNamespace(
        store=store, run_dir=run, reconstruction_stage=stage, volume=store.open_stage(stage)["volume"],
        volume_metadata=metadata, volume_spacing_mm=spacing, volume_index_origin=origin,
        volume_world_origin_mm=world,
    )


def test_gaussian_checkpoint_reuses_settings_and_preserves_source_and_crop(tmp_path):
    handle = _volume_handle(tmp_path, cropped=True)
    assert _initial_center(handle) == (6.5, 5.5)
    before = handle.volume[:]
    config = {"method": "gaussian", "parameters": {"sigma": 1.25}}
    progress = []
    name = save_volume_postprocessing(handle, config, progress=lambda *value: progress.append(value))
    assert name.startswith(POSTPROCESS_STAGE_PREFIX)
    assert save_volume_postprocessing(handle, config) == name
    derived = handle.store.open_stage(name, parent=handle.reconstruction_stage, verify_data=True)
    np.testing.assert_allclose(derived["volume"][:], ndimage.gaussian_filter(before, (0, 1.25, 1.25)))
    np.testing.assert_array_equal(handle.volume[:], before)
    saved = derived.attrs["metadata"]
    assert saved["units"] == "inverse_mm"
    assert saved["index_origin"] == [0, 2, 4]
    assert saved["world_origin_mm"] == [0, 2, 4]
    assert saved["volume_crop"] == handle.volume_metadata["volume_crop"]
    assert saved["volume_postprocessing"]["parameters"] == {"sigma": 1.25}
    assert len(progress) == 3


def test_cluster_export_retries_without_reprocessing_a_saved_crop(tmp_path, monkeypatch):
    from neutron_imaging_gui import postprocessing_jobs

    class Volume(np.ndarray):
        pass

    volume = np.arange(2 * 10 * 12, dtype=np.float32).reshape(2, 10, 12).view(Volume)
    volume.store = SimpleNamespace(close=lambda: None)
    handle = SimpleNamespace(
        run_dir=tmp_path, recipe={}, reconstruction_stage="volume-working-example", volume=volume,
        volume_spacing_mm=(2, 1, 1), volume_index_origin=(0, 2, 4),
        volume_world_origin_mm=None, volume_metadata={}, volume_identity="processed",
    )

    def open_volume(_run, *, reconstruction_stage):
        assert reconstruction_stage == handle.reconstruction_stage
        return handle

    monkeypatch.setattr(postprocessing_jobs, "open_dataset", open_volume)
    monkeypatch.setattr(postprocessing_jobs, "run_plan", lambda *_: handle.reconstruction_stage)
    monkeypatch.setattr(postprocessing_jobs, "StageStore", lambda _: SimpleNamespace(
        manifest=lambda _stage: {"identity": handle.volume_identity}
    ))
    attempt = tmp_path / "attempts" / "postprocess-example"
    attempt.mkdir(parents=True)
    recipe = attempt / "plan.json"
    output = tmp_path / "finished.tif"
    output.write_bytes(b"another job wrote this file")
    recipe.write_text(json.dumps({
        "source_stage": "volume-crop-example",
        "source_identity": "crop",
        "working_identity": None,
        "steps": {"filter": {"method": "gaussian", "parameters": {"sigma": 1.25}}},
        "export": {"destination": str(output), "format_name": "tiff", "compression": None},
    }))
    result_path = attempt / "result.json"
    with pytest.raises(FileExistsError):
        postprocessing_jobs.run_attempt(recipe)
    saved = json.loads(result_path.read_text())
    assert "export_error" in saved
    assert output.read_bytes() == b"another job wrote this file"

    def unexpected_processing(*_args, **_kwargs):
        pytest.fail("Export should reuse the saved checkpoint")

    monkeypatch.setattr(postprocessing_jobs, "run_plan", unexpected_processing)
    output.unlink()
    postprocessing_jobs.run_attempt(recipe)
    result = json.loads(result_path.read_text())
    assert result["volume_identity"] == saved["volume_identity"]
    assert result["export_path"] == str(output)
    assert "export_error" not in result
    np.testing.assert_array_equal(tifffile.imread(output), volume)


def test_radial_correction_reduces_ring_and_preserves_unsupported_corners():
    y, x = np.indices((96, 96), dtype=np.float32)
    radius = np.hypot(y - 46.5, x - 44.5)
    base = np.float32(0.2) + x * 0.0002 + y * 0.0004
    ring = 0.07 * np.exp(-((radius - 20.1) / 1.3) ** 2)
    image = np.asarray(base + ring, dtype=np.float32)
    params = dict(width=9, strength=0.8, center_y=46.5, center_x=44.5)
    filtered = _plane_filter(image.shape, (1, 1), "ring", params)(image)
    band = np.abs(radius - 20.1) < 1
    assert np.mean(np.abs(filtered[band] - base[band])) < 0.55 * np.mean(ring[band])
    np.testing.assert_array_equal(filtered[radius > 44.5], image[radius > 44.5])
    np.testing.assert_allclose(image, base + ring)


def test_batch_crops_then_filters_in_one_checkpoint(tmp_path):
    data = np.random.default_rng(18).normal(size=(8, 36, 40)).astype(np.float32)
    handle = _volume_handle(tmp_path, original=data)
    params = dict(width=5, strength=0.5, center_y=14.5, center_x=15.5)
    steps = {
        "rings": {"method": "ring", "parameters": params},
        "filter": {"method": "gaussian", "parameters": {"sigma": 1.25}},
        "crop": [[2, 7], [3, 33], [4, 36]],
    }
    name = save_volume_steps(handle, steps)
    assert save_volume_steps(handle, steps) == name
    assert {s["name"] for s in handle.store.list_stages()} == {name, handle.reconstruction_stage}
    saved = handle.store.open_stage(name, parent=handle.reconstruction_stage, verify_data=True)
    expected = ndimage.gaussian_filter(data[2:7, 3:33, 4:36], (0, 1.25, 1.25))
    ring = _plane_filter(expected.shape[1:], (1, 1), "ring", params)
    np.testing.assert_allclose(saved["volume"][:], np.stack([ring(image) for image in expected]))
    metadata = saved.attrs["metadata"]
    assert metadata["index_origin"] == [2, 3, 4]
    assert metadata["world_origin_mm"] == [4, 3, 4]
    assert metadata["volume_postprocessing"]["steps"] == steps
    np.testing.assert_array_equal(handle.volume[:], data)


def test_canceled_postprocessing_leaves_source_and_no_partial_stage(tmp_path):
    handle = _volume_handle(tmp_path)
    before = handle.volume[:]
    cancel = Event()
    with pytest.raises(CancelledError):
        save_volume_postprocessing(
            handle, {"method": "median", "parameters": {"width": 3}},
            progress=lambda *_: cancel.set(), cancel_event=cancel,
        )
    checkpoints = handle.run_dir / "checkpoints"
    assert {item.name for item in checkpoints.iterdir()} == {handle.reconstruction_stage}
    np.testing.assert_array_equal(handle.volume[:], before)


def _noisy_axial_phantom():
    y, x = np.indices((128, 128))
    clean = np.full(y.shape, 0.025, dtype=np.float32)
    clean[(x - 68) ** 2 + (y - 62) ** 2 <= 44 ** 2] = 0.12
    clean[(x - 65) ** 2 + ((y - 60) * 1.7) ** 2 <= 20 ** 2] = 0.25
    clean[33:51, 37:48] = -0.04
    noise = np.random.default_rng(290).normal(0, 0.018, clean.shape)
    return clean, (clean + noise).astype(np.float32)


@pytest.mark.parametrize(("method", "parameters"), [
    ("bm3d_cpu", {"sigma": 0.018, "strength": 1}),
    ("tv", {"weight": "auto"}),
    ("tv", {"weight": 0.018}),
])
def test_axial_denoisers_reduce_noise_in_reconstructed_units(method, parameters):
    status = postprocessing_capabilities()[method]
    if not status["available"]:
        pytest.skip(status["reason"])
    clean, noisy = _noisy_axial_phantom()
    handle = SimpleNamespace(volume=noisy[None], volume_spacing_mm=(0.05,) * 3)
    settings = {"method": method, "parameters": parameters}
    before, filtered, stride = preview_volume_postprocessing(handle, 0, settings)

    assert stride == 1
    np.testing.assert_array_equal(before, noisy)
    assert filtered.dtype == noisy.dtype
    assert filtered.mean() == pytest.approx(noisy.mean(), abs=0.001)
    assert np.mean((filtered - clean) ** 2) < 0.25 * np.mean((noisy - clean) ** 2)


def test_bm3d_auto_preview_matches_saved_axial_slice(tmp_path):
    status = postprocessing_capabilities()["bm3d_cpu"]
    if not status["available"]:
        pytest.skip(status["reason"])
    _, noisy = _noisy_axial_phantom()
    original = np.stack((noisy, noisy + 0.04)).astype(np.float64)
    handle = _volume_handle(tmp_path, original=original)
    auto = {"method": "bm3d_cpu", "parameters": {"sigma": "auto"}}
    before, filtered, stride = preview_volume_postprocessing(handle, 1, auto)
    name = save_volume_postprocessing(handle, auto)
    saved = handle.store.open_stage(name, parent=handle.reconstruction_stage, verify_data=True)

    assert stride == 1
    assert saved["volume"].dtype == original.dtype
    np.testing.assert_array_equal(before, original[1])
    np.testing.assert_allclose(saved["volume"][1], filtered, atol=2e-6)
    np.testing.assert_array_equal(handle.volume[:], original)
    assert saved.attrs["metadata"]["volume_postprocessing"]["parameters"] == {
        "sigma": None, "strength": 1.0,
    }
    assert save_volume_postprocessing(handle, {"method": "bm3d_cpu"}) == name


class VolumePostprocessingDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_preview_and_pending_save_state(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            handle = _volume_handle(Path(directory))
            dialog = VolumePostprocessingDialog(handle, slice_index=1)
            self.addCleanup(dialog.deleteLater)
            dialog.show()
            self.assertFalse(dialog.save_button.isEnabled())
            dialog.method.setCurrentIndex(dialog.method.findData("median"))
            self.assertTrue(self._until(lambda: dialog.save_button.isEnabled()), dialog.status.text())
            self.assertEqual(dialog.slice_index, 1)
            before, after, delta = [canvas.image for canvas in dialog.canvases]
            np.testing.assert_array_equal(before, handle.volume[1])
            np.testing.assert_array_equal(after, 0)
            np.testing.assert_array_equal(delta, after - before)
            self.assertEqual(dialog.settings()["method"], "median")
            dialog.save_button.click()
            self.assertEqual(dialog.result(), QtWidgets.QDialog.Accepted)

    def test_bm4d_panel_cancel_and_preview_selected_full_slice(self):
        from unittest.mock import patch

        if not postprocessing_capabilities()["bm4d"]["available"]:
            self.skipTest("Optional BM4D is not installed")
        data = np.arange(7 * 8 * 1201, dtype=np.float32).reshape(7, 8, 1201)
        handle = SimpleNamespace(volume=data, volume_metadata={}, volume_index_origin=(0, 0, 0),
                                 volume_spacing_mm=(1, 1, 1), reconstruction_stage="reconstruction")
        panel = VolumeFilterPanel(handle, methods=("median", "bm4d"))
        self.addCleanup(panel.deleteLater)
        self.addCleanup(panel.stop)
        panel.show()
        panel.method.setCurrentIndex(panel.method.findData("bm4d"))
        panel.z.setValue(5)
        self.assertTrue(self._until(lambda: panel.canvases[0].image is not None))
        np.testing.assert_array_equal(panel.canvases[0].image, data[5])

        def wait_for_cancel(block, params, settings, cancel):
            cancel.wait(3)
            raise CancelledError

        target = "neutron_imaging_gui.volume_bm4d.filter_region"
        with patch(target, wait_for_cancel):
            panel.preview_button.click()
            self.assertTrue(self._until(lambda: "block 1 of" in panel.status.text()))
            self.assertEqual(panel.preview_button.text(), "Cancel preview")
            panel.preview_button.click()
            self.assertTrue(self._until(lambda: panel._task is None))
            self.assertIsNone(panel.preview_image)
        with patch(target, lambda block, *_: block + 1):
            panel.preview_button.click()
            self.assertTrue(self._until(panel.analyze_button.isEnabled), panel.status.text())
        for canvas, image in zip(panel.canvases, (data[5], data[5] + 1, np.ones_like(data[5]))):
            np.testing.assert_array_equal(canvas.image, image)

        panel.center_preview.setChecked(True)
        self.assertTrue(self._until(lambda: panel._task is None and panel.canvases[0].image is not None))
        np.testing.assert_array_equal(panel.canvases[0].image, data[5, :, 552:648])
        with patch(target, lambda block, *_: block + 1):
            panel.preview_button.click()
            self.assertTrue(self._until(panel.save_button.isEnabled))
        np.testing.assert_array_equal(panel.preview_image, data[5, :, 552:648] + 1)
        self.assertNotIn("center_preview", panel.settings())
        self.assertFalse(panel.analyze_button.isEnabled())
        panel.center_preview.setChecked(False)
        self.assertTrue(self._until(lambda: panel.canvases[0].image is not None))
        np.testing.assert_array_equal(panel.canvases[0].image, data[5])

    def test_source_loaded_before_preview_and_kept_on_edit(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            handle = _volume_handle(Path(directory))
            panel = VolumeFilterPanel(handle)
            self.addCleanup(panel.deleteLater)
            self.addCleanup(panel.stop)
            panel.show()
            source, output, change = panel.canvases
            self.assertTrue(self._until(lambda: source.image is not None))
            np.testing.assert_array_equal(source.image, handle.volume[0])
            self.assertTrue(output.isHidden() and change.isHidden())
            panel.preview_button.click()
            self.assertTrue(self._until(panel.save_button.isEnabled))
            self.assertTrue(output.isVisible() and change.isVisible())
            np.testing.assert_array_equal(change.image, output.image - source.image)
            panel.sigma.setValue(2)
            self.assertFalse(panel.save_button.isEnabled())
            np.testing.assert_array_equal(source.image, handle.volume[0])
            self.assertIsNone(output.image)
            self.assertIsNone(change.image)
            panel.z.setValue(1)
            self.assertTrue(self._until(lambda: source.image is not None))
            np.testing.assert_array_equal(source.image, handle.volume[1])

    @staticmethod
    def _until(predicate):
        for _ in range(200):
            if predicate():
                return True
            QtTest.QTest.qWait(5)
        return False


def test_volume_filter_checks_budget_before_reading(monkeypatch):
    from neutron_imaging_tools import preparation_memory
    monkeypatch.setattr(preparation_memory, "preparation_available_bytes", lambda gb: 0)
    handle = SimpleNamespace(volume=SimpleNamespace(shape=(4, 16, 16), dtype=np.float32),
                             volume_spacing_mm=(1,) * 3)
    settings = {"method": "gaussian", "parameters": {"sigma": 1}, "memory_gb": 1}
    with pytest.raises(MemoryError, match="remaining application budget"):
        preview_volume_postprocessing(handle, 0, settings)


def test_bm4d_denoises_3d_phantom_and_reuses_one_volume(tmp_path):
    if not postprocessing_capabilities()["bm4d"]["available"]:
        pytest.skip("Optional BM4D is not installed")
    z, y, x = np.indices((16, 18, 20))
    clean = np.where((z - 8)**2 + (y - 9)**2 + (x - 10)**2 < 36, .12, -.02)
    noisy = (clean + np.random.default_rng(2).normal(0, .012, clean.shape)).astype("f")
    handle = _volume_handle(tmp_path, original=noisy)
    settings = {"method": "bm4d", "cpus": 2}
    before, preview, stride = preview_volume_postprocessing(handle, 8, settings)
    np.testing.assert_array_equal(before, noisy[8])
    assert stride == 1
    name = save_volume_postprocessing(handle, settings)
    result = handle.store.open_stage(name, parent=handle.reconstruction_stage, verify_data=True)
    denoised = result["volume"][:]
    assert np.mean((denoised - clean)**2) < np.mean((noisy - clean)**2)
    np.testing.assert_allclose(denoised[8], preview, atol=2e-6)
    assert denoised.dtype == noisy.dtype
    assert result.attrs["metadata"]["volume_postprocessing"]["method"] == "bm4d"
    assert save_volume_postprocessing(handle, settings) == name
    assert len(handle.store.list_stages()) == 2
    np.testing.assert_array_equal(handle.volume[:], noisy)


@pytest.mark.parametrize("index", [0, 15, 30])
def test_bm4d_preview_full_selected_plane_with_neighboring_slices(index, monkeypatch):
    from neutron_imaging_gui import volume_bm4d

    data = np.arange(31 * 55 * 79, dtype=np.float32).reshape(31, 55, 79)
    blocks = []
    messages = []

    def smooth(block, params, settings, cancel):
        blocks.append(block.shape)
        return ndimage.uniform_filter(block, 3)

    monkeypatch.setattr(volume_bm4d, "filter_region", smooth)
    before, after, stride = preview_volume_postprocessing(
        SimpleNamespace(volume=data), index, {"method": "bm4d"},
        progress=lambda fraction, message: messages.append(message),
    )
    assert stride == 1
    np.testing.assert_array_equal(before, data[index])
    np.testing.assert_allclose(after, ndimage.uniform_filter(data, 3)[index])
    assert len(blocks) == 4
    assert all(shape[0] == (25 if index == 15 else 13) for shape in blocks)
    assert "4 of 4" in messages[-1]


def test_bm4d_overlapping_tiles_respect_crop_and_ring_order(tmp_path, monkeypatch):
    from neutron_imaging_gui import volume_bm4d
    from neutron_imaging_gui import volume_postprocessing as post

    monkeypatch.setattr(post, "find_spec", lambda module: True)
    data = np.random.default_rng(100).normal(size=(32, 64, 68)).astype("f")
    handle = _volume_handle(tmp_path, original=data)
    calls = []

    def smooth(tile, sigma, settings, cancel):
        calls.append(tile.shape)
        return ndimage.uniform_filter(tile, size=3)

    monkeypatch.setattr(volume_bm4d, "_native", smooth)
    params = dict(width=5, strength=0.5, center_y=28, center_x=29)
    steps = {
        "crop": [[2, 30], [3, 60], [4, 63]],
        "filter": {"method": "bm4d", "parameters": {"sigma": .02, "strength": 1.2}},
        "rings": {"method": "ring", "parameters": params},
    }
    saved = save_volume_steps(handle, steps)
    volume = handle.store.open_stage(saved, verify_data=True)["volume"][:]
    expected = ndimage.uniform_filter(data[2:30, 3:60, 4:63], size=3)
    ring = _plane_filter(expected.shape[1:], (1, 1), "ring", params)
    np.testing.assert_allclose(volume, np.stack([ring(image) for image in expected]), atol=2e-6)
    assert len(calls) == 8
    assert len(handle.store.list_stages()) == 2


def test_bm4d_requires_volume_and_checks_memory_before_reading(monkeypatch):
    from neutron_imaging_tools import preparation_memory
    from neutron_imaging_gui.workspace_model import DENOISE_CODES

    assert "bm4d" not in DENOISE_CODES.values()
    settings = {"method": "bm4d", "memory_gb": 1}
    handle = SimpleNamespace(volume=SimpleNamespace(shape=(1, 16, 16), dtype=np.float32))
    with pytest.raises(ValueError, match="3D volume"):
        preview_volume_postprocessing(handle, 0, settings)
    handle.volume.shape = (16, 16, 16)
    monkeypatch.setattr(preparation_memory, "preparation_available_bytes", lambda gb: 0)
    with pytest.raises(MemoryError, match="BM4D"):
        preview_volume_postprocessing(handle, 0, settings)


def test_bm4d_cancellation_keeps_input_and_no_partial_volume(tmp_path, monkeypatch):
    from neutron_imaging_gui import volume_bm4d
    from neutron_imaging_gui import volume_postprocessing as post

    monkeypatch.setattr(post, "find_spec", lambda module: True)
    data = np.random.default_rng(78).normal(size=(14, 20, 22)).astype("f")
    handle = _volume_handle(tmp_path, original=data)
    cancel = Event()

    def interrupted(*args):
        cancel.set()
        raise CancelledError()

    monkeypatch.setattr(volume_bm4d, "_native", interrupted)
    with pytest.raises(CancelledError):
        save_volume_postprocessing(handle, {"method": "bm4d"}, cancel_event=cancel)
    assert {p.name for p in handle.store.root.iterdir()} == {handle.reconstruction_stage}
    np.testing.assert_array_equal(handle.volume[:], data)


def _fake_bm4d_processes(monkeypatch, script):
    import subprocess
    import sys

    original = subprocess.Popen
    processes = []

    def launch(cmd, **kwargs):
        worker = original([sys.executable, "-c", script], **kwargs)
        processes.append(worker)
        return worker

    monkeypatch.setattr(subprocess, "Popen", launch)
    return processes


def test_bm4d_slow_reader_receives_entire_preview(monkeypatch):
    # Delay longer than the poll interval, then echo multiple frames with
    # different dimensions, each larger than a normal pipe buffer.
    processes = _fake_bm4d_processes(monkeypatch, """
import struct, sys, time
header = struct.Struct("=3Id")
time.sleep(.4)
while block := sys.stdin.buffer.read(header.size):
    z, y, x, sigma = header.unpack(block)
    sys.stdout.buffer.write(sys.stdin.buffer.read(z*y*x*4))
    sys.stdout.buffer.flush()
""")
    data = np.random.default_rng(3).normal(size=(25, 48, 130)).astype("f")
    before, after, _ = preview_volume_postprocessing(
        SimpleNamespace(volume=data), 12, {"method": "bm4d", "cpus": 1}, cancel_event=Event())
    np.testing.assert_allclose(before, after, atol=1e-6)
    assert len(processes) == 1 and processes[0].returncode == 0


def test_bm4d_cancel_during_blocked_transfer_reaps_workers(monkeypatch):
    from threading import Timer
    from neutron_imaging_tools import resources

    monkeypatch.setattr(resources, "detect_local_limits", lambda: dict(cpus=2, memory_bytes=4 << 30))
    processes = _fake_bm4d_processes(monkeypatch, "import time; time.sleep(10)")
    cancel = Event()
    timer = Timer(.6, cancel.set)
    data = np.random.default_rng(0).normal(size=(25, 48, 130)).astype("f")
    timer.start()
    try:
        with pytest.raises(CancelledError):
            preview_volume_postprocessing(SimpleNamespace(volume=data), 12,
                                          {"method": "bm4d", "cpus": 2}, cancel_event=cancel)
    finally:
        timer.cancel()
    assert len(processes) == 2
    assert all(p.returncode is not None and p.returncode != 0 for p in processes)


def test_bm4d_worker_crash_stops_job(monkeypatch):
    processes = _fake_bm4d_processes(monkeypatch, "import sys; sys.exit(3)")
    data = np.random.default_rng(11).normal(size=(8, 12, 14)).astype("f")
    with pytest.raises(RuntimeError, match="BM4D worker"):
        preview_volume_postprocessing(SimpleNamespace(volume=data), 4, {"method": "bm4d"})
    assert processes[0].returncode is not None


def test_bm4d_worker_budget_and_grid(monkeypatch):
    from neutron_imaging_tools import preparation_memory, resources
    from neutron_imaging_gui.volume_bm4d import Workers, CORE, LARGE_CORE

    monkeypatch.setattr(resources, "detect_local_limits", lambda: dict(cpus=6, memory_bytes=16 << 30))
    monkeypatch.setattr(preparation_memory, "preparation_available_bytes", lambda gb: gb << 30)
    def plan(cpus, gb):
        return Workers(dict(cpus=cpus, memory_gb=gb), (96, 512, 512), np.float32)

    small = plan(8, 1)
    assert small.core == CORE and len(small.slots) == 1
    large = plan(8, 12)
    assert large.core == LARGE_CORE and len(large.slots) == 6
    assert sum(w.threads for w in plan(3, 6).slots) <= 3
    assert sum(w.threads for w in large.slots) <= 6


def test_bm4d_large_tiles_parallel_reassembly_and_identity(tmp_path, monkeypatch):
    from threading import Barrier
    from neutron_imaging_tools import preparation_memory, resources
    from neutron_imaging_gui import volume_bm4d, volume_postprocessing

    monkeypatch.setattr(resources, "detect_local_limits", lambda: dict(cpus=2, memory_bytes=16 << 30))
    monkeypatch.setattr(preparation_memory, "preparation_available_bytes", lambda gb: gb << 30)
    monkeypatch.setattr(volume_postprocessing, "find_spec", lambda module: True)
    data = np.random.default_rng(1).normal(size=(28, 104, 112)).astype("f")
    handle = _volume_handle(tmp_path, original=data)
    barrier = Barrier(2, timeout=5)
    seen = set()

    def smooth(block, params, worker, cancel):
        seen.add(worker)
        barrier.wait()
        return ndimage.uniform_filter(block, 3)

    monkeypatch.setattr(volume_bm4d, "filter_region", smooth)
    settings = dict(method="bm4d", cpus=2, memory_gb=8)
    name = save_volume_postprocessing(handle, settings)
    assert len(seen) == 2
    saved = handle.store.open_stage(name, verify_data=True)
    assert saved.attrs["metadata"]["volume_postprocessing"]["bm4d"]["core_zyx"] == [24, 96, 96]
    np.testing.assert_allclose(saved["volume"][:], ndimage.uniform_filter(data, 3))
    assert save_volume_postprocessing(handle, dict(settings, cpus=1)) == name
    monkeypatch.setattr(volume_bm4d, "filter_region", lambda block, *_: block)
    assert save_volume_postprocessing(handle, dict(method="bm4d", cpus=2)) != name


def test_working_volume_replaces_only_on_success_and_replays_crops(tmp_path, monkeypatch):
    from neutron_imaging_gui import working_volume as work

    data = np.arange(10 * 15 * 17, dtype="f").reshape(10, 15, 17)
    base = _volume_handle(tmp_path, original=data)
    groups = [
        {"crop": [[1, 9], [2, 14], [1, 15]]},
        {"filter": {"method": "gaussian", "parameters": {"sigma": 1.0}}},
        {"crop": [[2, 7], [1, 10], [3, 13]]},
    ]
    def run(groups, expected=None, cancel=None, progress=lambda *_: None):
        return work.process_working(base, groups, progress, cancel, expected=expected)

    name = run(groups)
    saved = base.store.open_stage(name, parent=base.reconstruction_stage, verify_data=True)
    expected = ndimage.gaussian_filter(data[1:9, 2:14, 1:15], (0, 1, 1))[2:7, 1:10, 3:13]
    np.testing.assert_allclose(saved["volume"][:], expected)
    meta = saved.attrs["metadata"]
    assert meta["volume_crop"]["bounds"] == [[3, 8], [3, 12], [4, 14]]
    assert meta["index_origin"] == [3, 3, 4]
    assert [item["steps"] for item in meta["volume_workflow"]["history"]] == groups
    saved.store.close()
    identity = work.current_identity(base)
    with pytest.raises(ValueError, match="changed"):
        run(groups, "stale")
    stop = Event()
    with pytest.raises((CancelledError, InterruptedError)):
        run(groups, identity, stop, lambda *_: stop.set())
    assert work.current_identity(base) == identity
    def fail_publish(*_):
        raise OSError("Cannot publish")
    monkeypatch.setattr(work.os, "replace", fail_publish)
    with pytest.raises(OSError, match="Cannot publish"):
        run(groups[:1], identity)
    assert work.current_identity(base) == identity
    assert not list(base.store.root.glob(".postprocess-*"))
    np.testing.assert_allclose(base.store.open_stage(name, verify_data=True)["volume"][:], expected)
    np.testing.assert_array_equal(base.volume[:], data)
