import os
from concurrent.futures import CancelledError
from threading import Event
from types import SimpleNamespace
import unittest

import numpy as np
import pytest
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
