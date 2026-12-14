"""Detector crop controls retain native geometry and follow dose coordinates."""
import os
import unittest
import tempfile
import time
from pathlib import Path
import tifffile
from unittest import mock
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from qtpy import QtWidgets
from neutron_imaging_gui.detector_crop import DetectorCropDialog
from neutron_imaging_gui.live_workspace import LiveWorkspaceWindow


class DetectorCropTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_four_bounds_and_all_source_frames(self):
        dialog = DetectorCropDialog({"image": np.ones((80, 120)), "count": 40,
                                     "index": 0, "source_file": "projection.tif"})
        self.assertIsNone(dialog.crop())
        self.assertEqual(dialog.frames.maximum(), 39)
        dialog.enabled.setChecked(True)
        dialog.bounds[0][0].setValue(50)
        dialog.bounds[1][0].setValue(30)
        self.assertEqual(dialog.crop(), [29, 30, 0, 120])
        self.assertEqual([line.value() for line in dialog.lines], dialog.crop())
        dialog.close()

    def test_crop_preview_ignores_preparation_selection(self):
        window = LiveWorkspaceWindow(empty=True)
        window._poll_timer.stop()
        window.projection_stride.setValue(7)
        window.max_projections.setValue(2)
        window.crop_edit.setText("2:40,4:60")
        backend = mock.Mock()
        backend.make_recipe.return_value = {"test": "recipe"}
        with mock.patch.object(window, "_backend", return_value=backend), mock.patch.object(window, "_start_operation"):
            window._edit_detector_crop()
        options = backend.make_recipe.call_args.args[1]
        self.assertEqual(options["binning"], [1, 1])
        self.assertEqual(options["projection_stride"], 1)
        self.assertIsNone(options["max_projections"])
        self.assertIsNone(options["crop"])
        window.dirty = False
        window.close()

    def test_real_tiff_editor_browses_all_frames_and_coalesces_scrubbing(self):
        from neutron_imaging_gui import live_backend
        window = LiveWorkspaceWindow(empty=True)
        window._poll_timer.stop()
        observed = []
        with tempfile.TemporaryDirectory() as directory:
            images = [np.arange(80, dtype=np.float32).reshape(8, 10) + i * 100 for i in range(3)]
            files = []
            for i, image in enumerate(images):
                path = Path(directory) / f"source_{i}.tif"
                tifffile.imwrite(path, image)
                files.append(str(path))
            window.session["sources"]["projections"] = files
            window.session["demo"] = False
            window.projection_stride.setValue(3)
            window.max_projections.setValue(1)
            window.crop_edit.setText("2:6,2:8")
            original = live_backend.preview_for_roi

            def delayed(recipe, index=0):
                if index == 1:
                    time.sleep(0.05)
                return original(recipe, index=index)

            def inspect_dialog(dialog):
                self.assertEqual(dialog.frames.maximum(), 2)
                np.testing.assert_array_equal(dialog.canvas.image, images[0])
                dialog.frames.setValue(1)
                dialog.frames.setValue(2)
                deadline = time.monotonic() + 10
                while "Source projection 3 / 3" not in dialog.status.text() and time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(0.005)
                np.testing.assert_array_equal(dialog.canvas.image, images[2])
                observed.append(dialog.crop())
                return QtWidgets.QDialog.Rejected

            with mock.patch.object(DetectorCropDialog, "exec", inspect_dialog), mock.patch.object(live_backend, "preview_for_roi", side_effect=delayed):
                window._edit_detector_crop()
                deadline = time.monotonic() + 15
                while window._live_task is not None and time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(0.005)
                self.app.processEvents()
            self.assertEqual(observed, [[2, 6, 2, 8]])
        window.dirty = False
        window.close()

    def test_tomography_crop_controls_are_hidden_for_radiography(self):
        window = LiveWorkspaceWindow(empty=True)
        window._poll_timer.stop()
        window.session["demo"] = False
        window.set_stage("Process", "Radiography")
        self.assertTrue(window.dose_group.isHidden())
        window._dose_roi_frame = "native"
        window.session["display"]["roi"] = [2, 3, 4, 5]
        window._set_detector_crop([0, 4, 0, 4])
        self.assertEqual(window.session["display"]["roi"], [2, 3, 4, 5])
        self.assertEqual(window._dose_roi_frame, "native")
        window.dirty = False
        window.close()

    def test_roi_follows_native_pixels_and_exclusion_invalidates(self):
        window = LiveWorkspaceWindow(empty=True)
        window._poll_timer.stop()
        window.binning_y.setValue(2)
        window.binning_x.setValue(2)
        window._dose_roi_frame = "processed"
        window._dose_roi_loading = {"binning": [2, 2], "crop": None}
        window.session["display"]["roi"] = [5, 5, 10, 10]
        window._set_detector_crop([16, 60, 16, 60])
        self.assertEqual(window.session["display"]["roi"], [0, 0, 7, 7])
        self.assertEqual(window._dose_roi_loading["crop"], [16, 60, 16, 60])
        window._set_detector_crop([40, 60, 40, 60])
        self.assertNotIn("roi", window.session["display"])
        self.assertIsNone(window._dose_roi_frame)
        window.dirty = False
        window.close()
