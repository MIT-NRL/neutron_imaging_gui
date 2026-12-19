"""Detector crop controls retain native geometry and follow dose coordinates."""

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import tifffile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from qtpy import QtWidgets

from neutron_imaging_gui.detector_crop import DetectorBounds
from neutron_imaging_gui.live_workspace import LiveWorkspaceWindow
from neutron_imaging_gui.workspace_widgets import ImageCanvas


class DetectorCropTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_four_bounds_follow_native_rectangle(self):
        canvas = ImageCanvas("Crop")
        editor = DetectorBounds()
        editor.bind(canvas)
        canvas.set_image(np.ones((80, 120)))
        canvas.set_roi_visible(True)
        editor.set_rectangle(0, 120, 0, 80)
        editor.fields[2].setValue(50)
        editor.fields[3].setValue(30)
        self.assertEqual(canvas.roi_bounds(), (0, 29, 120, 1))
        canvas.roi.setSize((40, 20))
        canvas.roi.setPos((5, 4))
        self.assertEqual([f.value() for f in editor.fields], [5, 45, 4, 24])
        canvas.close()
        editor.close()

    def test_crop_preview_ignores_preparation_selection(self):
        window = LiveWorkspaceWindow(empty=True)
        window._poll_timer.stop()
        window.projection_stride.setValue(7)
        window.max_projections.setValue(2)
        window.crop_edit.setText("2:40,4:60")
        backend = mock.Mock()
        backend.make_recipe.return_value = {"test": "recipe"}
        with (
            mock.patch.object(window, "_backend", return_value=backend),
            mock.patch.object(window, "_start_operation"),
        ):
            window.prepare_review._load_crop(0, None)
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

            def wait_frame(index):
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    self.app.processEvents()
                    if window._live_task is None and np.array_equal(
                        review.crop_view.image, images[index]
                    ):
                        return
                    time.sleep(0.005)
                self.fail(window.live_status.text())

            review = window.prepare_review
            with mock.patch.object(live_backend, "preview_for_roi", side_effect=delayed):
                window.set_stage("Prepare", "Tomography")
                review.tabs.setCurrentIndex(review.tab_index["crop"])
                wait_frame(0)
                self.assertEqual(window.crop_slider.maximum(), 2)
                self.assertEqual(review.crop_view.roi_bounds(), (2, 2, 6, 4))
                window.crop_bounds.fields[0].setValue(3)
                window.crop_slider.setValue(1)
                window.crop_slider.setValue(2)
                wait_frame(2)
                self.assertEqual(review.crop_view.roi_bounds(), (3, 2, 5, 4))
                self.assertEqual(window._loading_options()["crop"], [2, 6, 2, 8])
                window.reset_tomo_crop.click()
                self.assertIsNone(window._loading_options()["crop"])
                wait_frame(2)
                self.assertEqual(review.crop_view.roi_bounds(), (0, 0, 10, 8))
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
