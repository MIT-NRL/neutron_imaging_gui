import os
import unittest

import numpy as np
from qtpy import QtWidgets

from neutron_imaging_gui.reconstruction_roi import ReconstructionROIDialog

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class ReconstructionROIDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_uses_paired_material_medians_across_saved_rows(self):
        rows = [5, 7, 21]
        left, right = [0.020, 0.022, 0.024], [0.032, 0.044, 0.031]
        images = []
        for first, second in zip(left, right):
            image = np.full((14, 20), first)
            image[:, 10:] = second
            images.append(image)
        # A single hot pixel must not drive the contrast recommendation.
        images[0][4, 12] = 1000
        dialog = ReconstructionROIDialog({"rows": rows, "images": images, "backend": "leap"})
        self.addCleanup(dialog.deleteLater)

        self.assertAlmostEqual(dialog.suggested_delta, 0.0006)
        self.assertIn("Median contrast across 3 saved slices is 0.012 mm⁻¹", dialog.suggestion_label.text())
        self.assertIn("÷ 20 = 0.0006 mm⁻¹", dialog.suggestion_label.text())
        for curve, medians in zip(dialog.curves, (left, right)):
            x, y = curve.getData()
            np.testing.assert_array_equal(x, rows)
            np.testing.assert_allclose(y, medians)
        levels = dialog.canvas.image_item.getLevels().copy()
        positions = [roi.pos() for roi in dialog.rois]
        dialog.slice_slider.setValue(2)
        assert dialog.canvas.image is images[2]
        self.assertIn("Detector row 21", dialog.slice_label.text())
        self.assertIn("This slice's contrast 0.007 mm⁻¹", dialog.measurement_label.text())
        np.testing.assert_array_equal(dialog.canvas.image_item.getLevels(), levels)
        self.assertEqual([roi.pos() for roi in dialog.rois], positions)
        dialog.use_button.click()
        self.assertEqual(dialog.result(), QtWidgets.QDialog.Accepted)

    def test_roi_movement_updates_measurement_and_rejects_nonfinite_contrast(self):
        image = np.full((14, 20), 0.02)
        image[:, 10:] = np.nan
        image[0:2, 0:2] = 0.06
        dialog = ReconstructionROIDialog({"rows": [4], "images": [image], "backend": "leap"})
        self.addCleanup(dialog.deleteLater)
        self.assertIsNone(dialog.suggested_delta)
        self.assertFalse(dialog.use_button.isEnabled())
        dialog.accept()
        self.assertEqual(dialog.result(), QtWidgets.QDialog.Rejected)

        movable = dialog.rois[1]
        movable.setSize((2, 2))
        movable.setPos((0, 0))
        self.assertAlmostEqual(dialog.suggested_delta, 0.002)
        self.assertTrue(dialog.use_button.isEnabled())
