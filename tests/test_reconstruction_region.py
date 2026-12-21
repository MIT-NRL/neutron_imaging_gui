"""Detector overlay uses the same clipped slab as the reconstruction preview."""

import os
import unittest

import numpy as np
from qtpy import QtWidgets

from neutron_imaging_gui.reconstruction_region import DetectorSlabPreview


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class DetectorSlabPreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_clipped_padding_and_detector_coordinates(self):
        widget = DetectorSlabPreview()
        projection = np.arange(769 * 961, dtype=np.float32).reshape(769, 961)
        widget.set_projection(projection)
        widget.set_region((21, 700), 22, 3, [4, 8, 0])
        np.testing.assert_array_equal(widget.canvas.image, projection)
        self.assertTrue(np.shares_memory(widget.canvas.image, projection))
        self.assertEqual(widget._core.rect().width(), 961)
        self.assertEqual(widget._core.rect().height(), 3)
        self.assertIn("Rows 22–24", widget.caption.text())
        self.assertIn("Variant 01 1/4 · Variant 02 1/8 · Variant 03 0/0", widget.caption.text())
        self.assertEqual(widget._core.rect().top(), 22)
        upper, lower = widget._padding[1]
        self.assertEqual(upper.rect().top(), 21)
        self.assertEqual(lower.rect().top(), 25)
        self.assertEqual(lower.rect().height(), 8)
        self.assertFalse(widget._padding[2][0].isVisible())

        widget.set_region((21, 700), 699, 1, [4, 8], first_variant=14)
        self.assertIn("Variant 14 4/0 · Variant 15 8/0", widget.caption.text())
        self.assertFalse(lower.isVisible())
        widget.set_region((21, 700), 699, 1, [0, 0])
        self.assertEqual(widget.caption.text(), "Row 699")
        self.assertFalse(upper.isVisible())
        widget.set_projection(None)
        self.assertTrue(widget.isHidden())
        self.assertIsNone(widget.canvas.image)
