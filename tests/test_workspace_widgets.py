"""Pixel coordinates, display mapping and view preservation in dark canvases."""

import os
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy import QtCore, QtWidgets

from neutron_imaging_gui.workspace_widgets import ImageCanvas


class WorkspaceCanvasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.canvas = ImageCanvas("Detector")
        self.canvas.resize(400, 300)
        self.canvas.show()
        self.app.processEvents()

    def tearDown(self):
        self.canvas.deleteLater()
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        self.app.processEvents()

    def test_nonfinite_display_preserves_quantitative_image(self):
        source = np.array([[np.nan, np.inf], [2.0, 4.0]])
        original = source.copy()
        self.canvas.set_image(source)
        np.testing.assert_allclose(self.canvas.image_item.getLevels(), (2.01, 3.99))
        self.canvas.set_display("coolwarm", gamma=1.7, levels=(-5, 5))
        np.testing.assert_equal(source, original)
        self.assertIs(self.canvas.image, source)
        np.testing.assert_equal(self.canvas.image_item.getLevels(), (-5, 5))
        self.canvas.set_image(np.full((2, 2), np.nan))
        self.canvas.set_display()
        np.testing.assert_equal(self.canvas.image_item.getLevels(), (0, 1))
        self.canvas.set_image(np.ones((2, 2)))
        low, high = self.canvas.image_item.getLevels()
        self.assertLess(low, 1)
        self.assertGreater(high, 1)

    def test_same_shape_updates_preserve_pan_and_zoom(self):
        source = np.arange(8000).reshape(80, 100)
        self.canvas.set_image(source)
        self.app.processEvents()
        self.canvas.view_box.setRange(xRange=(10, 40), yRange=(20, 45), padding=0)
        before = self.canvas.view_box.viewRange()
        self.canvas.set_image(source + 10)
        np.testing.assert_allclose(self.canvas.view_box.viewRange(), before)
        self.canvas.set_image(source, reset=True)
        self.assertFalse(np.allclose(self.canvas.view_box.viewRange(), before))
        self.assertTrue(self.canvas.view_box.state["yInverted"])

    def test_roi_bounds_are_detector_coordinates_and_stay_inside_image(self):
        self.canvas.set_image(np.zeros((50, 100)))
        changes = []
        self.canvas.roiChanged.connect(changes.append)
        self.canvas.set_roi_visible(True)
        self.canvas.roi.setSize((20, 10))
        self.canvas.roi.setPos((95, -30))
        self.assertEqual(self.canvas.roi_bounds(), (80, 0, 20, 10))
        self.assertEqual(changes[-1], (80, 0, 20, 10))
        self.canvas.set_image(np.zeros((1, 1)))
        self.assertEqual(self.canvas.roi_bounds(), (0, 0, 1, 1))

    def test_measurement_endpoints_report_pixel_distance_and_clear(self):
        self.canvas.set_image(np.zeros((100, 100)))
        changes = []
        self.canvas.measurementChanged.connect(changes.append)
        self.canvas.set_measure_visible(True)
        handles = self.canvas.measure_line.getHandles()
        self.canvas.measure_line.movePoint(handles[0], QtCore.QPointF(10, 20))
        self.canvas.measure_line.movePoint(handles[1], QtCore.QPointF(13, 24))
        self.assertEqual(changes[-1], "5.00 px")
        self.canvas.set_image(None)
        self.assertIsNone(self.canvas.image)
        self.assertIsNone(self.canvas.image_item.image)
        self.assertTrue(self.canvas.measurement_label.isHidden())
        self.assertEqual(changes[-1], "")
