"""Actual Qt double-clicks fit scientific images and quantitative figures."""

import os
import unittest
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from qtpy import QtCore, QtTest, QtWidgets
from neutron_imaging_gui.workspace_widgets import ImageCanvas, plot_widget
from neutron_imaging_gui.workspace import WorkspaceWindow
from neutron_imaging_gui.view_navigation import fit_matplotlib, install_view_all


class ViewNavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_image_double_click_fits_data_without_moving_roi_or_changing_values(self):
        view = ImageCanvas()
        view.resize(600, 450)
        view.show()
        data = np.arange(30 * 50).reshape(30, 50)
        view.set_image(data)
        view.set_roi_visible(True)
        view.roi.setPos((8, 9))
        view.roi.setSize((10, 7))
        original = view.roi_bounds()
        self.app.processEvents()
        view.view_box.setRange(xRange=(15, 20), yRange=(15, 20), padding=0)
        QtTest.QTest.mouseDClick(
            view.plot.viewport(), QtCore.Qt.LeftButton, pos=view.plot.viewport().rect().center()
        )
        self.app.processEvents()
        xr, yr = view.view_box.viewRange()
        self.assertLessEqual(xr[0], 0)
        self.assertGreaterEqual(xr[1], 50)
        self.assertLessEqual(yr[0], 0)
        self.assertGreaterEqual(yr[1], 30)
        self.assertEqual(view.roi_bounds(), original)
        np.testing.assert_array_equal(view.image, data)
        view.close()
        view.deleteLater()

    def test_plot_double_click_autoranges_curve(self):
        plot = plot_widget()
        plot.resize(600, 300)
        plot.show()
        plot.plot([0, 10, 20], [2, 9, 4])
        self.app.processEvents()
        plot.setRange(xRange=(4, 5), yRange=(3, 4), padding=0)
        QtTest.QTest.mouseDClick(
            plot.viewport(), QtCore.Qt.LeftButton, pos=plot.viewport().rect().center()
        )
        self.app.processEvents()
        xr, yr = plot.getViewBox().viewRange()
        self.assertLessEqual(xr[0], 0)
        self.assertGreaterEqual(xr[1], 20)
        self.assertLessEqual(yr[0], 2)
        self.assertGreaterEqual(yr[1], 9)
        plot.close()
        plot.deleteLater()

    def test_matplotlib_canvas_double_click_relims_image(self):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

        figure = Figure()
        canvas = FigureCanvasQTAgg(figure)
        axis = figure.add_subplot(111)
        axis.imshow(np.ones((12, 18)))
        axis.set_xlim(3, 4)
        axis.set_ylim(5, 6)
        install_view_all(canvas, lambda: fit_matplotlib(canvas))
        QtTest.QTest.mouseDClick(canvas, QtCore.Qt.LeftButton, pos=QtCore.QPoint(20, 20))
        self.assertLess(min(axis.get_xlim()), 0)
        self.assertGreater(max(axis.get_xlim()), 17)
        self.assertLess(min(axis.get_ylim()), 0)
        self.assertGreater(max(axis.get_ylim()), 11)
        canvas.close()
        canvas.deleteLater()

    def test_new_scientific_workspace_does_not_prompt_to_save_unedited_defaults(self):
        from neutron_imaging_gui.live_workspace import LiveWorkspaceWindow
        window=LiveWorkspaceWindow(empty=True)
        self.assertFalse(window.dirty)
        window.close();window.deleteLater()

    def test_dataset_continue_has_no_preceding_stretch_and_demo_is_only_in_menu(self):
        window = WorkspaceWindow(empty=True)
        layout = window.data_inspector.layout()
        buttons = window.data_inspector.findChildren(QtWidgets.QPushButton)
        self.assertFalse(any(button.text() == "Load demo dataset" for button in buttons))
        button = next(button for button in buttons if button.text() == "Continue")
        index = next(i for i in range(layout.count()) if layout.itemAt(i).widget() is button)
        self.assertTrue(all(layout.itemAt(i).spacerItem() is None for i in range(index)))
        self.assertTrue(
            any(
                action.text() == "Load demo workspace"
                for action in window.menuBar().actions()[0].menu().actions()
            )
        )
        window.dirty = False
        window.close()
        window.deleteLater()
