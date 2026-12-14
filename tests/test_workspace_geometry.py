"""Demo geometry depths, volume orientation and connected viewer interactions."""

import os
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from qtpy import QtCore, QtTest, QtWidgets

from neutron_imaging_gui.workspace_geometry import GeometryPanel, VolumePanel, _max_volume_tilt
from neutron_imaging_gui.workspace_model import DemoData


class ViewerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        cls.demo = DemoData()

    def tearDown(self):
        self.panel.close()
        self.panel.deleteLater()
        self.app.processEvents()

    def show_panel(self, panel):
        self.panel = panel
        panel.resize(1000, 750)
        panel.show()
        self.app.processEvents()
        return panel

    def wait_until(self, predicate, message):
        deadline = time.monotonic() + 5
        while not predicate() and time.monotonic() < deadline:
            QtTest.QTest.qWait(5)
        self.assertTrue(predicate(), message)

    def wait_for_slices(self, panel):
        self.wait_until(lambda: not panel._slice_tasks and not panel._slice_timer.isActive(),
                        "Volume slices did not finish loading")

    def test_top_middle_bottom_are_actual_distinct_depth_slices(self):
        panel = self.show_panel(GeometryPanel(self.demo))
        self.assertEqual(len(set(panel.rows)), 3)
        self.assertLess(panel.rows[0], panel.rows[1])
        self.assertLess(panel.rows[1], panel.rows[2])
        for canvas, row in zip(panel.slice_canvases, panel.rows):
            np.testing.assert_allclose(canvas.image, self.demo.volume[row], atol=1e-7)
        for first, second in zip(panel.slice_canvases, panel.slice_canvases[1:]):
            self.assertFalse(np.array_equal(first.image, second.image))

    def test_row_edits_emit_and_geometry_updates_every_selected_height(self):
        panel = self.show_panel(GeometryPanel(self.demo))
        changes = []
        panel.rowsChanged.connect(changes.append)
        panel.row_spins[0].setValue(7)
        self.assertEqual(changes, [[7, panel.rows[1], panel.rows[2]]])
        panel.update_geometry(98.0, 0.8, rows=[5, 43, 91])
        self.assertEqual(panel.rows, [5, 43, 91])
        for canvas, row, line in zip(panel.slice_canvases, panel.rows, panel._row_lines):
            np.testing.assert_array_equal(canvas.image, self.demo.slice(row, 98.0, 0.8))
            self.assertEqual(line.value(), row + .5)
        np.testing.assert_array_equal(panel._fit_points.yData, [5, 43, 91])
        expected_center = 98.0 + (np.array(panel.rows) - 47.5) * np.tan(np.deg2rad(0.8))
        np.testing.assert_allclose(panel._fit_points.xData, expected_center)
        self.assertEqual(len(changes), 1)
        panel.comparison_combo.setCurrentIndex(1)
        for canvas, row in zip(panel.slice_canvases, panel.rows):
            np.testing.assert_array_equal(
                canvas.image, self.demo.slice(row, 98.0, 0.8, corrected=False)
            )

    def test_shared_levels_and_zoom_and_unavailable_geometry_clearing(self):
        panel = self.show_panel(GeometryPanel(self.demo))
        panel.set_display(gamma=1.4, low=2, high=98)
        expected = np.percentile(np.stack([c.image for c in panel.slice_canvases]), [2, 98])
        for canvas in panel.slice_canvases:
            np.testing.assert_allclose(canvas.image_item.getLevels(), expected)
        panel.slice_canvases[0].view_box.setRange(xRange=(25, 125), yRange=(20, 120))
        self.app.processEvents()
        for canvas in panel.slice_canvases[1:]:
            np.testing.assert_allclose(
                canvas.view_box.viewRange(),
                panel.slice_canvases[0].view_box.viewRange(),
                rtol=0.05,
                atol=2,
            )
        panel.shared_levels.setChecked(False)
        for canvas in panel.slice_canvases:
            np.testing.assert_allclose(
                canvas.image_item.getLevels(), np.percentile(canvas.image, [2, 98])
            )
        panel.set_available(False)
        self.assertTrue(panel.content.isHidden())
        for canvas in [panel.projection_canvas, *panel.slice_canvases]:
            self.assertIsNone(canvas.image)
            self.assertIsNone(canvas.image_item.image)
        panel.set_available(True)
        self.assertFalse(panel.content.isHidden())
        for canvas in panel.slice_canvases:
            self.assertIsNotNone(canvas.image)

    def test_volume_planes_and_slider_axes_follow_zyx_order(self):
        panel = self.show_panel(VolumePanel(self.demo))
        panel.set_indices(z=12, y=34, x=67)
        self.assertEqual(panel.indices, (12, 34, 67))
        np.testing.assert_array_equal(panel.canvases[0].image, self.demo.volume[12])
        np.testing.assert_array_equal(panel.canvases[1].image, self.demo.volume[:, :, 67])
        np.testing.assert_array_equal(panel.canvases[2].image, self.demo.volume[:, 34, :])
        self.assertEqual([s.value() for s in panel.sliders], [12, 67, 34])
        panel.sliders[0].setValue(15)
        panel.sliders[1].setValue(70)
        panel.sliders[2].setValue(40)
        self.assertEqual(panel.indices, (15, 40, 70))
        np.testing.assert_array_equal(panel.canvases[0].image, self.demo.volume[15])
        np.testing.assert_array_equal(panel.canvases[1].image, self.demo.volume[:, :, 70])
        np.testing.assert_array_equal(panel.canvases[2].image, self.demo.volume[:, 40, :])

    def test_volume_clicks_update_other_planes_and_crosshairs(self):
        panel = self.show_panel(VolumePanel(self.demo))
        panel.set_indices(z=12, y=34, x=67)
        # A sagittal view uses y horizontally and z vertically.
        canvas = panel.canvases[1]
        scene_point = canvas.view_box.mapViewToScene(QtCore.QPointF(65, 42))
        viewport_point = canvas.plot.mapFromScene(scene_point)
        QtTest.QTest.mouseClick(canvas.plot.viewport(), QtCore.Qt.LeftButton, pos=viewport_point)
        self.app.processEvents()
        # Integer screen positions can round to an adjacent source pixel.
        z, y, x = panel.indices
        self.assertLessEqual(abs(z - 42), 1)
        self.assertLessEqual(abs(y - 65), 1)
        self.assertEqual(x, 67)
        expected_crosshairs = ((x, y), (y, z), (x, z))
        for view, coordinates in zip(panel.canvases, expected_crosshairs):
            self.assertEqual((view.crosshair_x.value(), view.crosshair_y.value()),
                             tuple(index + .5 for index in coordinates))
            self.assertTrue(view.crosshair_x.isVisible())
            self.assertTrue(view.crosshair_y.isVisible())
        np.testing.assert_array_equal(panel.canvases[0].image, self.demo.volume[z])
        np.testing.assert_array_equal(panel.canvases[2].image, self.demo.volume[:, y, :])

    def test_volume_display_and_unavailable_data_clear_and_restore(self):
        panel = self.show_panel(VolumePanel(self.demo))
        panel.set_indices(z=9, y=20, x=30)
        panel.set_display(levels=(0.1, 0.7), gamma=1.5)
        for canvas in panel.canvases:
            np.testing.assert_allclose(canvas.image_item.getLevels(), (0.1, 0.7))
        panel.set_available(False)
        self.assertTrue(panel.content.isHidden())
        for canvas in panel.canvases:
            self.assertIsNone(canvas.image)
            self.assertIsNone(canvas.image_item.image)
            self.assertFalse(canvas.crosshair_x.isVisible())
            self.assertFalse(canvas.crosshair_y.isVisible())
        panel.set_indices(z=10)
        self.assertTrue(all(canvas.image is None for canvas in panel.canvases))
        panel.set_available(True)
        np.testing.assert_array_equal(panel.canvases[0].image, self.demo.volume[10])
        self.assertEqual(panel.indices, (10, 20, 30))

    def test_volume_toolbar_keeps_shared_fixed_levels_across_slices(self):
        panel = self.show_panel(VolumePanel(self.demo))
        source = LazyVolume(np.arange(9 * 10 * 11, dtype=np.float32).reshape(9, 10, 11))
        panel.set_volume(source)
        self.wait_for_slices(panel)
        controls = panel.level_controls
        self.assertFalse(controls.raw_toggle.isChecked())
        self.assertEqual(panel.levels.percentiles, (1, 99))
        controls.sliders["low"].setValue(120)
        controls.sliders["high"].setValue(900)
        self.assertEqual(panel.levels.percentiles, (12, 90))
        controls.colormap.setCurrentText("magma")
        controls.sliders["gamma"].setValue(680)
        controls.raw_toggle.click()
        snapshot = panel.workspace_view()
        self.assertEqual(len(source.reads), 3)
        panel.sliders[0].setValue(2)
        self.wait_for_slices(panel)
        self.assertEqual(len(source.reads), 4)
        self.assertEqual(panel.workspace_view(), snapshot)
        for canvas in panel.canvases:
            np.testing.assert_allclose(canvas.image_item.getLevels(), snapshot["display"]["limits"])
        controls.reset_button.click()
        self.assertFalse(panel.levels.raw)
        panel.restore_workspace_view(snapshot)
        self.assertEqual(panel.workspace_view(), snapshot)
        self.assertEqual(len(source.reads), 4)

    def test_crosshair_drag_loads_only_linked_plane_on_release(self):
        panel = self.show_panel(VolumePanel(self.demo))
        source = LazyVolume(np.arange(10 * 11 * 12).reshape(10, 11, 12))
        panel.set_volume(source)
        self.wait_for_slices(panel)
        axial, sagittal, coronal = panel.canvases
        self.assertFalse(axial.crosshair_x.movable)
        panel.drag_crosshairs.click()
        self.assertTrue(axial.crosshair_x.movable)
        axial.crosshair_x.setPos(3.7)
        self.assertEqual(len(source.reads), 3)
        axial.crosshair_x.sigPositionChangeFinished.emit(axial.crosshair_x)
        self.assertEqual(panel.indices, (5, 5, 3))
        self.assertEqual(coronal.crosshair_x.value(), 3.5)
        self.assertEqual(axial.crosshair_x.value(), 3.5)
        self.wait_for_slices(panel)
        self.assertEqual(len(source.reads), 4)
        np.testing.assert_array_equal(sagittal.image, source.data[:, :, 3])
        coronal.crosshair_y.setPos(7.1)
        coronal.crosshair_y.sigPositionChangeFinished.emit(coronal.crosshair_y)
        self.assertEqual(panel.indices, (7, 5, 3))
        self.wait_for_slices(panel)
        np.testing.assert_array_equal(axial.image, source.data[7, :, :])
        self.assertEqual(len(source.reads), 5)
        panel.drag_crosshairs.click()
        self.assertFalse(coronal.crosshair_y.movable)

    def test_slow_slice_read_keeps_navigation_live_and_coalesces_to_latest_selection(self):
        panel = self.show_panel(VolumePanel(self.demo))
        source = BlockingVolume(np.arange(12 * 11 * 10).reshape(12, 11, 10))
        panel.set_volume(source)
        self.wait_for_slices(panel)
        old_axial_image = panel.canvases[0].image
        source.block_at = (1, slice(None), slice(None))
        try:
            panel.set_indices(z=1)
            self.wait_until(source.read_started.is_set, "Axial worker did not start")
            self.assertNotEqual(source.read_thread, threading.get_ident())
            panel.sliders[0].setValue(2)
            panel.sliders[0].setValue(3)
            panel.sliders[0].setValue(4)
            self.assertEqual(panel.indices[0], 4)
            self.assertIs(panel.canvases[0].image, old_axial_image)
            for canvas in panel.canvases[1:]:
                self.assertEqual(canvas.crosshair_y.value(), 4.5)
            self.assertEqual(source.reads[3:], [source.block_at])
        finally:
            source.allow_read.set()
        with patch.object(panel.canvases[0], "set_image", wraps=panel.canvases[0].set_image) as paint:
            self.wait_for_slices(panel)
            self.assertEqual(paint.call_count, 1)
        self.assertEqual(source.reads[3:], [source.block_at, (4, slice(None), slice(None))])
        np.testing.assert_array_equal(panel.canvases[0].image, source.data[4])

    def test_switching_volumes_discards_results_from_an_in_flight_read(self):
        panel = self.show_panel(VolumePanel(self.demo))
        source = BlockingVolume(np.ones((7, 8, 9)))
        replacement = LazyVolume(np.full(source.shape, 2.0))
        source.block_at = (3, slice(None), slice(None))
        try:
            panel.set_volume(source)
            self.wait_until(source.read_started.is_set, "Initial volume read did not start")
            panel.set_volume(replacement)
            self.assertTrue(all(canvas.image is None for canvas in panel.canvases))
        finally:
            source.allow_read.set()
        with patch.object(panel.canvases[0], "set_image", wraps=panel.canvases[0].set_image) as paint:
            self.wait_for_slices(panel)
            self.assertEqual(paint.call_count, 1)
        self.assertEqual([key for key in source.reads if isinstance(key[0], int)], [source.block_at])
        self.assertEqual(len(replacement.reads), 3)
        for canvas in panel.canvases:
            np.testing.assert_array_equal(canvas.image, 2.0)

    def test_superseded_chunked_side_view_stops_after_its_current_block(self):
        panel = self.show_panel(VolumePanel(self.demo))
        source = BlockingVolume(np.arange(8 ** 3, dtype=np.float32).reshape(8, 8, 8))
        source.chunks = (2, 4, 4)
        source.dtype = source.data.dtype
        with patch("neutron_imaging_gui.workspace_geometry._SLICE_READ_BATCH_BYTES", 256):
            panel.set_volume(source)
            self.wait_for_slices(panel)
            source.reads.clear()
            self.assertFalse(panel._slice_errors)
            source.block_at = (slice(0, 2), slice(None), 2)
            try:
                panel.set_indices(x=2)
                self.wait_until(source.read_started.is_set, "Side view worker did not start")
                panel.set_indices(x=6)
                panel.set_indices(z=2)
                self.wait_until(lambda: np.array_equal(panel.canvases[0].image, source.data[2]),
                                "A blocked sagittal read delayed an independent axial read")
            finally:
                source.allow_read.set()
            self.wait_for_slices(panel)
        self.assertEqual([key for key in source.reads if isinstance(key[2], int)], [source.block_at] + [
            (slice(start, start + 2), slice(None), 6) for start in range(0, 8, 2)
        ])
        np.testing.assert_array_equal(panel.canvases[1].image, source.data[:, :, 6])

    def test_physical_tilt_samples_three_planes_and_keeps_native_data(self):
        panel = self.show_panel(VolumePanel(self.demo))
        z, y, x = np.indices((15, 17, 19), dtype=np.float32)
        data = 2 * z + 3 * y + 5 * x
        reads = []

        class BoundedVolume:
            shape = data.shape
            dtype = data.dtype
            chunks = (1, 8, 8)

            def __getitem__(self, key):
                selected = data[key]
                if selected.size >= data.size:
                    raise AssertionError("Whole volume read")
                reads.append(key)
                return selected

        panel.set_volume(BoundedVolume(), pixel_spacing_mm=(2, 1, 1))
        panel.set_indices(7, 4, 9)
        self.wait_for_slices(panel)
        count = len(reads)
        panel.tilt.setValue(12)
        self.wait_for_slices(panel)
        self.assertEqual(len(reads), count + 3)
        angle = np.deg2rad(12)
        native_z = (z - 7) * np.cos(angle) - (y - 8) * np.sin(angle) / 2 + 7
        native_y = (z - 7) * 2 * np.sin(angle) + (y - 8) * np.cos(angle) + 8
        expected = 2 * native_z + 3 * native_y + 5 * x
        expected[(native_z < 0) | (native_z > 14) | (native_y < 0) | (native_y > 16)] = np.nan
        for canvas, reference in zip(panel.canvases, (expected[7], expected[:, :, 9], expected[:, 4])):
            np.testing.assert_allclose(canvas.image, reference, rtol=1e-5)
        self.assertIn("X tilt +12.0°", panel.notice.text())
        self.assertIn("z′", panel.position_labels[0].text())
        self.assertEqual(panel.native_indices(), (7, 4, 9))
        np.testing.assert_array_equal(panel.native_axial_slice(), data[7])
        panel.set_indices(11, 12, 9)
        self.assertEqual(panel.native_indices(), (10, 14, 9))
        np.testing.assert_array_equal(panel.native_axial_slice(), data[10])
        snapshot = panel.workspace_view()
        panel.tilt.setValue(0)
        self.wait_for_slices(panel)
        np.testing.assert_array_equal(panel.canvases[0].image, data[11])
        panel.restore_workspace_view(snapshot)
        self.assertEqual(panel.tilt.value(), 12)

    def test_large_volume_tilt_budget_uses_only_shape_and_chunks(self):
        self.show_panel(VolumePanel(self.demo))

        class ShapeOnlyVolume:
            shape = (961, 3552, 3552)
            dtype = np.dtype("float32")
            chunks = (1, 256, 256)

            def __getitem__(self, key):
                raise AssertionError("Tilt availability must inspect metadata only")

        source = ShapeOnlyVolume()
        self.assertEqual(_max_volume_tilt(source, source.shape, (.05, .04, .04)), 0)

    def test_measured_geometry_uses_actual_shape_and_observed_centers(self):
        panel = self.show_panel(GeometryPanel(self.demo))
        projection = np.arange(21*31, dtype=float).reshape(21, 31)
        geometry = {"center_col": 14.3, "roll_deg": 4, "reference_row": 10,
                    "pixel_width": 2, "pixel_height": 1,
                    "rows": [2, 8, 14, 19], "centers": [14, 14.2, 14.5, 14.6]}
        with patch.object(self.demo, "projection", side_effect=AssertionError("Demo projection read")), \
             patch.object(self.demo, "slice", side_effect=AssertionError("Demo reconstruction read")):
            panel.set_real_data(projection, geometry, pixel_size_mm=.2)
            np.testing.assert_array_equal(panel.projection_canvas.image, projection)
            self.assertEqual([spin.maximum() for spin in panel.row_spins], [20]*3)
            self.assertEqual(panel.rows, [2, 10, 18])
            expected = 14.3 + (np.arange(21)-10)*np.tan(np.deg2rad(4))/2
            np.testing.assert_allclose(panel._axis_curve.xData, expected)
            np.testing.assert_array_equal(panel._fit_points.xData, geometry["centers"])
            self.assertTrue(all(canvas.image is None for canvas in panel.slice_canvases))
            self.assertFalse(panel.comparison_combo.isEnabled())
            self.assertNotIn("DEMO", panel.notice.text())
            self.assertIn("2.00 mm", panel.position_labels[1].text())
            panel.set_available(False)
            panel.set_available(True)
            np.testing.assert_array_equal(panel.projection_canvas.image, projection)
            self.assertTrue(all(canvas.image is None for canvas in panel.slice_canvases))

    def test_real_reconstruction_slices_are_invalidated_only_by_geometry_changes(self):
        panel = self.show_panel(GeometryPanel(self.demo))
        projection = np.ones((13, 25))
        rows = [1, 6, 11]
        slices = {row: np.full((7, 7), row+.1) for row in rows}
        panel.set_real_data(projection, {"center_col": 12.2, "roll_deg": .8},
                            slices=slices, rows=rows)
        panel.update_geometry(12.2, .8, rows=rows)
        for canvas, row in zip(panel.slice_canvases, rows):
            np.testing.assert_array_equal(canvas.image, slices[row])
        panel.row_spins[0].setValue(2)
        self.assertIsNone(panel.slice_canvases[0].image)
        np.testing.assert_array_equal(panel.slice_canvases[1].image, slices[6])
        panel.update_geometry(12.4, .8)
        self.assertTrue(all(canvas.image is None for canvas in panel.slice_canvases))
        self.assertEqual(panel._real_slices, {})
        np.testing.assert_array_equal(panel.projection_canvas.image, projection)
        self.assertIn("Run reconstruction", panel.notice.text())

    def test_real_manual_axis_does_not_fabricate_center_measurements(self):
        panel = self.show_panel(GeometryPanel(self.demo))
        panel.set_real_data(np.ones((15, 21)), {"center_col": 10.2, "roll_deg": 1.3})
        self.assertIsNone(panel._fit_points.xData)
        self.assertIsNone(panel._fit_points.yData)
        self.assertIn("not measured", panel.fit_plot.getPlotItem().titleLabel.text)
        self.assertNotIn("center measurements", panel.notice.text())
        np.testing.assert_allclose(panel._fit_curve.xData,
            10.2 + (np.arange(15)-7)*np.tan(np.deg2rad(1.3)))
        panel.update_geometry(10.4, 1.5)
        self.assertIsNone(panel._fit_points.xData)
        panel.set_real_data(np.ones((15, 21)), {
            "center_col": 10.4, "roll_deg": 1.5,
            "rows": [1, 7, 13], "centers": [10.2, 10.4, 10.6]})
        np.testing.assert_array_equal(panel._fit_points.xData, [10.2, 10.4, 10.6])
        self.assertIn("Measured centers", panel.fit_plot.getPlotItem().titleLabel.text)

    def test_learned_sweep_displays_all_scores_and_tracks_working_center(self):
        panel = self.show_panel(GeometryPanel(self.demo))
        projection = np.ones((15, 21))
        panel.set_real_data(projection, {
            "center_col": 10.2, "roll_deg": 0.7,
            "candidate_centers": [9.2, 10.2, 11.2], "candidate_scores": [0.2, 0.9, 0.3],
        })
        self.assertIs(panel.diagnostic_plots.currentWidget(), panel.score_plot)
        np.testing.assert_allclose(panel.score_curve.yData, [0.2, 0.9, 0.3])
        panel.update_geometry(10.4, 0.7)
        self.assertEqual(panel.score_marker.value(), 10.4)
        panel.set_real_data(projection, {"center_col": 10.4, "roll_deg": 0.7})
        self.assertIs(panel.diagnostic_plots.currentWidget(), panel.fit_plot)
        self.assertEqual((panel._axis_curve.pos().x(), panel._axis_curve.pos().y()), (.5, .5))

    def test_real_volume_reads_only_three_planes_and_uses_actual_axes(self):
        panel = self.show_panel(VolumePanel(self.demo))
        source = LazyVolume(np.arange(7*11*13).reshape(7, 11, 13))
        panel.set_volume(source, pixel_size_mm=.4, label="Measured reconstruction")
        self.wait_for_slices(panel)
        self.assertEqual(len(source.reads), 3)
        self.assertEqual([slider.maximum() for slider in panel.sliders], [6, 12, 10])
        self.assertEqual(panel.indices, (3, 5, 6))
        np.testing.assert_array_equal(panel.canvases[0].image, source.data[3])
        np.testing.assert_array_equal(panel.canvases[1].image, source.data[:, :, 6])
        np.testing.assert_array_equal(panel.canvases[2].image, source.data[:, 5, :])
        panel.set_display(low=2, high=98, gamma=1.3)
        self.assertEqual(len(source.reads), 3)
        panel.set_indices(z=1, y=8, x=12)
        self.wait_for_slices(panel)
        self.assertEqual(len(source.reads), 6)
        np.testing.assert_array_equal(panel.canvases[0].image, source.data[1])
        self.assertIn("0.40 mm", panel.position_labels[0].text())
        self.assertIn("7 × 11 × 13", panel.notice.text())
        self.assertIn("Measured reconstruction", panel.canvases[0].title_label.text())

    def test_disabling_and_clearing_real_volume_cannot_restore_demo(self):
        panel = self.show_panel(VolumePanel(self.demo))
        source = LazyVolume(np.full((5, 6, 7), 8.3))
        panel.set_volume(source)
        panel.set_available(False)
        count = len(source.reads)
        panel.set_indices(z=2)
        self.assertEqual(len(source.reads), count)
        self.assertTrue(all(canvas.image is None for canvas in panel.canvases))
        panel.set_available(True)
        self.wait_for_slices(panel)
        np.testing.assert_array_equal(panel.canvases[0].image, source.data[2])
        self.assertNotIn("DEMO", panel.notice.text())
        panel.set_volume(None)
        panel.set_available(True)
        self.assertTrue(all(canvas.image is None for canvas in panel.canvases))
        self.assertTrue(panel.content.isHidden())

    def test_geometry_detector_height_calibrates_positions_and_projection_aspect(self):
        panel = self.show_panel(GeometryPanel(self.demo))
        projection = np.ones((21, 31))
        geometry = {"center_col": 14.3, "roll_deg": 4, "reference_row": 10,
                    "pixel_width": 2, "pixel_height": 1}
        panel.set_real_data(projection, geometry, pixel_size_mm=.2, pixel_height_mm=.1)
        self.assertIn("1.00 mm", panel.position_labels[1].text())
        self.assertAlmostEqual(panel.projection_canvas.view_box.getAspectRatio(), 2.)
        self.assertEqual((panel._axis_curve.pos().x(), panel._axis_curve.pos().y()), (.5, .5))
        expected = 14.3 + (np.arange(21) - 10) * np.tan(np.deg2rad(4)) / 2
        np.testing.assert_allclose(panel._axis_curve.xData, expected)
        # Manual geometry uses the supplied detector pitches when its model
        # does not already carry an explicit pixel ratio.
        panel.set_real_data(projection, {"center_col": 14.3, "roll_deg": 4},
                            pixel_size_mm=.2, pixel_height_mm=.4)
        expected = 14.3 + (np.arange(21) - 10) * np.tan(np.deg2rad(4)) * 2
        np.testing.assert_allclose(panel._axis_curve.xData, expected)
        self.assertIn("4.00 mm", panel.position_labels[1].text())

    def test_anisotropic_volume_reports_source_indices_world_positions_and_aspect(self):
        panel = self.show_panel(VolumePanel(self.demo))
        source = LazyVolume(np.arange(7 * 11 * 13).reshape(7, 11, 13))
        panel.set_volume(source, pixel_spacing_mm=(.6, .3, .2),
                         index_origin=(10, 20, 30), world_origin_mm=(7., -2., -3.))
        panel.set_indices(z=1, y=4, x=6)
        self.wait_for_slices(panel)
        self.assertEqual([label.text() for label in panel.position_labels],
                         ["z 11 · 7.60 mm", "x 36 · -1.80 mm", "y 24 · -0.80 mm"])
        np.testing.assert_allclose(
            [canvas.view_box.getAspectRatio() for canvas in panel.canvases],
            [2/3, .5, 1/3])
        expected_crosshairs = ((6, 4), (4, 1), (6, 1))
        for view, coordinates in zip(panel.canvases, expected_crosshairs):
            self.assertEqual((view.crosshair_x.value(), view.crosshair_y.value()),
                             tuple(index + .5 for index in coordinates))

    def test_same_volume_reattachment_preserves_selection_planes_and_zoom(self):
        panel = self.show_panel(VolumePanel(self.demo))
        source = LazyVolume(np.arange(7 * 11 * 13).reshape(7, 11, 13))
        panel.set_volume(source, pixel_spacing_mm=(.6, .3, .2), index_origin=(10, 20, 30))
        self.wait_for_slices(panel)
        panel.set_indices(z=1, y=4, x=8)
        self.wait_for_slices(panel)
        self.assertEqual(len(source.reads), 6)
        panel.canvases[0].view_box.setRange(xRange=(2, 8), yRange=(1, 6), padding=0)
        before = panel.canvases[0].view_box.viewRange()
        arrays = tuple(canvas.image for canvas in panel.canvases)
        with patch.object(panel.canvases[0], "set_image") as axial, \
             patch.object(panel.canvases[1], "set_image") as sagittal, \
             patch.object(panel.canvases[2], "set_image") as coronal:
            panel.set_volume(source, pixel_spacing_mm=(.6, .3, .2),
                             index_origin=(10, 20, 30), label="Reattached")
            self.assertFalse(any(mock.called for mock in (axial, sagittal, coronal)))
        self.assertEqual(panel.indices, (1, 4, 8))
        self.assertEqual(len(source.reads), 6)
        np.testing.assert_allclose(panel.canvases[0].view_box.viewRange(), before)
        for canvas, array in zip(panel.canvases, arrays):
            self.assertIs(canvas.image, array)
        self.assertIn("z 11 · 6.60 mm", panel.position_labels[0].text())
        # Only the axial plane changes when browsing z alone.
        panel.set_indices(z=2)
        self.wait_for_slices(panel)
        self.assertEqual(len(source.reads), 7)
        replacement = LazyVolume(np.full(source.shape, 3.5))
        panel.set_volume(replacement)
        self.wait_for_slices(panel)
        self.assertEqual(panel.indices, (3, 5, 6))
        self.assertEqual(len(replacement.reads), 3)
        self.assertEqual(len(source.reads), 7)
        np.testing.assert_array_equal(panel.canvases[0].image, replacement.data[3])

    def test_volume_clear_then_same_source_reload_stays_lazy_and_real(self):
        panel = self.show_panel(VolumePanel(self.demo))
        source = LazyVolume(np.full((5, 6, 7), 8.3))
        panel.set_volume(source, pixel_spacing_mm=(.4, .2, .1))
        self.wait_for_slices(panel)
        panel.set_available(False)
        panel.set_volume(source, pixel_spacing_mm=(.4, .2, .1))
        self.wait_for_slices(panel)
        self.assertEqual(len(source.reads), 6)
        np.testing.assert_array_equal(panel.canvases[1].image, source.data[:, :, 3])
        panel.set_volume(None)
        panel.set_available(True)
        self.assertTrue(all(canvas.image is None for canvas in panel.canvases))
        self.assertEqual(len(source.reads), 6)
        self.assertNotIn("DEMO", panel.notice.text())

    def test_invalid_calibration_is_rejected_before_replacing_data(self):
        panel = self.show_panel(VolumePanel(self.demo))
        source = LazyVolume(np.ones((3, 4, 5)))
        for options in (
            {"pixel_spacing_mm": (1, 0, 1)},
            {"pixel_spacing_mm": (1, np.nan, 1)},
            {"pixel_spacing_mm": (1, 2)},
            {"index_origin": (0, np.inf, 0)},
            {"world_origin_mm": (0, np.nan, 0)},
            {"world_origin_mm": (0, 0)},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                panel.set_volume(source, **options)
        self.assertEqual(source.reads, [])
        geometry_panel = GeometryPanel(self.demo)
        try:
            for pitch in (0, -1, np.nan, np.inf):
                with self.subTest(height=pitch), self.assertRaises(ValueError):
                    geometry_panel.set_real_data(np.ones((3, 4)), pixel_height_mm=pitch)
            with self.assertRaises(ValueError):
                geometry_panel.set_real_data(np.ones((3, 4)), {"pixel_width": 0})
        finally:
            geometry_panel.close()
            geometry_panel.deleteLater()


class LazyVolume:
    """Reject accidental materialization and record all bounded plane reads."""

    def __init__(self, data):
        self.data = data
        self.shape = data.shape
        self.reads = []

    def __array__(self, *args, **kwargs):
        raise AssertionError("The complete lazy reconstruction must not be loaded")

    def __getitem__(self, key):
        self.reads.append(key)
        if len(key) != 3 or sum(isinstance(value, int) for value in key) != 1:
            raise AssertionError(f"Expected one 2-D orthogonal plane, received {key}")
        return self.data[key]


class BlockingVolume(LazyVolume):
    """Pause one storage read until the test releases it."""

    def __init__(self, data):
        super().__init__(data)
        self.block_at = None
        self.read_started = threading.Event()
        self.allow_read = threading.Event()
        self.read_thread = None

    def __getitem__(self, key):
        plane = super().__getitem__(key)
        if key == self.block_at:
            self.read_thread = threading.get_ident()
            self.read_started.set()
            if not self.allow_read.wait(5):
                raise TimeoutError("The test did not release the paused volume read")
        return plane


if __name__ == "__main__":
    unittest.main()
