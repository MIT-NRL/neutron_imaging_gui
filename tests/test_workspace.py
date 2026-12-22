"""Behavior checks for the frontend before reconstruction backend integration."""

import gc
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import tifffile
from qtpy import QtCore, QtTest, QtWidgets

from neutron_imaging_gui.workspace import WorkspaceWindow
from neutron_imaging_gui.workspace_model import load_session, save_session


class WorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.exceptions = []
        self.previous_hook = sys.excepthook
        sys.excepthook = lambda *args: self.exceptions.append(args)
        self.window = WorkspaceWindow()
        self.window._workspace_settings = QtCore.QSettings(
            str(self.root / "workspace-settings.ini"), QtCore.QSettings.IniFormat
        )
        self.window._recovery_dir = self.root / "recovery"
        self.window.resize(1400, 900)
        self.window.show()
        self.app.processEvents()

    def tearDown(self):
        self.window.dirty = False
        self.window.close()
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        self.app.processEvents()
        sys.excepthook = self.previous_hook
        self.temp.cleanup()
        gc.collect()
        self.assertFalse(self.exceptions, self.exceptions)

    def test_about_shows_versions_and_repository_links(self):
        help_menu = next(a.menu() for a in self.window.menuBar().actions()
                         if a.text().replace("&", "") == "Help")
        about = next(a for a in help_menu.actions() if a.text() == "About Neutron Imaging")
        with mock.patch("neutron_imaging_gui.workspace.__version__", "1.2.3"), \
                mock.patch("neutron_imaging_gui.version", return_value="4.5.6") as lookup:
            about.trigger()
        lookup.assert_called_once_with("neutron-imaging-tools")
        dialog = self.app.activeModalWidget()
        self.assertEqual(dialog.windowTitle(), "About Neutron Imaging")
        labels = dialog.findChildren(QtWidgets.QLabel)
        self.assertTrue({"1.2.3", "4.5.6"} <= {label.text() for label in labels})
        links = [label for label in labels if label.openExternalLinks()]
        self.assertEqual(len(links), 2)
        for link, repo in zip(links, ("neutron_imaging_gui", "NeutronImagingTools")):
            self.assertIn(f'href="https://github.com/MIT-NRL/{repo}"', link.text())
        dialog.findChild(QtWidgets.QDialogButtonBox).button(QtWidgets.QDialogButtonBox.Close).click()
        self.assertFalse(dialog.isVisible())

    def test_geometry_uses_three_distinct_heights_and_invalidates_adoption(self):
        w = self.window
        self.assertEqual(w.stage, "Geometry")
        self.assertEqual(w.geometry_panel.rows, [10, 48, 85])
        for row, canvas in zip(w.geometry_panel.rows, w.geometry_panel.slice_canvases):
            np.testing.assert_array_equal(canvas.image, w.demo.slice(row))
        w.adopt_geometry()
        self.assertTrue(w.session["geometry"]["adopted"])
        w.roll_spin.setValue(1.2)
        self.assertFalse(w.session["geometry"]["adopted"])
        self.assertFalse(np.array_equal(w.geometry_panel.slice_canvases[0].image, w.demo.slice(10)))
        w.geometry_panel.comparison_combo.setCurrentIndex(1)
        self.assertTrue(w.uncorrected_check.isChecked())
        w.center_spin.setValue(96)
        self.assertEqual(w.geometry_panel.comparison_combo.currentIndex(), 1)

    def test_imported_data_cannot_display_demo_reconstructions_or_submit(self):
        w = self.window
        path = self.root / "sample.tif"
        array = np.arange(320, dtype=np.uint16).reshape(16, 20)
        tifffile.imwrite(path, array)
        loop = QtCore.QEventLoop()
        timer = QtCore.QTimer()
        timer.timeout.connect(lambda: loop.quit() if w._preview is not None else None)
        timer.start(20)
        QtCore.QTimer.singleShot(5000, loop.quit)
        w.add_source_paths("projections", [str(path)])
        if w._preview is None:
            loop.exec_()
        timer.stop()
        self.assertFalse(w.session["demo"])
        np.testing.assert_array_equal(w.data_canvas.image, array)
        self.assertIsNone(w.geometry_panel.slice_canvases[0].image)
        self.assertIsNone(w.volume_panel.canvases[0].image)
        self.assertFalse(w.simulate_button.isEnabled())
        self.assertFalse(w.estimate_button.isEnabled())
        w.simulate_reconstruction()
        self.assertEqual(w.jobs, [])

    def test_center_sweep_keeps_geometry_and_promotion_restores_it(self):
        w = self.window
        w.center_spin.setValue(96.2)
        w.roll_spin.setValue(0.55)
        w.geometry_panel.row_spins[0].setValue(7)
        w.center_sweep()
        self.assertEqual(len(w.session["trials"]), 3)
        self.assertEqual(w.stage, "Trials")
        w.trial_table.selectRow(2)
        w.center_spin.setValue(92)
        w.promote_trial()
        self.assertEqual(w.stage, "Run")
        self.assertAlmostEqual(w.center_spin.value(), 96.7)
        self.assertAlmostEqual(w.roll_spin.value(), 0.55)
        self.assertEqual(w.geometry_panel.rows[0], 7)
        self.assertTrue(w.session["geometry"]["adopted"])

    def test_simulation_stops_resumes_and_freezes_settings_without_external_calls(self):
        w = self.window
        w.adopt_geometry()
        with mock.patch("subprocess.run", side_effect=AssertionError("External command")):
            w.simulate_reconstruction()
            w._job_timer.stop()
            for _ in range(4):
                w._advance_demo_job()
            w.stop_demo_job()
            self.assertEqual(w.jobs[0]["status"], "Interrupted")
            self.assertEqual(w.jobs[0]["progress"], 4)
            w.method_combo.setCurrentText("FBP")
            w.resume_demo_job()
            w._job_timer.stop()
            self.assertEqual(w.jobs[0]["settings"]["method"], "RWLS + TV")
            while w._active_job is not None:
                w._advance_demo_job()
            self.assertEqual(w.jobs[0]["status"], "Complete")
            self.assertEqual(w.jobs[0]["progress"], 64)

    def test_workspace_restores_named_real_session_and_backend_controls(self):
        w = self.window
        w.estimator_combo.setCurrentText("Phase correlation")
        w.correction_combo.setCurrentText("Resample projections")
        w.backend_combo.setCurrentText("TomoCuPy")
        w.method_combo.setCurrentText("lprec")
        self.assertEqual(w.session["reconstruction"]["method"], "lprec")
        path = self.root / "workspace.json"
        w.session["name"] = "Reviewed experiment"
        w.session["demo"] = False
        w.session["stages"]["Tomography"] = "Dataset"
        save_session(w.session, path)
        w.dirty = False
        self.assertTrue(w.open_session_path(path))
        self.assertEqual(w.session["name"], "Reviewed experiment")
        self.assertEqual(w.backend_combo.currentText(), "TomoCuPy")
        self.assertEqual(w.method_combo.currentText(), "lprec")
        self.assertEqual(w.estimator_combo.currentText(), "Phase correlation")
        self.assertEqual(w.correction_combo.currentText(), "Resample projections")
        w.session_path = path
        self.assertTrue(w.save_workspace())
        self.assertEqual(load_session(path)["name"], "Reviewed experiment")

    def test_legacy_tomography_stage_keys_open_under_the_current_tab_names(self):
        w = self.window
        for stage, title, page in (
            ("Prepare", "Preprocessing", w.preprocess_page),
            ("Postprocess", "Postprocessing", w.volume_panel),
            ("Results", "Recon Viewer", w.volume_panel),
        ):
            with self.subTest(stage=stage):
                w.session["stages"]["Tomography"] = stage
                path = self.root / f"{stage}.json"
                save_session(w.session, path)
                self.assertTrue(w.open_session_path(path))
                self.assertEqual(w.stage, stage)
                self.assertEqual(w.stage_bar.tabText(w.stage_bar.currentIndex()), title)
                self.assertIs(w.views.currentWidget(), page)
                self.assertTrue(w.save_workspace())
                self.assertEqual(load_session(path)["stages"]["Tomography"], stage)

    def test_unnamed_workspace_autosaves_and_can_be_recovered_before_naming(self):
        w = self.window
        w.new_workspace()
        w._autosave_timer.setInterval(1)
        w.name_edit.clear()
        QtTest.QTest.keyClicks(w.name_edit, "Early work")
        QtTest.QTest.qWait(40)
        draft = w._recovery_path
        self.assertIsNotNone(draft)
        self.assertIsNone(w.session_path)
        self.assertTrue(w.dirty)
        self.assertEqual(load_session(draft)["name"], "Early work")
        w.name_edit.clear()
        QtTest.QTest.keyClicks(w.name_edit, "Edited draft")
        w._autosave_workspace()
        self.assertEqual(list(w._recovery_dir.iterdir()), [draft])
        self.assertEqual(load_session(draft)["name"], "Edited draft")

        recovered = WorkspaceWindow(empty=True)
        recovered._workspace_settings = w._workspace_settings
        recovered._recovery_dir = w._recovery_dir
        try:
            recovered._show_recovery_workspaces()
            action = recovered.recovery_menu.actions()[0]
            self.assertIn("Edited draft", action.text())
            action.trigger()
            self.assertIsNone(recovered.session_path)
            self.assertEqual(recovered.session["name"], "Edited draft")
            final = self.root / "saved.nig.json"
            with mock.patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(final), "")):
                self.assertTrue(recovered.save_workspace())
            self.assertFalse(draft.exists())
            self.assertEqual(load_session(final)["name"], "Edited draft")
            self.assertEqual(w._recent_workspaces(), [str(final)])
        finally:
            recovered.dirty = False
            recovered.close()

    def test_recent_menu_recovers_when_legacy_entries_have_disappeared(self):
        w = self.window
        saved = self.root / "saved.json"
        save_session(w.session, saved)
        w._remember_workspace(saved)
        w._workspace_settings.setValue("workspace/recent", [str(self.root / f"missing{i}") for i in range(10)])
        w._show_recent_workspaces()
        action, = w.recent_workspace_menu.actions()
        self.assertIn(saved.name, action.text())
        w._remember_workspace(saved)
        self.assertEqual(w._recent_workspaces()[0], str(saved))
        self.assertLessEqual(len(w._recent_workspaces()), 10)

    def test_named_autosave_and_recents_preserve_an_externally_changed_workspace(self):
        w = self.window
        w.new_workspace()
        first = self.root / "first.nig.json"
        second = self.root / "second.nig.json"
        for path in (first, second):
            with mock.patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                self.assertTrue(w.save_workspace(save_as=True))
        w.name_edit.clear()
        QtTest.QTest.keyClicks(w.name_edit, "After autosave")
        w._autosave_workspace()
        self.assertFalse(w.dirty)
        self.assertEqual(load_session(second)["name"], "After autosave")
        self.assertEqual(w._recent_workspaces(), [str(second), str(first)])

        changed = load_session(second)
        changed["name"] = "Other session"
        save_session(changed, second)
        w.name_edit.clear()
        QtTest.QTest.keyClicks(w.name_edit, "Local changes")
        w._autosave_workspace()
        self.assertTrue(w.dirty)
        self.assertEqual(load_session(second)["name"], "Other session")
        self.assertEqual(load_session(w._recovery_path)["name"], "Local changes")
        w.dirty = False
        w._show_recent_workspaces()
        w.recent_workspace_menu.actions()[1].trigger()
        self.assertEqual(w.session_path, first)
        self.assertEqual(w._recent_workspaces(), [str(first), str(second)])

    def test_display_export_preserves_original_array_not_gamma(self):
        w = self.window
        w.set_stage("Review", "Radiography")
        original = w.image_b.image.copy()
        w.gamma_spin.setValue(2.5)
        w.low_spin.setValue(3)
        path = self.root / "demo.tif"
        with mock.patch.object(
            QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(path), "TIFF")
        ):
            w.export_image()
        np.testing.assert_array_equal(tifffile.imread(path), original)

    def test_manual_display_range_preserves_data_and_roundtrips(self):
        w = self.window
        w.set_stage("Review", "Radiography")
        original = w.image_b.image.copy()
        initial = tuple(w.image_b.image_item.getLevels())
        w.display_levels_mode.setCurrentIndex(1)
        np.testing.assert_allclose(w.image_b.image_item.getLevels(), initial, atol=1e-6)
        w.display_min_spin.setValue(-0.2)
        w.display_max_spin.setValue(1.5)
        self.assertFalse(w.low_spin.isEnabled())
        for canvas in (w.image_a, w.image_b):
            np.testing.assert_allclose(canvas.image_item.getLevels(), [-0.2, 1.5])
        np.testing.assert_array_equal(w.image_b.image, original)
        path = self.root / "manual-display.json"
        save_session(w.session, path)
        w.reset_display()
        self.assertIsNone(w.session["display"]["manual_levels"])
        w.dirty = False
        self.assertTrue(w.open_session_path(path))
        self.assertEqual(w.display_levels_mode.currentIndex(), 1)
        self.assertEqual(w.session["display"]["manual_levels"], [-0.2, 1.5])
        w.display_min_spin.setValue(2)
        self.assertGreater(w.display_max_spin.value(), w.display_min_spin.value())
        w.reset_display()
        self.assertTrue(w.low_spin.isEnabled())
        self.assertFalse(w.display_min_spin.isEnabled())
        w.compare_check.setChecked(False)
        self.app.processEvents()
        w.fit_images()
        view = w.image_b.view_box
        self.assertIsNone(view.linkedView(view.XAxis))
        self.assertIsNone(view.linkedView(view.YAxis))
        x_range, y_range = view.viewRange()
        self.assertAlmostEqual(sum(x_range) / 2, original.shape[1] / 2, places=3)
        self.assertAlmostEqual(sum(y_range) / 2, original.shape[0] / 2, places=3)

    def test_variant_persistence_and_difference_view_are_real_selections(self):
        w = self.window
        with mock.patch.object(
            QtWidgets.QInputDialog, "getText", return_value=("Gentle stripes", True)
        ):
            w.save_variant()
        self.assertEqual(w.variant_b.currentText(), "Gentle stripes")
        w.set_stage("Prepare", "Tomography")
        w.preprocess_view.setCurrentText("Difference")
        raw = w.demo.sinogram(w.row_slider.value(), corrected=False)
        clean = w.demo.sinogram(w.row_slider.value(), corrected=True)
        amount = w.session["pipeline"]["strength"] / 0.12
        np.testing.assert_allclose(
            w.preprocess_b.image, raw - (raw + amount * (clean - raw)), atol=1e-7
        )
        path = save_session(w.session, self.root / "variant.json")
        self.assertEqual(load_session(path)["variants"][0]["name"], "Gentle stripes")

    def test_resize_and_jobs_drawer_leave_image_space(self):
        w = self.window
        w.resize(1180, 760)
        self.app.processEvents()
        self.assertLessEqual(w.width(), 1180)
        self.assertLessEqual(w.height(), 760)
        w.jobs_toggle.setChecked(True)
        self.app.processEvents()
        self.assertTrue(w.job_body.isVisible())
        w.jobs_toggle.setChecked(False)
        self.app.processEvents()
        self.assertLessEqual(w.jobs_panel.height(), 40)
        self.assertGreater(w.main_splitter.height(), 500)


if __name__ == "__main__":
    unittest.main()
