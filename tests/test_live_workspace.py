"""Real workspace actions exercise workers and checkpoint data, with no job submission."""

import gc
from copy import deepcopy
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import tifffile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy import QtCore, QtWidgets

from neutron_imaging_gui.live_workspace import LiveWorkspaceWindow


class LiveWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        # Keep constructor-time session restores isolated under unittest too.
        profile = mock.patch.dict(os.environ, {"NEUTRON_IMAGING_GUI_PROFILE": str(self.root / "profile")})
        profile.start()
        self.addCleanup(profile.stop)
        limits = mock.patch(
            "neutron_imaging_tools.resources.detect_local_limits",
            return_value={"cpus": 4, "memory_gb": 8, "memory_bytes": 8 * 1024**3},
        )
        limits.start()
        self.addCleanup(limits.stop)
        self.window = LiveWorkspaceWindow(empty=True)
        self.window.output_edit.setText(str(self.root / "run"))
        self.window._poll_timer.stop()
        # Autosave tests invoke it explicitly. Keep its background timer from changing
        # checkpoint paths during unrelated worker and manual save tests.
        self.window._autosave_timer.setInterval(600_000)

    def tearDown(self):
        if self.window._live_task is not None:
            self.window.cancel_live_operation()
            self.wait_for_task()
        self.window.dirty = False
        self.window.close()
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        self.app.processEvents()
        gc.collect()
        self.temp.cleanup()

    def test_local_storage_defaults_apply_to_new_projects_and_volume_exports(self):
        from neutron_imaging_gui.workspace_model import load_session

        projects = self.root / "scratch" / "Reconstructions"
        exports = self.root / "pool" / "Reconstructions"
        projects.mkdir(parents=True)
        exports.mkdir(parents=True)
        self.window.close()
        with mock.patch.dict(os.environ, {
            "NIG_PROJECT_ROOT": str(projects),
            "NIG_VOLUME_EXPORT_ROOT": str(exports),
        }):
            self.window = LiveWorkspaceWindow(empty=True)
        w = self.window
        w._poll_timer.stop()
        first_run = Path(w.output_edit.text())
        self.assertEqual(first_run.parent, projects)
        w.new_workspace()
        run = Path(w.output_edit.text())
        self.assertEqual(run.parent, projects)
        self.assertNotEqual(run, first_run)

        def choose_workspace(_parent, _title, suggestion, _filters):
            self.assertEqual(Path(suggestion).parent, projects)
            return suggestion, ""

        with mock.patch.object(QtWidgets.QFileDialog, "getSaveFileName", side_effect=choose_workspace):
            self.assertTrue(w.save_workspace())
        self.assertEqual(load_session(w.session_path)["loading_options"]["output_dir"], str(run))

        legacy = self.root / "existing-run"
        w.output_edit.setText(str(legacy))
        self.assertTrue(w.save_workspace())
        self.assertTrue(w.open_session_path(w.session_path))
        self.assertEqual(w.output_edit.text(), str(legacy))

        handle = mock.Mock()
        with mock.patch.object(w, "_dataset", handle), mock.patch(
            "neutron_imaging_gui.volume_export_dialog.VolumeExportDialog"
        ) as dialog:
            dialog.return_value.exec_.return_value = QtWidgets.QDialog.Rejected
            w.export_volume_stack()
        self.assertEqual(dialog.call_args.kwargs["destination"], exports / "untitled-dataset-volume.ome.tif")

    def test_postprocessed_volume_opens_by_job_receipt_and_shows_its_history(self):
        from types import SimpleNamespace

        w = self.window
        run = str(self.root / "run")
        attempt = self.root / "attempt"
        attempt.mkdir()
        result_stage = "volume-postprocessed-working-example"
        (attempt / "result.json").write_text(json.dumps({"reconstruction_stage": result_stage}))
        result = SimpleNamespace(
            reconstruction_stage=result_stage, volume=np.ones((4, 10, 12), dtype=np.float32),
            pixel_size_mm=0.1, volume_spacing_mm=(0.1, 0.1, 0.1), volume_index_origin=(0, 2, 3),
            volume_world_origin_mm=None, volume_metadata={
                "volume_workflow": {"history": [{"steps": {
                    "crop": [[0, 4], [2, 12], [3, 15]],
                    "filter": {"method": "bm3d_cpu", "parameters": {"sigma": None, "strength": 1.0}},
                }}]},
                "volume_postprocessing": {"method": "bm3d_cpu"},
            },
        )
        original = SimpleNamespace(reconstruction_stage="reconstruction-original")
        w.session["mode"] = "Tomography"
        w._real_run_dir = run
        w.jobs = [{"name": "Postprocessing", "stage": "postprocess", "status": "COMPLETED",
                   "record": {"run_dir": run, "recipe_path": str(attempt / "plan.json")}}]
        w.job_table.setRowCount(1)
        backend = mock.Mock()
        backend.open_dataset.return_value = result

        def start(_label, operation, selected, **_kwargs):
            selected(operation(None, None))

        with mock.patch.object(w, "_backend", return_value=backend), \
                mock.patch.object(w, "_start_operation", side_effect=start), \
                mock.patch.object(w, "_dataset", original), \
                mock.patch.object(w, "_select_volume_checkpoint") as selected:
            w.job_table.setCurrentCell(0, 0)
            w._job_selected(0, 0)
            self.assertTrue(w.open_postprocessed_result_button.isEnabled())
            w.open_postprocessed_result_button.click()
            backend.open_dataset.assert_called_once_with(run, reconstruction_stage=result_stage)
            selected.assert_called_once_with(result)

            # The editable result may have been replaced under the same stage name.
            w._dataset = result
            item = QtWidgets.QTreeWidgetItem(["Postprocessed volume"])
            item.setData(0, QtCore.Qt.UserRole, ("reconstruction_stage", result_stage))
            with mock.patch.object(w, "_live_task", object()):
                w._project_selected(item, 0)
                self.assertEqual(backend.open_dataset.call_count, 1)
            w._open_pending_volume()
            self.assertEqual(backend.open_dataset.call_count, 2)

        w._update_volume_view(result)
        w.postprocessing.sync(result, active=False, busy=False)
        self.assertIn("Postprocessed volume", w.volume_panel.notice.text())
        self.assertIn("4 × 10 × 12", w.volume_panel.notice.text())
        history = w.postprocessing.history_text.toPlainText()
        self.assertIn("Crop (start:stop) · Z 0:4, Y 2:12, X 3:15", history)
        self.assertIn("BM3D", history)
        self.assertIn("strength = 1.0", history)

    def test_portable_trial_reopens_verified_data_as_ram(self):
        from neutron_imaging_gui.portable_trial import export_trial, import_trial
        self.dataset()
        w = self.window
        path = self.root/"transfer.json"
        with mock.patch.object(QtWidgets.QFileDialog,"getSaveFileName",return_value=(str(path),"")):
            export_trial(w)
            self.wait_for_task()
        self.assertTrue(path.is_file(), w.live_status.text())
        with mock.patch.object(QtWidgets.QFileDialog,"getOpenFileName",return_value=(str(path),"")), \
                mock.patch.object(QtWidgets.QFileDialog,"getExistingDirectory",return_value=str(self.root)), \
                mock.patch.object(QtWidgets.QMessageBox,"question",return_value=QtWidgets.QMessageBox.Yes), \
                mock.patch.object(w,"_confirm_discard",return_value=True):
            import_trial(w)
            self.wait_for_task()
        self.assertTrue(w.processing_resources.ram, w.live_status.text())
        self.assertEqual(len(w.session["sources"]["projections"]),12)
        self.assertEqual(w.prepare_target_combo.currentText(),"Local")

    def test_processing_settings_transfer(self):
        self.dataset()
        w = self.window
        w.set_stage("Prepare", "Tomography")
        path = self.root / "settings.json"
        w.crop_edit.setText("0:40,0:48")
        w.iteration_spin.setValue(37)
        w.ring_combo.setCurrentText("Sorting")
        w.method_parameters.setPlainText('{"ring":{"size":7}}')
        expected = w._recipe(snapshot_only=True)
        with mock.patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(path), "")):
            w.settings_actions[1].trigger()
        self.assertTrue(path.exists(), w.live_status.text())
        saved = json.loads(path.read_text())
        self.assertEqual(set(saved), {"schema","loading","preparation","geometry","reconstruction"})
        self.assertNotIn("projection_", path.read_text())
        self.assertNotIn("center", saved["geometry"])
        self.assertNotIn("rigid_alignment", saved["geometry"])
        w.binning_x.setValue(3)
        w.crop_edit.clear()
        w.ring_combo.setCurrentText("None")
        w.iteration_spin.setValue(9)
        w.output_edit.setText(str(self.root / "destination"))
        w.session["sources"]["projections"].reverse()
        before = list(w.session["sources"]["projections"])
        w.angle_offset_spin.setValue(12)
        w.python_edit.setText("/cluster/bin/python")
        with mock.patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            w.settings_actions[0].trigger()
        actual = w._recipe(snapshot_only=True)
        self.assertEqual(actual["loading"], expected["loading"], w.live_status.text())
        self.assertEqual(actual["preparation"], expected["preparation"])
        self.assertEqual(actual["reconstruction"]["num_iter"], 37)
        self.assertEqual(actual["input"]["projection_files"], before)
        self.assertEqual(w.angle_offset_spin.value(), 12)
        self.assertEqual(w.output_edit.text(), str(self.root / "destination"))
        self.assertEqual(w.python_edit.text(), "/cluster/bin/python")
        self.assertFalse(w._preparation_is_current())
        saved["loading"]["binning"] = [-1, 0]
        path.write_text(json.dumps(saved))
        with mock.patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            w.import_processing_settings()
        self.assertIn("Could not import", w.live_status.text())
        self.assertEqual(w._recipe(snapshot_only=True), actual)

    def test_import_processing_settings_prepares_another_scan(self):
        self.dataset()
        w = self.window
        w.set_stage("Prepare", "Tomography")
        w.crop_edit.setText("0:40,0:48")
        w.projection_stride.setValue(2)
        path = self.root / "transfer-settings.json"
        with mock.patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(path), "")):
            w.prepare_review.save_settings.click()
        w.dirty = False
        w.new_workspace()
        w.set_stage("Dataset", "Tomography")
        (self.root / "second").mkdir()
        self.write("second/WhiteField_0000.tif", 100)
        self.write("second/DarkField_0000.tif", 0)
        for index in range(8):
            self.write(f"second/projection_{index:04d}.tif", 75,
                       description=f"RotationAngle: {index * 45}; DetectorPixelSize: 50")
        w.import_dataset_folder(self.root / "second")
        self.wait_for_task()
        w.output_edit.setText(str(self.root / "new-output"))
        w.stage_docks.continue_buttons["Dataset"].click()
        self.assertEqual(w.stage, "Prepare")
        self.assertIs(w.prepare_review.stack.currentWidget(), w.prepare_review.overview_page)
        with mock.patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            w.prepare_review.load_settings.click()
        self.assertIsNone(w._dataset)
        self.assertEqual(len(w.session["sources"]["projections"]), 8)
        r = w.prepare_review
        self.assertIs(r.stack.currentWidget(), r.overview_page)
        self.assertIn("4 of 8 projections", r.scope.text())
        self.assertEqual(w.output_edit.text(), str(self.root / "new-output"))
        self.assertEqual(w.prepare_button.text(), "Process all steps")
        self.assertFalse(w.prepare_button.isHidden())
        w.prepare_button.click()
        self.wait_for_task()
        self.assertIsNotNone(w._dataset, w.live_status.text())
        self.assertEqual(w._dataset.shape, (4, 20, 24))
        np.testing.assert_allclose(w._dataset.projection(), .75)
        np.testing.assert_allclose(w._dataset.stage("attenuation")["projections"][0], -np.log(np.float32(.75)))

    def test_ram_trial_and_native_analysis(self):
        self.dataset()
        w = self.window
        w.set_stage("Prepare", "Tomography")
        r = w.prepare_review
        r.tabs.setCurrentIndex(r.tab_index["normalization"])
        w.processing_resources.storage.setCurrentText("RAM")
        w.processing_resources.scope.setCurrentText("Representative views")
        r.step_button.click()
        self.wait_for_task()
        self.assertIsNotNone(r.ram_result, w.live_status.text())
        self.assertEqual(r.browser.group["projections"].shape, (5,24,32))
        np.testing.assert_allclose(r.browser.group["projections"],.5)
        self.assertEqual(r.browser.group["indices"],[0,2,5,8,11])
        self.assertTrue(r.step_next.isEnabled())
        panel = r.browser.analysis
        panel.toggle.click()
        QtCore.QThreadPool.globalInstance().waitForDone(3000)
        self.app.processEvents()
        self.assertTrue(panel.rows, panel.note.text())
        self.assertEqual(panel.rows[0]["mean"],.5)
        self.assertIsNone(w._live_task)
        w.processing_resources.scope.setCurrentText("Detector rows")
        self.assertFalse(r.step_next.isEnabled())
        r.step_button.click()
        self.wait_for_task()
        self.assertEqual(r.browser.group["projections"].shape,(12,1,32))

    def test_tomography_grid_alignment_tab_and_normalization(self):
        import cv2
        from neutron_imaging_tools.workflow import StageStore

        w = self.window
        rng = np.random.default_rng(42)
        white = 100 + cv2.GaussianBlur(rng.normal(0, 12, (240, 256)).astype("f"), (0, 0), 1.5)
        sample = np.roll(white, (3, -2), axis=(0, 1))
        tifffile.imwrite(self.root / "white.tif", white)
        w.add_source_paths("white", [str(self.root / "white.tif")])
        paths = []
        for i in range(4):
            path = self.root / f"p{i}.tif"
            tifffile.imwrite(path, sample, description=f"RotationAngle:{i * 40}")
            paths.append(str(path))
        w.add_source_paths("projections", paths)
        w.binning_x.setValue(1)
        w.binning_y.setValue(1)
        w.raw_filter_check.setChecked(False)
        w.set_stage("Prepare", "Tomography")
        r = w.prepare_review
        r.tabs.setCurrentIndex(r.tab_index["alignment"])
        self.assertFalse(w.white_alignment_check.isChecked())
        w.white_alignment_check.click()
        controls = w.white_alignment_group
        controls.method.setCurrentIndex(controls.method.findData("grid"))
        controls.tilt.setChecked(True)
        w.alignment_projection.setValue(1)
        self.wait_for_widget(lambda: r.alignment.images[0].image is not None, w.live_status)
        r.check_button.click()
        self.wait_for_task()
        self.assertIn("accepted", r.alignment.note.text(), w.live_status.text())
        self.assertFalse(r.results_group.isHidden())
        self.assertIs(r.alignment.note.parentWidget(), r.results_group)
        self.assertIn("Tilt", r.alignment.note.text())
        self.assertIn("X shift", r.alignment.note.text())
        preview_text = r.alignment.note.text()
        before, after = [c.image for c in r.alignment.images[2:]]
        self.assertLess(after[10:-10,10:-10].std(), .15 * before[10:-10,10:-10].std())
        r.step_button.click()
        self.wait_for_task()
        self.assertTrue(r.step_next.isEnabled(), w.live_status.text())
        store = StageStore(Path(r.partial_path) / "checkpoints")
        aligned = store.open_stage("references_aligned")
        self.assertEqual(aligned.attrs["metadata"]["white_alignment_result"]["projection_index"], 1)
        self.assertFalse(r.saved_alignment.isHidden())
        self.assertEqual(r.saved_alignment.text(), preview_text)
        np.testing.assert_allclose(aligned["white"][:], sample / after, rtol=1e-5)
        self.assertFalse(store.stage_path("normalized").exists())
        r.step_next.click()
        self.assertEqual(r.tabs.currentIndex(), r.tab_index["normalization"])
        self.assertTrue(r.saved_alignment.isHidden())
        self.assertTrue(r.alignment.note.isHidden())
        r.step_button.click()
        self.wait_for_task()
        np.testing.assert_allclose(store.open_stage("normalized")["projections"][1], after)
        controls.enabled_check.setChecked(False)
        self.assertIsNone(w._recipe()["preparation"]["white_alignment"])

    def test_inline_roi_power_channels_and_stride(self):
        w = self.window
        w.add_source_paths("white", [self.write("white.tif", 100)])
        paths = []
        for i in range(6):
            path = self.root / f"p{i}.tif"
            tags = [(65035, "s", 0, f"ReactorPower:{i+1}", False)] if i != 2 else []
            tags.append((65036, "s", 0, f"ReactorPowerThm:{i+5}", False))
            tifffile.imwrite(path, np.full((48,64), 90, np.float32), extratags=tags)
            paths.append(str(path))
        w.add_source_paths("projections", paths)
        w.projection_stride.setValue(2)
        w.angle_source_combo.setCurrentText("Manual range")
        w.set_stage("Prepare", "Tomography")
        r = w.prepare_review
        r.tabs.setCurrentIndex(r.tab_index["dose"])
        w.tomography_dose_check.click()
        self.wait_for_widget(lambda: r.dose_editor is not None and r.dose_editor._power_task is None,
                             w.live_status)
        editor = r.dose_editor
        self.assertTrue(r.dock.isAncestorOf(editor.apply))
        np.testing.assert_allclose(editor.power["ReactorPower"], [1, np.nan, 5])
        np.testing.assert_allclose(editor.power["ReactorPowerThm"], [5,7,9])
        self.assertFalse(editor.apply.isEnabled())
        self.assertTrue(w.power_channel_button.isVisibleTo(w))
        with mock.patch("neutron_imaging_gui.tiff_dialog.TiffDialog") as picker:
            picker.return_value.exec.return_value = QtWidgets.QDialog.Accepted
            picker.return_value.target = "dose channel"
            picker.return_value.selection = "TIFF[65036] ReactorPowerThm"
            w.power_channel_button.click()
            self.assertEqual(list(picker.call_args.args[0]), paths[::2])
        self.wait_for_widget(lambda: editor._power_task is None, editor.status)
        self.assertEqual(list(editor.power), ["ReactorPowerThm"])
        self.assertIs(r.dose_editor, editor)
        editor._place(1, 2, 6, 5)
        editor.commit()
        self.assertEqual(editor.roi(), [1, 2, 5, 3])
        editor.frames.setValue(2)
        self.wait_for_widget(lambda: editor._current["index"] == 2, editor.status)
        self.assertEqual(editor.power_marker.value(), 3)
        editor.apply.click()
        self.assertIsNone(r.dose_editor)
        self.assertTrue(r.check_button.isEnabled())

    def test_white_alignment_recipe_and_controls_restore(self):
        config = {"method": "defect_minimum", "points_yx": [[12, 18]],
                  "projection_index": 0, "half": 8, "smooth_sigma": 2.,
                  "subpixel": True, "shift_mode": "fourier"}
        self.window.white_alignment_group.restore(config)
        self.window.white_alignment_check.setChecked(True)
        recipe = self.window._backend().make_recipe(self.window.session, self.window._loading_options())
        self.assertEqual(recipe["preparation"]["white_alignment"], config)
        self.window._real_run_dir = str(self.root / "run")
        self.window._restore_scientific_recipe(recipe)
        self.window._apply_session()
        self.assertTrue(self.window.white_alignment_check.isChecked())
        self.assertEqual(self.window.white_alignment_group.points, config["points_yx"])
        self.assertEqual(self.window.white_alignment_group.method.currentData(), config["method"])
        self.window.session["pipeline"]["white_alignment_text"] = "invalid JSON"
        with self.assertRaises(ValueError):
            self.window._backend().make_recipe(self.window.session, self.window._loading_options())

    def wait_for_task(self):
        deadline = time.monotonic() + 45
        while (
            self.window._live_task is not None
            or self.window._roi_task is not None
            or self.window._poll_task is not None
        ) and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.005)
        self.app.processEvents()
        self.assertIsNone(self.window._live_task, "Scientific worker timed out")
        self.assertIsNone(self.window._roi_task, "ROI browsing worker timed out")
        self.assertNotIn("Could not display result", self.window.live_status.text())

    def wait_for_volume_slices(self, viewer=None):
        viewer = self.window.volume_panel if viewer is None else viewer
        deadline = time.monotonic() + 10
        while (
            viewer._slice_tasks or viewer._slice_timer.isActive()
        ) and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.005)
        self.assertFalse(viewer._slice_tasks, "Volume slice worker timed out")
        self.assertFalse(viewer._slice_timer.isActive(), "Volume slice request timed out")

    def wait_for_widget(self, ready, status):
        deadline = time.monotonic() + 10
        while not ready() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.005)
        self.assertTrue(ready(), status.text())

    def enable_reduction_save(self):
        self.window.radio_save_checkpoint.setChecked(True)
        folder = mock.patch.object(QtWidgets.QFileDialog, "getExistingDirectory",
                                   return_value=str(self.root / "run"))
        self.addCleanup(folder.stop)
        return folder.start()

    def select_radiography_step(self, step):
        panel = self.window.radiography_process
        index = next(i for i in range(panel.tabs.count()) if panel.tabs.tabData(i) == step)
        panel.tabs.setCurrentIndex(index)
        self.assertEqual(panel.selected_stage(), step)
        return panel

    def export_to(self, path, format_name=None, compression=None):
        def configure(dialog):
            if format_name is not None:
                dialog.format_combo.setCurrentIndex(dialog.format_combo.findData(format_name))
            if compression is not None:
                dialog.compression_combo.setCurrentIndex(dialog.compression_combo.findData(compression))
            dialog.path_edit.setText(str(path))
            return QtWidgets.QDialog.Accepted

        return configure

    def write(self, name, value, shape=(48, 64), description=None):
        path = self.root / name
        tifffile.imwrite(path, np.full(shape, value, dtype=np.float32), description=description)
        return str(path)

    def dataset(self):
        self.write("WhiteField_0000.tif", 110)
        self.write("DarkField_0000.tif", 10)
        for index in range(12):
            self.write(
                f"projection_{index:04d}.tif",
                60,
                description=f"RotationAngle: {index * 30}; DetectorPixelSize: 50",
            )
        self.window.import_dataset_folder(self.root)
        self.wait_for_task()
        self.assertEqual(len(self.window.session["sources"]["projections"]), 12)
        self.window.binning_x.setValue(2)
        self.window.binning_y.setValue(2)
        self.window.ring_combo.setCurrentText("None")
        self.window.outlier_check.setChecked(False)
        self.window.prepare_real_dataset()
        self.wait_for_task()
        self.assertIsNotNone(self.window._dataset, self.window.live_status.text())
        self.assertEqual(self.window._dataset.shape, (12, 24, 32))
        np.testing.assert_allclose(self.window._dataset.projection(), 0.5)
        np.testing.assert_allclose(
            self.window._dataset.stage("attenuation")["projections"][0], -np.log(np.float32(0.5))
        )

    def test_completed_job_displays_volume_after_busy_operation(self):
        self.dataset()
        w = self.window
        w.set_stage("Run", "Tomography")
        stage = "reconstruction-fbp"
        volume = np.ones((3, 6, 6), np.float32)
        w._dataset.store.write_stage(stage, {"volume": volume}, {"units": "inverse_mm"},
                                     parent="attenuation-prepared")
        w._pending_volume = w._real_run_dir, stage, False
        w._start_operation("Busy", lambda p, c: None, lambda value: None)
        w._open_pending_volume()
        self.assertIsNotNone(w._pending_volume)
        self.wait_for_task()
        self.assertEqual(w.stage, "Results", w.live_status.text())
        self.assertEqual(w._dataset.reconstruction_stage, stage)
        self.wait_for_volume_slices()
        np.testing.assert_array_equal(w.volume_panel.canvases[0].image, volume[1])

    def test_motion_actions_pinned_and_cylinder_guides(self):
        from neutron_imaging_gui.cylinder_motion_dialog import CylinderMotionDialog

        self.dataset()
        w = self.window
        w.resize(1080, 680)
        w.set_stage("Geometry", "Tomography")
        w.show()
        self.app.processEvents()
        for control in (w.motion_button, w.rigid_button, w.reconstruct_rows_button):
            self.assertTrue(w.inspector_dock.isAncestorOf(control))
            self.assertTrue(control.isVisible())
            self.assertTrue(w.rect().contains(control.mapTo(w, control.rect().center())))
        dialog = CylinderMotionDialog(w, np.ones((24, 32), dtype="f"))
        dialog.lines[0].setValue(5)
        self.assertEqual(dialog.fields[0].value(), 5)
        dialog.fields[1].setValue(10)
        self.assertFalse(dialog.run.isEnabled())
        dialog.fields[1].setValue(25)
        self.assertTrue(dialog.run.isEnabled())
        self.assertEqual(dialog.lines[1].value(), 25)
        dialog.close()
        with mock.patch.object(CylinderMotionDialog, "exec",return_value=QtWidgets.QDialog.Accepted), \
             mock.patch("neutron_imaging_gui.cylinder_motion.cylinder_shifts",
                        return_value=(np.ones(12),.95)):
            w.motion_button.click()
            self.wait_for_task()
        self.assertEqual(w._recipe()["geometry"]["motion_shift_px"], [1.] * 12)
        self.assertTrue(w.rigid_clear.isVisible())
        w.rigid_clear.click()
        self.assertNotIn("motion_shift_px", w._recipe()["geometry"])

    def test_rigid_geometry_fit_review_and_disable(self):
        from neutron_imaging_gui.rigid_alignment_dialog import RigidAlignmentDialog

        self.dataset()
        w = self.window

        def fit(data, angles, center, **options):
            return dict(version=1, shape=list(data.shape), angles_deg=np.asarray(angles).tolist(),
                        poses=[[0., 0., 0., .1, 0.]] * len(angles), center=float(center),
                        roll_deg=float(options["roll_deg"]), aspect=float(options["aspect"]))

        with mock.patch.object(RigidAlignmentDialog, "exec", return_value=QtWidgets.QDialog.Accepted), \
                mock.patch("neutron_imaging_tools.rigid_alignment.fit_rigid_alignment", side_effect=fit):
            w.rigid_button.click()
            self.wait_for_task()
        geometry = w._recipe()["geometry"]
        self.assertEqual(len(geometry["rigid_alignment"]["poses"]), 12)
        dialog = RigidAlignmentDialog(w, w._dataset.shape, geometry)
        self.assertTrue(dialog.seed.isChecked())
        dialog.close()
        w.rigid_clear.click()
        self.assertNotIn("rigid_alignment", w._recipe()["geometry"])

    def test_automatic_preview_and_acceptance_handoff(self):
        from neutron_imaging_gui.rigid_alignment_dialog import RigidAlignmentDialog

        self.dataset()
        w = self.window
        w.set_stage("Geometry", "Tomography")
        w._comparison_backend_item("LEAP").setEnabled(True)
        def accept(dialog):
            dialog.preview_after_fit.setChecked(True)
            return QtWidgets.QDialog.Accepted
        def fit(data, angles, center, **options):
            return dict(version=1, shape=list(data.shape), angles_deg=np.asarray(angles).tolist(),
                        poses=[[0., 0., 0., 0., 0.]] * len(angles), center=float(center),
                        roll_deg=float(options["roll_deg"]), aspect=float(options["aspect"]))
        def preview(folder, recipe, rows, **kwargs):
            return dict(images=[np.zeros((32, 32)) for row in rows], rows=rows, backend="leap", method="FBP")
        with mock.patch.object(RigidAlignmentDialog, "exec", accept), \
                mock.patch("neutron_imaging_tools.rigid_alignment.fit_rigid_alignment", side_effect=fit), \
                mock.patch.object(w._backend(), "reconstruct_preview", side_effect=preview) as run:
            w.rigid_button.click()
            self.wait_for_task()
        self.assertEqual(run.call_count, 1, w.live_status.text())
        recipe, rows = run.call_args.args[1:3]
        self.assertEqual(rows, w.session["geometry"]["rows"])
        self.assertEqual(recipe["reconstruction"]["method"], "FBP")
        self.assertEqual(recipe["reconstruction"]["backend"], "leap")
        self.assertIn("rigid_alignment", recipe["geometry"])
        self.assertIsNotNone(w._geometry_payload)
        w.adopt_button.click()
        self.assertIn("Accepted", w.stage_docks.status["Geometry"].text())
        self.assertIn("3D rigid fit", w.run_geometry_label.text())
        w.correction_combo.setCurrentText("Resample projections")
        self.assertFalse(w.session["geometry"]["adopted"])
        self.assertIn("Previously accepted", w.geometry_state.text())
        w.adopt_button.click()
        panel = w.reconstruction_comparison
        panel.tabs.setCurrentWidget(panel.gallery)
        w.stage_docks.continue_buttons["Geometry"].click()
        self.assertIs(panel.tabs.currentWidget(), panel.setup)
        w.stage_docks.continue_buttons["Trials"].click()
        self.assertIs(w.views.currentWidget(), w.run_plan)
        self.assertIn("Accepted geometry", w.run_geometry_label.text())
        self.assertIn("Resample projections", w.run_geometry_label.text())
        w.method_combo.setCurrentText("FBP")
        self.assertTrue(w.iteration_spin.isHidden())
        w.method_combo.setCurrentText("RWLS")
        w.tv_enabled.setChecked(True)
        self.assertFalse(w.tv_delta_spin.isHidden())
        self.assertIn("RAM", w.chunk_summary.text())
        self.assertIn("Suggested chunk", w.chunk_summary.text())

    def test_rigid_cylinder_constraint_is_optional(self):
        from neutron_imaging_gui.rigid_alignment_dialog import RigidAlignmentDialog

        track = [0.1] * 12
        dialog = RigidAlignmentDialog(self.window, (12, 24, 32), {"motion_shift_px": track})
        self.assertIsNone(dialog.options()["cylinder_shift_px"])
        dialog.constrain.setChecked(True)
        dialog.tolerance.setValue(0)
        self.assertEqual(dialog.options()["cylinder_shift_px"], track)
        self.assertEqual(dialog.options()["cylinder_tolerance_px"], 0)
        self.assertFalse(dialog.options()["centroid"])
        dialog.close()

    def test_rigid_refinement_settings_and_history(self):
        from neutron_imaging_gui.rigid_alignment_dialog import RigidAlignmentDialog

        fit = {"poses": [[0.] * 5] * 12, "levels": [
            {"grid": [64, 64], "history": [[4., 3.], [2., 1.]], "selected": 2}
        ]}
        dialog = RigidAlignmentDialog(self.window, (12, 128, 128), {"rigid_alignment": fit})
        self.assertTrue(dialog.options()["adaptive"])
        self.assertTrue(dialog.options()["multiscale"])
        self.assertTrue(all(widget.toolTip() for widget in dialog.fields.values()))
        dialog.fields["shell_strength"].setValue(.1)
        with self.assertRaises(ValueError):
            dialog.options()
        dialog.wall_fields[2].setValue(5)
        dialog.wall.setText("20, 40")
        self.assertEqual(dialog.options()["cylinder_shell"], [0, 0, 5, 20, 40])
        dialog.close()

    def test_motion_recipe_separates_attenuation_and_preserves_open_beam(self):
        from neutron_imaging_tools.workflow_runner import attenuation_stage

        self.dataset()
        w = self.window
        w.session["geometry"]["motion_shift_px"] = [2.0] * 12
        corrected = attenuation_stage(w._recipe(), w._real_run_dir)
        image = corrected["projections"][0]
        np.testing.assert_allclose(image[:, :2], 0)
        np.testing.assert_allclose(image[:, 2:], -np.log(np.float32(.5)))
        w._apply_live_state()
        w.rigid_clear.click()
        self.assertNotIn("motion_shift_px", w._recipe()["geometry"])
        native = attenuation_stage(w._recipe(), w._real_run_dir)
        np.testing.assert_allclose(native["projections"][0], -np.log(np.float32(.5)))

    def test_native_crop_and_attenuation_preview(self):
        self.dataset()
        w = self.window
        w.set_stage("Prepare", "Tomography")
        r = w.prepare_review
        r.tabs.setCurrentIndex(r.tab_index["crop"])
        self.assertEqual([r.tabs.tabData(i) for i in range(4)], ["overview", "crop", "merge", "raw"])
        self.assertFalse(w.tomography_crop_group.isHidden())
        self.assertTrue(w.reference_merge_group.isHidden())
        self.assertTrue(w.raw_filter_group.isHidden())
        self.wait_for_widget(lambda: r.crop_view.image is not None and w._live_task is None, w.live_status)
        self.assertEqual(r.crop_view.image.shape, (48, 64))
        r.crop_view.roi.setSize((40, 32))
        r.crop_view.roi.setPos((6, 4))
        self.assertIn("20 × 16", w.crop_bounds.size_note.text())
        w.apply_tomo_crop.click()
        self.assertEqual(w._loading_options()["crop"], [4, 36, 6, 46])
        self.assertEqual(w.processing_resources._shape, (12, 16, 20))
        r.step_next.click()
        self.assertEqual(r.tabs.currentIndex(), r.tab_index["merge"])
        self.assertTrue(w.tomography_crop_group.isHidden())
        self.assertIsNone(r.crop_view.image)
        self.assertFalse(w.reference_merge_group.isHidden())
        r.tabs.setCurrentIndex(r.tab_index["raw"])
        self.assertTrue(w.tomography_crop_group.isHidden())
        self.assertTrue(w.reference_merge_group.isHidden())
        r.tabs.setCurrentIndex(r.tab_index["attenuation"])
        r.check_button.click()
        self.wait_for_task()
        self.assertIsNotNone(r.frames.images[1].image, w.live_status.text())
        self.assertEqual(r.frames.images[1].image.shape, (16, 20))
        np.testing.assert_allclose(r.frames.images[1].image, -np.log(np.float32(.5)))
        self.assertTrue(r.frames.images[2].isHidden())

    def test_prepare_tabs_and_optional_steps_follow_the_recipe(self):
        w = self.window
        w.set_stage("Prepare", "Tomography")
        review = w.prepare_review
        self.assertIsInstance(review.tabs, QtWidgets.QTabBar)
        self.assertEqual(review.tabs.tabText(0), "Overview")
        self.assertEqual(review.tabs.currentIndex(), 0)
        self.assertEqual(review.overview.topLevelItemCount(), review.tabs.count() - 2)
        self.assertFalse(w.prepare_button.isEnabled())
        review.overview_controls["raw"][0].click()
        self.assertEqual(w.raw_filter_check.isChecked(), review.overview_controls["raw"][0].isChecked())
        review.overview_controls["stripe"][0].setCurrentText("Sorting")
        self.assertEqual(w.ring_combo.currentText(), "Sorting")
        review.overview_controls["stripe"][0].setCurrentText("None")
        review.step_next.click()
        self.assertEqual(review.tabs.currentIndex(), review.tab_index["crop"])
        review.tabs.setCurrentIndex(0)
        review.overview.itemWidget(review.overview.topLevelItem(1), 3).click()
        self.assertEqual(review.tabs.currentIndex(), review.tab_index["merge"])
        self.assertEqual(review.tabs.tabText(review.tabs.count() - 1), "Review")
        self.assertTrue(w.preprocess_inspector.isAncestorOf(review.frames.run))
        self.assertTrue(w.preprocess_inspector.isAncestorOf(review.stripes.run_button))
        w.session["display"]["hide_skipped_prepare_tabs"] = True
        w.normalized_filter_check.click()
        self.assertTrue(w._recipe()["preparation"]["normalized_outliers"]["enabled"])
        for section, key, box, method in (("stripe", "ring", w.ring_combo, "Sorting"),
                                           ("denoise", "denoise_params", w.denoise_combo, "Median")):
            review.tabs.setCurrentIndex(review.tab_index[section])
            check = review.method_checks[key]
            self.assertTrue(w.inspector_column.isAncestorOf(check))
            box.setCurrentText(method)
            w.method_parameters.setPlainText(json.dumps({key: {"size": 7}}))
            self.assertTrue(check.isChecked())
            check.click()
            self.assertEqual(box.currentText(), "None")
            self.assertTrue(all(review.tabs.isTabVisible(i) for i in range(review.tabs.count())))
            self.assertEqual(review.step_next.text(), "Skip")
            check.click()
            self.assertEqual(box.currentText(), method)
            self.assertEqual(w._method_settings()[key]["size"], 7)
            self.assertEqual(review.step_next.text(), "Continue")

    def test_reopen_ram_then_reprocess_from_later_tab(self):
        self._reopen_preparation("RAM")

    def test_reopen_disk_then_resume_from_later_tab(self):
        self._reopen_preparation("Disk cache")

    def _reopen_preparation(self, storage):
        w = self.window
        w.add_source_paths("white", [self.write("white.tif", 100)])
        w.add_source_paths("projections", [
            self.write(f"p{i}.tif", 45+i, description=f"RotationAngle:{i * 30}") for i in range(6)
        ])
        w.binning_x.setValue(2)
        w.binning_y.setValue(2)
        w.processing_resources.storage.setCurrentText(storage)
        w.set_stage("Prepare", "Tomography")
        w.ring_combo.setCurrentText("Sorting")
        w.method_parameters.setPlainText('{"ring":{"size":3}}')
        r = w.prepare_review
        r.tabs.setCurrentIndex(r.tab_index["normalization"])
        r.step_button.click()
        self.wait_for_task()
        self.assertTrue(r.step_next.isEnabled(), w.live_status.text())
        project = self.root / "partial.json"
        w.session_path = project
        self.assertTrue(w.save_workspace())
        w.close()
        self.window = w = LiveWorkspaceWindow(empty=True)
        w._poll_timer.stop()
        w._autosave_timer.setInterval(600_000)
        self.assertTrue(w.open_session_path(project))
        r = w.prepare_review
        # Restoring the tab can start a delayed Before read on the next event loop.
        self.app.processEvents()
        self.wait_for_widget(lambda: not r.input_timer.isActive() and w._live_task is None, w.live_status)
        self.assertEqual(w.processing_resources.storage.currentText(), storage)
        self.assertIsNone(r.ram_store)
        self.assertEqual(r.step_next.isEnabled(), storage == "Disk cache")
        r.tabs.setCurrentIndex(r.tab_index["stripe"])
        self.assertTrue(r.method_checks["ring"].isChecked())
        self.assertEqual(w._method_settings()["ring"]["size"], 3)
        from neutron_imaging_tools import workflow_runner
        with mock.patch.object(workflow_runner, "_reference_normalized_frame",
                               wraps=workflow_runner._reference_normalized_frame) as normalize:
            r.step_button.click()
            self.wait_for_task()
            self.assertTrue(r.step_next.isEnabled(), w.live_status.text())
            self.assertEqual(normalize.call_count, 6 if storage == "RAM" else 0)
        r.step_next.click()
        self.assertEqual(r.step_next.text(), "Skip")
        with mock.patch.object(workflow_runner, "_write_striped_rows",
                               side_effect=AssertionError("Repeated stripe correction")):
            r.step_next.click()
            self.assertEqual(r.tabs.currentIndex(), r.tab_index["attenuation"])
            w.prepare_button.click()
            self.wait_for_task()
            self.assertEqual(r.tabs.currentIndex(), r.tab_index["result"])
            self.assertTrue(r.next.isEnabled(), r.submission_note.text())
            r.next.click()
        self.assertEqual(w.stage, "Geometry", w.live_status.text())

    def test_tomography_refresh_and_cache_controls(self):
        w = self.window
        self.dataset()
        w.set_stage("Dataset", "Tomography")
        self.assertFalse(w.refresh_directory.isHidden())
        self.assertFalse(w.include_subfolders.isHidden())
        self.assertTrue(w.tomography_storage.isAncestorOf(w.prepare_review.cache_raw))
        self.assertFalse(w.tomography_storage.isHidden())
        w.processing_resources.storage.setCurrentText("RAM")
        self.assertTrue(w.tomography_storage.isHidden())
        self.assertFalse(w.processing_resources.isHidden())
        w.processing_resources.storage.setCurrentText("Disk cache")
        self.assertFalse(w.tomography_storage.isHidden())
        handle = w._dataset
        (self.root / "nested").mkdir()
        extra = self.write("nested/extra.tif", 60, description="RotationAngle:365")
        w.refresh_directory.click()
        self.wait_for_task()
        self.assertIs(w._dataset, handle)
        self.place_roi((2, 3, 4, 5))
        w.tomography_dose_check.setChecked(True)
        angle = w.angle_field_combo.currentText()
        w.include_subfolders.setChecked(True)
        w.refresh_directory.click()
        self.wait_for_task()
        self.assertIsNone(w._dataset)
        self.assertEqual(w.session["sources"]["projections"][-1], extra)
        self.assertEqual(w.source_slider.maximum(), 12)
        self.assertEqual(w.angle_field_combo.currentText(), angle)
        self.assertTrue(w.tomography_dose_check.isChecked())
        self.assertEqual(w.session["display"]["roi"], [2, 3, 4, 5])
        self.assertIsNotNone(w._recipe()["preparation"]["dose_roi"])
        w.refresh_directory.click()
        self.wait_for_task()
        self.assertEqual(len(w.session["sources"]["projections"]), 13)

    def test_merge_then_raw_outliers_in_ram(self):
        w = self.window
        w.add_source_paths("white", [self.write("w1.tif", 100), self.write("w2.tif", 110)])
        w.add_source_paths("projections", [self.write("p.tif", 50, description="RotationAngle:0")])
        w.binning_x.setValue(1)
        w.binning_y.setValue(1)
        w.processing_resources.storage.setCurrentText("RAM")
        w.set_stage("Prepare", "Tomography")
        w.prepare_reference_combo.setCurrentText("Mean")
        w.raw_filter_check.setChecked(True)
        r = w.prepare_review
        r.tabs.setCurrentIndex(r.tab_index["merge"])
        self.assertEqual(r.frames.role.currentData(), "white")
        self.assertEqual(r.frames.role.findData("dark"), -1)
        r.check_button.click()
        self.wait_for_task()
        np.testing.assert_allclose(r.frames.images[0].image, 100)
        np.testing.assert_allclose(r.frames.images[1].image, 105)
        r.step_button.click()
        self.wait_for_task()
        self.assertTrue(r.step_next.isEnabled(), w.live_status.text())
        self.assertEqual(set(r.ram_store.stages), {"references"})
        r.step_next.click()
        self.assertEqual(r.tabs.currentIndex(), r.tab_index["raw"])
        r.frames.role.setCurrentIndex(r.frames.role.findData("white"))
        r.check_button.click()
        self.wait_for_task()
        np.testing.assert_allclose(r.frames.images[0].image, 105)
        self.assertTrue(r.frames.display_controls.outlier_view)
        self.assertIsNotNone(r.frames.display_controls.editors)
        self.assertFalse(r.frames.images[1].isHidden())
        previous_size = w.raw_filter_controls["size"].value()
        w.raw_filter_controls["size"].setValue(3 if previous_size != 3 else 5)
        r.check_button.click()
        self.wait_for_task()
        self.assertFalse(r.frames.history_bar.isHidden())
        r.frames.comparison_mode.setCurrentIndex(1)
        self.assertEqual(r.frames.images[0].title_label.text(), "Previous output")
        r.frames.use_previous.click()
        self.assertEqual(w.raw_filter_controls["size"].value(), previous_size)
        r.step_button.click()
        self.wait_for_task()
        self.assertIn("references_filtered", r.ram_store.stages, w.live_status.text())
        self.assertIn("raw_filtered", r.ram_store.stages)

    def test_ram_summary_can_prepare_everything_without_tab_runs(self):
        w = self.window
        w.add_source_paths("white", [self.write("white.tif", 100)])
        w.add_source_paths("projections", [
            self.write(f"p{i}.tif", 50, description=f"RotationAngle:{i * 30}") for i in range(6)
        ])
        w.processing_resources.storage.setCurrentText("RAM")
        w.set_stage("Prepare", "Tomography")
        w.ring_combo.setCurrentText("Sorting")
        r = w.prepare_review
        r.select_result()
        self.assertTrue(w.prepare_button.isHidden())
        self.assertTrue(w.final_folder_button.isHidden())
        self.assertEqual(r.step_next.text(), "Go to Attenuation")
        r.step_next.click()
        self.assertEqual(r.tabs.currentIndex(), r.tab_index["attenuation"])
        self.assertEqual(w.prepare_button.text(), "Calculate attenuation and save")
        self.assertFalse(w.prepare_button.isHidden())
        self.assertTrue(r.next.isHidden())
        self.assertFalse(w.final_folder_button.isHidden())
        self.assertEqual(r.output_path.text(), w.output_edit.text())
        destination = str(self.root / "chosen-cache")
        with mock.patch.object(QtWidgets.QFileDialog, "getExistingDirectory", return_value=destination):
            w.final_folder_button.click()
        self.assertEqual(r.output_path.text(), destination)
        w.prepare_button.click()
        self.wait_for_task()
        self.assertTrue(r.next.isEnabled(), w.live_status.text())
        self.assertFalse(r.checkpoint_view.isHidden())
        self.assertTrue(r.summary.isHidden())
        self.assertTrue(w.preparation_action_group.isHidden())
        w.preprocess_view.setCurrentText("Attenuation sinogram")
        np.testing.assert_allclose(w.preprocess_b.image, -np.log(np.float32(.5)))
        np.testing.assert_allclose(w._dataset.projection(), .5)
        w.preprocess_view.setCurrentText("Attenuation")
        np.testing.assert_allclose(w.preprocess_b.image, -np.log(np.float32(.5)))
        r.next.click()
        self.assertEqual(w.stage, "Geometry")

    def test_stripe_drag_does_not_load_input_until_preview(self):
        w = self.window
        w.add_source_paths("white", [self.write("white.tif", 100)])
        w.add_source_paths("projections", [
            self.write(f"p{i}.tif", 40+i, description=f"RotationAngle:{i * 25}") for i in range(6)
        ])
        w.binning_x.setValue(1)
        w.binning_y.setValue(1)
        w.set_stage("Prepare", "Tomography")
        w.ring_combo.setCurrentText("Sorting")
        review = w.prepare_review
        review.tabs.setCurrentIndex(review.tab_index["stripe"])
        panel = review.stripes
        with mock.patch.object(review, "_preview") as preview:
            # Even the initial timer may expire while the user holds the slider.
            self.assertTrue(review.input_timer.isActive())
            panel.row_slider.setSliderDown(True)
            review.input_timer.stop()
            review._load_input()
            for row in (3, 7, 11):
                panel.row_slider.setValue(row)
                self.assertFalse(review.input_timer.isActive())
            panel.row_slider.setSliderDown(False)
            review._schedule_input()
            self.assertFalse(review.input_timer.isActive())
            review._load_input()
            preview.assert_not_called()
            self.assertTrue(panel.run_button.isEnabled(), (panel._shape, w.live_status.text()))
            review.check_button.click()
            preview.assert_called_once()
            self.assertEqual(panel.row.value(), 11)

    def test_ram_summary_reuses_dose_after_skipping_stripes(self):
        w = self.window
        w.add_source_paths("white", [self.write("white.tif", 100)])
        w.add_source_paths("projections", [
            self.write(f"p{i}.tif", 40+i, description=f"RotationAngle:{i * 25}") for i in range(6)
        ])
        w.binning_x.setValue(1)
        w.binning_y.setValue(1)
        w.processing_resources.storage.setCurrentText("RAM")
        w.set_stage("Prepare", "Tomography")
        w.ring_combo.setCurrentText("Sorting")
        self.place_roi((2, 3, 4, 5))
        w.tomography_dose_check.setChecked(True)
        r = w.prepare_review
        r.tabs.setCurrentIndex(r.tab_index["dose"])
        r.step_button.click()
        self.wait_for_task()
        self.assertIsNotNone(r.ram_store, w.live_status.text())
        self.assertIsNone(w._dataset)
        r.tabs.setCurrentIndex(r.tab_index["stripe"])
        with mock.patch("neutron_imaging_gui.prepare_preview_inputs.PreparePreviewInputs._transmission_views",
                        side_effect=AssertionError("Preview repeated normalization")):
            self.wait_for_widget(lambda: not r.input_timer.isActive() and w._live_task is None
                                 and r.stripes.images[0].image is not None, w.live_status)
            self.assertIs(r.source._store, r.ram_store)
            np.testing.assert_allclose(r.source.sinogram_rows(0, 1), 1)
        r.method_checks["ring"].click()
        r.step_next.click()
        r.step_next.click()
        with mock.patch("neutron_imaging_tools.workflow_runner._reference_normalized_frame",
                        side_effect=AssertionError("Repeated normalization")):
            self.assertEqual(r.tabs.currentIndex(), r.tab_index["attenuation"])
            w.prepare_button.click()
            self.wait_for_task()
        self.assertEqual(r.tabs.currentIndex(), r.tab_index["result"])
        self.assertTrue(r.next.isEnabled(), r.submission_note.text())
        w.normalized_filter_check.setChecked(True)
        self.assertFalse(r.next.isEnabled())
        w.normalized_filter_check.setChecked(False)
        self.assertTrue(r.next.isEnabled())
        with mock.patch("neutron_imaging_tools.workflow_runner._reference_normalized_frame",
                        side_effect=AssertionError("Repeated normalization")):
            r.next.click()
            self.wait_for_task()
        self.assertEqual(w.stage, "Geometry", w.live_status.text())
        np.testing.assert_allclose(w._dataset.stage("attenuation")["projections"][0], 0, atol=1e-6)

    def test_prepare_before_follows_saved_projection_and_preview_is_explicit(self):
        w = self.window
        w.add_source_paths("white", [self.write("white.tif", 100)])
        w.add_source_paths("projections", [
            self.write(f"p{i}.tif", 40 + i, description=f"RotationAngle:{i * 25}") for i in range(6)
        ])
        w.set_stage("Prepare", "Tomography")
        r = w.prepare_review
        w.raw_filter_check.setChecked(True)
        r.cache_raw.setChecked(True)
        r.tabs.setCurrentIndex(r.tab_index["raw"])

        def before(expected):
            self.wait_for_widget(lambda: not r.input_timer.isActive() and w._live_task is None
                                 and r.frames.images[0].image is not None, w.live_status)
            self.assertIs(r.stack.currentWidget(), r.frames)
            self.assertIn("Before", r.frames.images[0].title_label.text())
            np.testing.assert_allclose(r.frames.images[0].image, expected)
            self.assertIsNone(r.frames.images[1].image)
            self.assertIsNone(r.frames.images[2].image)
            self.assertTrue(r.frames.images[1].isHidden())

        before(40)
        self.assertEqual(r.check_button.text(), "Preview")
        self.assertEqual(r.step_button.text(), "Process step")
        self.assertEqual(r.step_next.text(), "Continue")
        r.step_button.click()
        self.wait_for_task()
        self.assertEqual(r.step_button.text(), "Reprocess")
        r.browser.slider.setValue(4)
        r.step_next.click()
        self.assertEqual(r.tabs.currentIndex(), r.tab_index["alignment"])
        self.assertEqual(r.step_next.text(), "Skip")
        r.step_next.click()
        before(44)
        self.assertFalse(r.step_next.isEnabled())
        r.check_button.click()
        self.wait_for_task()
        np.testing.assert_allclose(r.frames.images[1].image, .44)
        self.assertFalse(r.frames.images[1].isHidden())
        self.assertFalse(r.step_next.isEnabled())
        r.step_button.click()
        self.wait_for_task()
        self.assertTrue(r.step_next.isEnabled())
        w.normalized_filter_check.setChecked(True)
        r.tabs.setCurrentIndex(r.tab_index["normalized_outliers"])
        before(.44)
        r.frames.slider.setValue(2)
        self.assertEqual(r.frames.index.value(), 2)
        before(.42)
        r.tabs.setCurrentIndex(r.tab_index["normalization"])
        before(42)
        self.assertEqual(r.step_button.text(), "Reprocess")

    def test_continue_visits_off_steps_and_shows_their_input(self):
        self.dataset()
        w = self.window
        w.set_stage("Prepare", "Tomography")
        r = w.prepare_review
        r.tabs.setCurrentIndex(r.tab_index["normalization"])
        r.step_button.click()
        self.wait_for_task()
        r.step_next.click()
        # Dose is off but still visited, rather than jumping straight to Summary.
        self.assertEqual(r.tabs.currentIndex(), r.tab_index["dose"])
        for section, following in (("dose", "normalized_outliers"),
                                   ("normalized_outliers", "stripe"), ("stripe", "denoise")):
            self.assertEqual(r.tabs.currentIndex(), r.tab_index[section])
            self.assertEqual(r.step_next.text(), "Skip")
            self.assertIs(r.stack.currentWidget(), r.browser, section)
            self.assertIn("passes through", r.browser.title.text())
            r.step_next.click()
            self.assertEqual(r.tabs.currentIndex(), r.tab_index[following])
        # Disabling a step after previewing it falls back to the pass-through input.
        r.tabs.setCurrentIndex(r.tab_index["normalized_outliers"])
        w.normalized_filter_check.click()
        r.check_button.click()
        self.wait_for_task()
        self.assertIs(r.stack.currentWidget(), r.frames)
        w.normalized_filter_check.setChecked(False)
        self.assertIs(r.stack.currentWidget(), r.browser)
        w.session["display"]["hide_skipped_prepare_tabs"] = True
        r.tabs.setCurrentIndex(r.tab_index["normalization"])
        r.step_next.click()
        self.assertEqual(r.tabs.currentIndex(), r.tab_index["dose"])

    def test_dose_step_requires_roi_before_preview_and_save(self):
        self.dataset()
        w = self.window
        w.set_stage("Prepare", "Tomography")
        r = w.prepare_review
        r.tabs.setCurrentIndex(r.tab_index["dose"])
        w.tomography_dose_check.click()
        self.assertTrue(r.dose_roi_button.isVisibleTo(r.dock))
        self.assertFalse(r.check_button.isEnabled())
        self.assertFalse(r.step_button.isEnabled())
        self.assertIn("open-beam ROI first", r.dock_status.text())
        self.place_roi((2, 3, 4, 5))
        self.assertFalse(r.dose_roi_button.isVisibleTo(r.dock))
        self.assertTrue(r.check_button.isEnabled())
        self.assertTrue(r.step_button.isEnabled())

    def test_every_tomography_stage_pins_actions_and_continue(self):
        w = self.window
        docks = w.stage_docks
        w.set_stage("Dataset", "Tomography")
        self.assertFalse(docks.continue_buttons["Dataset"].isEnabled())
        self.dataset()
        w.set_stage("Dataset", "Tomography")
        docks.continue_buttons["Dataset"].click()
        self.assertEqual(w.stage, "Prepare")
        for stage, action, following in (
            ("Geometry", w.adopt_button, "Trials"),
            ("Trials", w.create_trial_button, "Run"),
        ):
            w.set_stage(stage, "Tomography")
            self.assertTrue(w.inspector_dock.isVisibleTo(w))
            self.assertTrue(docks.pages[stage].isVisibleTo(w))
            self.assertFalse(w.prepare_review.dock.isVisibleTo(w))
            self.assertIs(action.parentWidget(), docks.pages[stage])
            self.assertTrue(docks.status[stage].text())
            docks.continue_buttons[stage].click()
            self.assertEqual(w.stage, following)
        self.assertFalse(docks.continue_buttons["Run"].isEnabled())
        w._dataset.store.write_stage(
            "reconstruction-stage-test", {"volume": np.ones((4, 32, 32), np.float32)},
            {}, parent="attenuation-prepared",
        )
        w.open_checkpoint(w._real_run_dir)
        self.wait_for_task()
        w.set_stage("Run", "Tomography")
        self.assertTrue(w.postprocessing.tabBar().isHidden())
        docks.continue_buttons["Run"].click()
        self.assertEqual(w.stage, "Results")
        self.assertFalse(w.postprocessing.tabBar().isHidden())
        self.assertEqual(w.postprocessing.section, "view")
        self.assertIs(w.postprocessing.currentWidget(), w.volume_panel)
        self.assertEqual(w.volume_panel.tilt.accessibleName(), "Volume display tilt about X")
        self.assertTrue(w.inspector_column.isHidden())

        def visible_tabs():
            return [w.postprocessing.tabText(i) for i in range(w.postprocessing.count())
                    if w.postprocessing.isTabVisible(i)]

        self.assertEqual(visible_tabs(), ["X/Y/Z slices", "Compare", "Analyze", "Export"])
        viewer_index = w.stage_bar.currentIndex()
        self.assertEqual(w.stage_bar.tabText(viewer_index), "Recon Viewer")
        self.assertEqual(w.stage_bar.tabText(viewer_index - 1), "Postprocessing")
        w.stage_bar.setCurrentIndex(viewer_index - 1)
        self.assertEqual(w.postprocessing.section, "overview")
        self.assertEqual(visible_tabs(), ["Overview", "Crop", "Denoise", "Ring Removal"])
        w.postprocessing.open_section("filter")
        w.stage_bar.setCurrentIndex(viewer_index)
        self.assertIs(w.postprocessing.currentWidget(), w.volume_panel)
        w.stage_bar.setCurrentIndex(viewer_index - 1)
        self.assertEqual(w.postprocessing.section, "filter")
        w.set_stage("Prepare", "Tomography")
        self.assertTrue(w.prepare_review.dock.isVisibleTo(w))
        self.assertFalse(any(page.isVisibleTo(w) for page in docks.pages.values()))
        # Only one status line: the duplicate row under the stage tabs is gone.
        self.assertIs(w.live_status.parentWidget(), w.statusBar())

    def test_final_step_opens_committed_volume_input_for_next(self):
        self.dataset()
        w = self.window
        w.set_stage("Prepare", "Tomography")
        w.denoise_combo.setCurrentText("Median")
        r = w.prepare_review
        r.tabs.setCurrentIndex(r.tab_index["denoise"])
        self.assertFalse(r.step_next.isEnabled())
        r.step_button.click()
        self.wait_for_task()
        self.assertFalse(w._preparation_is_current(), w.live_status.text())
        self.assertTrue(r.step_next.isEnabled())
        self.assertFalse((Path(r.partial_path) / "checkpoints/attenuation-prepared").exists())
        r.step_next.click()
        self.assertEqual(r.tabs.currentIndex(), r.tab_index["attenuation"])
        w.prepare_button.click()
        self.wait_for_task()
        self.assertTrue(w._preparation_is_current(), w.live_status.text())
        self.assertTrue(w.prepare_button.isHidden())
        self.assertEqual(r.tabs.currentIndex(), r.tab_index["result"])
        self.assertTrue(r.next.isEnabled())
        r.next.click()
        self.assertEqual(w.stage, "Geometry")

    def test_prepare_subsections_preview_adopt_save_and_apply(self):
        w = self.window
        yy, xx = np.indices((32, 32))
        self.write("WhiteField.tif", 110, (32, 32))
        self.write("DarkField.tif", 10, (32, 32))
        for i in range(12):
            frame = 40 + 2 * i + (xx // 3 + yy // 5) % 4
            frame[11, 14] = 500
            tifffile.imwrite(self.root / f"projection_{i:03}.tif", frame.astype(np.float32),
                             description=f"RotationAngle: {i*30}")
        w.import_dataset_folder(self.root)
        self.wait_for_task()
        w.set_stage("Prepare", "Tomography")
        w.binning_x.setValue(1)
        w.binning_y.setValue(1)
        review = w.prepare_review
        for old_control in (w.preprocess_a, w.preprocess_b, w.preprocess_view, w.row_slider):
            self.assertTrue(review.result_page.isAncestorOf(old_control))

        def go(section):
            review.tabs.setCurrentIndex(review.tab_index[section])
        def run(button):
            self.assertTrue(button.isEnabled(), w.live_status.text())
            button.click()
            self.wait_for_task()
            self.assertNotIn("failed", w.live_status.text().lower())
        go("merge")
        for method, key, default, control, caption in review.references.controls:
            if (method, key) == ("MAD adaptive", "bright_clip_sigma"):
                control.setValue(4.)
        self.assertEqual(w._recipe()["preparation"]["reference_params"]["bright_clip_sigma"], 4.)
        w.prepare_reference_combo.setCurrentText("Median")
        self.assertEqual(w._recipe()["preparation"]["reference_params"], {})
        w.raw_filter_check.setChecked(True)
        w.raw_filter_controls["threshold_kind"].setCurrentText("Manual")
        w.raw_filter_controls["dif"].setValue(50)
        go("raw")
        run(review.frames.run)
        self.assertIn("Remaining candidates", review.frames.metrics.text())
        self.assertIs(review.frames.metrics.parentWidget(), review.results_group)
        self.assertFalse(review.results_group.isHidden())
        self.assertIn("Changed pixels: 1", review.frames.metrics.text())
        # The bright replacement uses the first outlier color.
        self.assertEqual(review.frames.images[2].image[11, 14], 1)
        self.assertEqual(review.frames.images[2].image.sum(), 1)
        self.assertTrue(review.frames.display_controls.outlier_legend.isVisibleTo(w))
        self.assertIn("Sparse outlier replacement", review.frames.verdict.text())
        self.assertTrue(review.frames.charts.isHidden())
        go("merge")
        review.frames.role.setCurrentIndex(review.frames.role.findData("white"))
        review.frames.pixel_row.setValue(11)
        review.frames.pixel_col.setValue(14)
        run(review.frames.run)
        self.assertEqual(review.frames.images[0].image.shape, (32, 32))
        curves = review.frames.profiles.listDataItems()
        np.testing.assert_array_equal(curves[0].xData, [1])
        np.testing.assert_allclose(curves[0].yData, [110])
        np.testing.assert_allclose(curves[1].yData, [110])
        go("normalization")
        run(review.frames.run)
        self.assertTrue(review.frames.images[2].isHidden())  # Counts and transmission.
        w.session["display"]["roi"] = [0, 0, 8, 8]
        w._dose_roi_frame = "processed"
        w._dose_roi_loading = w._roi_loading_signature(w._loading_options())
        w.tomography_dose_check.setChecked(True)
        run(review.frames.run)
        self.assertTrue(review.frames.factors.isHidden())
        go("dose")
        review.frames.role.setCurrentIndex(review.frames.role.findData("sinogram"))
        review.frames.dose_row.setValue(11)
        run(review.frames.run)
        self.assertEqual(review.frames.images[0].image.shape, (12, 32))
        self.assertIn("Detector row 11", review.frames.note.text())
        self.assertEqual(len(review.frames.factors.listDataItems()[0].yData), 12)
        review.frames.role.setCurrentIndex(review.frames.role.findData("projection"))
        run(review.frames.run)
        self.assertEqual(len(review.frames.factors.listDataItems()[0].yData), 1)
        review.frames.full_dose.setChecked(True)
        run(review.frames.run)
        self.assertEqual(len(review.frames.factors.listDataItems()[0].yData), 12)
        self.assertIn("Dose multiplier", review.frames.metrics.text())
        go("normalized_outliers")
        self.assertEqual(review.step_next.text(), "Skip")
        self.assertFalse(review.step_button.isVisibleTo(w))
        w.normalized_filter_check.setChecked(True)
        w._apply_live_state()
        run(review.frames.run)
        self.assertIn("Changed pixels", review.frames.metrics.text())
        w.normalized_filter_check.setChecked(False)
        go("stripe")
        run(review.locate)
        review.stripes.row.setValue(11)
        review.stripes.candidate.set_selection("Sorting", {"size": 3})
        run(review.stripes.run_button)
        self.assertEqual(review.stripes.images[0].image.shape, (12, 32))
        expected = review.stripes.images[1].image.copy()
        review.stripes.use_buttons[1].click()
        self.assertEqual(w.ring_combo.currentText(), "Sorting")
        np.testing.assert_array_equal(review.stripes.images[1].image, expected)
        self.assertEqual(w._recipe()["preparation"]["ring"]["size"], 3)
        self.assertFalse((self.root / "run" / "checkpoints").exists())
        go("denoise")
        w.denoise_combo.setCurrentText("Bilateral")
        for method, key, default, control, caption in review.denoise.controls:
            if (method, key) == ("Bilateral", "sigma_color"):
                control.setValue(.083)
        run(review.frames.run)
        self.assertIsNotNone(review.frames.images[2].image)
        panel = review.denoise_comparison
        panel.boxes[0].setCurrentText("Median")
        panel.edit(0, "size", 3)
        run(review.frames.run)
        request, (a, b), _ = panel.result
        self.assertEqual(request, [("Median", {"size": 3}), ("Bilateral", {"sigma_color": .083})])
        np.testing.assert_array_equal(a["before"], b["before"])
        np.testing.assert_array_equal(review.frames.images[2].image, b["after"] - a["after"])
        panel.view.setCurrentText("Input vs B")
        np.testing.assert_array_equal(review.frames.images[0].image, b["before"])
        np.testing.assert_array_equal(review.frames.images[2].image, b["after"] - b["before"])
        panel.use[0].click()
        self.assertEqual(w._recipe()["preparation"]["denoise"], "median")
        self.assertEqual(w._recipe()["preparation"]["denoise_params"], {"size": 3})
        w.denoise_combo.setCurrentText("BM3D · generic")
        self.assertEqual(w._recipe()["preparation"]["denoise_params"], {})
        w.denoise_combo.setCurrentText("None")
        config = self.root / "chosen.json"
        with mock.patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(config), "")):
            w.export_processing_settings()
        self.assertEqual(json.loads(config.read_text())["preparation"]["ring"]["size"], 3)
        go("raw")
        self.assertFalse(review.step_next.isEnabled())
        self.assertFalse(review.mode_buttons["saved"].isEnabled())
        self.assertTrue(review.cache_raw.isChecked())
        run(review.step_button)
        branch = Path(review.partial_path)
        self.assertTrue((branch / "checkpoints/raw_filtered/complete.json").is_file())
        self.assertTrue(review.step_next.isEnabled())
        # After saving, the full saved stack opens for review before continuing.
        self.assertIs(review.stack.currentWidget(), review.browser)
        self.assertEqual(review.browser.stage, "raw_filtered")
        self.assertEqual(review.browser.slider.maximum(), 11)
        review.browser.slider.setValue(5)
        self.assertIn("Projection 6 of 12", review.browser.canvas.title_label.text())
        review.browser.view.setCurrentText("Sinogram")
        self.assertEqual(review.browser.canvas.image.shape, (12, 32))
        review.mode_buttons["check"].click()
        self.assertIs(review.stack.currentWidget(), review.frames)
        review.step_next.click()
        self.assertEqual(review.step_next.text(), "Skip")
        review.step_next.click()
        self.assertEqual(review.tabs.currentIndex(), review.tab_index["normalization"])
        run(review.step_button)
        self.assertTrue((branch / "checkpoints/flat_corrected/complete.json").is_file())
        self.assertFalse((branch / "checkpoints/normalized/complete.json").is_file())
        self.assertTrue(review.step_next.isEnabled())
        review.step_next.click()
        self.assertEqual(review.tabs.currentIndex(), review.tab_index["dose"])
        run(review.step_button)
        self.assertTrue((branch / "checkpoints/normalized/complete.json").is_file())
        self.assertFalse((branch / "checkpoints/preprocessed").exists())
        self.assertIn("normalized", review.step_note.text())
        review.partial_path = review.source = review.source_key = None
        w.denoise_combo.setCurrentText("Median")
        go("normalized_outliers")
        run(review.frames.run)
        self.assertEqual(review.source.run_dir, branch)
        w.denoise_combo.setCurrentText("None")
        go("stripe")
        run(review.step_button)
        self.assertTrue((branch / "checkpoints/striped/complete.json").is_file())
        self.assertFalse((branch / "checkpoints/preprocessed").exists())
        review.browser.view.setCurrentText("Sinogram")
        review.browser.index.setValue(11)
        w.session_path = self.root / "partial-workspace.json"
        self.assertTrue(w.save_workspace())
        self.assertTrue(w.open_session_path(w.session_path))
        self.wait_for_task()
        self.assertEqual((w.mode, w.stage), ("Tomography", "Prepare"))
        self.assertEqual(review.tabs.currentIndex(), review.tab_index["stripe"])
        self.assertEqual(review.partial_path, str(branch))
        self.assertIs(review.stack.currentWidget(), review.browser)
        self.assertEqual(review.browser.view.currentText(), "Sinogram")
        self.assertEqual(review.browser.index.value(), 11)
        np.testing.assert_allclose(review.browser.canvas.image, expected, rtol=1e-6)
        for section, stage in (("raw", "raw_filtered"), ("normalization", "flat_corrected"),
                               ("dose", "normalized"), ("stripe", "striped")):
            with self.subTest(section=section):
                go(section)
                self.assertTrue(review.mode_buttons["check"].isChecked())
                review.mode_buttons["saved"].click()
                self.assertIs(review.stack.currentWidget(), review.browser)
                self.assertEqual(review.browser.stage, stage)
                self.assertIsNotNone(review.browser.canvas.image)
        go("result")
        run(review.measure)
        self.assertIn("checkpoints", review.storage_note.text())
        self.assertFalse(review.keep.isEnabled())
        go("attenuation")
        w.prepare_target_combo.setCurrentText("Cluster")
        self.assertEqual(w.prepare_button.text(), "Submit preparation to cluster")
        w.prepare_target_combo.setCurrentText("Local")
        run(w.prepare_button)
        self.assertEqual(review.tabs.currentIndex(), review.tab_index["result"])
        review.next.click()
        self.assertEqual(w.stage, "Geometry")
        w.set_stage("Prepare", "Tomography")
        review.select_result()
        np.testing.assert_allclose(w._dataset.sinogram(11), expected, rtol=1e-6)
        self.assertTrue(review.keep.isEnabled())
        self.assertEqual(review.keep.text(), "Clear intermediate caches…")
        self.assertIn("Estimated disk space to free", review.cleanup_note.text())
        self.assertIn("Keeps final prepared projections and attenuation", review.cleanup_note.text())
        self.assertTrue(review.next.isEnabled())
        with mock.patch.object(
            QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Cancel
        ) as confirm:
            review.keep.click()
        self.assertIn("Clear intermediate caches", confirm.call_args.args[1])
        self.assertIn("source TIFFs", confirm.call_args.args[2])
        self.assertIn("Intermediate cache data to remove", confirm.call_args.args[2])
        self.assertIn("Estimated disk space to free", confirm.call_args.args[2])
        self.assertIn("Shared checkpoint files are counted once", confirm.call_args.args[2])
        self.assertIn("preparation folders for this scan", confirm.call_args.args[2])
        self.assertTrue(w._dataset.has_stage("normalized"))
        with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes):
            run(review.keep)
        self.assertEqual(w.stage, "Prepare")
        self.assertEqual(review.tabs.currentIndex(), review.tab_index["result"])
        self.assertIn("Intermediate caches cleared", review.cleanup_note.text())
        self.assertFalse(review.storage_report["scan"]["clearable"])
        self.assertTrue(review.next.isEnabled())
        self.assertFalse(w._dataset.has_stage("normalized"))
        np.testing.assert_allclose(w._dataset.sinogram(11), expected, rtol=1e-6)
        w.set_stage("Prepare", "Tomography")
        w.refresh_preprocessing()
        self.assertIsNone(w.preprocess_a.image)
        self.assertFalse(review.keep.isEnabled())

    def test_alternate_radiography_saves_reopen_their_own_results(self):
        w = self.window
        first = self.write("sample_a_0000.tif", 50)
        w.add_source_paths("projections", [first, self.write("sample_b_0000.tif", 25)])
        w.add_source_paths("white", [self.write("white.tif", 100)])
        w.set_stage("Process", "Radiography")
        self.enable_reduction_save()
        w.run_radiography()
        self.wait_for_task()
        names = list(w._live_result.products)
        self.assertEqual(len(names), 2)
        w.compare_check.setChecked(True)
        w.left_group_combo.setCurrentText(names[1])
        w.left_product_combo.setCurrentText("Merged counts")
        w.right_group_combo.setCurrentText(names[0])
        w.product_combo.setCurrentText("Attenuation")
        w.radiography_viewer.levels.set_limits(-0.1, 2)
        w.radiography_viewer.levels.set_colormap("magma")
        w.radiography_viewer.levels.set_gamma(2)
        w.link_zoom_check.setChecked(False)
        left, right = w.image_a.image.copy(), w.image_b.image.copy()
        first_workspace = self.root / "first-radio.json"
        w.session_path = first_workspace
        self.assertTrue(w.save_workspace())
        first_cache = w.session["radiography_cache"]
        self.assertTrue(w.save_workspace())
        self.assertEqual(w.session["radiography_cache"], first_cache)

        second_workspace = self.root / "second-radio.json"
        with mock.patch.object(QtWidgets.QFileDialog, "getSaveFileName",
                               return_value=(str(second_workspace), "")):
            self.assertTrue(w.save_workspace(save_as=True))
        self.write("sample_a_0000.tif", 80)
        w.set_stage("Process", "Radiography")
        w.run_radiography()
        self.wait_for_task()
        w.set_stage("Export", "Radiography")
        self.assertTrue(w.save_workspace())
        self.assertNotEqual(w.session["radiography_cache"], first_cache)

        self.assertTrue(w.open_session_path(first_workspace))
        self.wait_for_task()
        self.assertEqual(w.stage, "Review")
        self.assertTrue(w.compare_check.isChecked())
        self.assertEqual(w.left_group_combo.currentText(), names[1])
        self.assertFalse(w.link_zoom_check.isChecked())
        self.assertTrue(w.radiography_viewer.controls.raw_toggle.isChecked())
        self.assertEqual(w.radiography_viewer.controls.colormap.currentText(), "magma")
        self.assertEqual(w.radiography_viewer.levels.gamma, 2)
        np.testing.assert_allclose(w.image_b.image_item.getLevels(), [-0.1, 2])
        np.testing.assert_array_equal(w.image_a.image, left)
        np.testing.assert_array_equal(w.image_b.image, right)
        self.assertTrue(w.open_session_path(second_workspace))
        self.wait_for_task()
        self.assertEqual(w.stage, "Review")
        np.testing.assert_allclose(w._live_result.products[names[0]].transmission, 0.8)
        w.set_stage("Process", "Radiography")
        self.assertIsNotNone(w.image_b.image)

    def test_radiography_overview_loads_portable_settings_without_processing(self):
        w = self.window
        w.cpu_spin.setValue(1)
        w.set_stage("Dataset", "Radiography")
        self.assertTrue(w.tomography_storage.isHidden())
        w.set_stage("Dataset", "Tomography")
        self.assertFalse(w.tomography_storage.isHidden())
        w.set_stage("Dataset", "Radiography")
        white = self.write("white.tif", 100)
        w.add_source_paths("white", [white])
        w.add_source_paths("projections", [self.write("old_01.tif", 30)])
        w.stage_docks.radiography_continue["Dataset"].click()
        panel = w.radiography_process
        self.assertEqual(panel.tabs.currentIndex(), 0)
        self.assertTrue(w.reduce_button.isVisibleTo(w))
        self.assertFalse(panel.preview_step.isVisibleTo(w))
        self.assertTrue(w.reference_combo.isVisibleTo(w))
        self.assertTrue(w.radio_output_combo.isVisibleTo(w))
        w._set_detector_crop([2, 18, 4, 26])
        w.reference_combo.setCurrentText("Mean")
        w.raw_filter_check.setChecked(False)
        w.dose_check.setChecked(True)
        w.session["display"]["roi"] = [6, 4, 4, 3]
        w._dose_roi_frame = "native"
        w.method_parameters.setPlainText('{"ring":{"size":21}}')
        w.radio_save_checkpoint.setChecked(True)
        path = self.root / "setup.json"
        with mock.patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(path), "")):
            panel.save_settings.click()
        self.assertTrue(path.exists(), w.live_status.text())
        data = json.loads(path.read_text())
        self.assertNotIn(str(self.root), path.read_text())
        self.assertNotIn("save_reduction_checkpoint", data["pipeline"])
        self.assertNotIn("ring", data["pipeline"]["advanced_settings"])
        self.assertEqual(data["dose_roi"], [6, 4, 4, 3])
        self.assertEqual(data["pipeline"]["radiography_crop"], [2, 18, 4, 26])

        w.clear_sources("projections")
        samples = [self.write("new_01.tif", 10), self.write("new_02.tif", 20),
                   self.write("other_01.tif", 40)]
        w.add_source_paths("projections", samples)
        w.set_stage("Process", "Radiography")
        w._set_detector_crop(None)
        w.dose_check.setChecked(False)
        w.radio_save_checkpoint.setChecked(False)
        w.raw_filter_check.setChecked(True)
        w.radio_grouping.setCurrentIndex(w.radio_grouping.findData("all"))
        w.reference_combo.setCurrentText("Median")
        w.method_parameters.setPlainText('{"ring":{"size":11}}')
        with mock.patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            panel.load_settings.click()
        self.assertIsNone(w._live_task)
        self.assertIsNone(w._live_result)
        self.assertEqual(w.session["sources"]["projections"], samples)
        self.assertEqual(w.session["sources"]["white"], [white])
        self.assertEqual(w._method_settings()["ring"], {"size": 11})
        self.assertEqual(panel.sample.count(), 2)
        self.assertIn("2 groups", panel.scope.text())
        self.assertIn("Mean", panel.summary.topLevelItem(1).text(1))
        self.assertEqual(w._radiography_config()[0].dose_roi, (6, 4, 4, 3))
        self.assertFalse(w.raw_filter_check.isChecked())
        self.assertFalse(w.radio_save_checkpoint.isChecked())
        self.assertTrue(w.reduce_button.isEnabled(), w.live_status.text())
        with mock.patch.object(QtWidgets.QFileDialog, "getExistingDirectory") as folder:
            w.reduce_button.click()
            self.wait_for_task()
            folder.assert_not_called()
        self.assertEqual(w.stage, "Review", w.live_status.text())
        self.assertEqual(len(w._live_result.products), 2)
        self.assertEqual(w._live_result.products["new"].combined.shape, (16, 22))
        np.testing.assert_allclose(w._live_result.products["new"].combined, 15)
        self.assertFalse((self.root / "run").exists())

    def test_invalid_radiography_settings_preserve_current_controls_and_result(self):
        w = self.window
        w.add_source_paths("projections", [self.write("part.tif", 12)])
        w.set_stage("Process", "Radiography")
        w.run_radiography()
        self.wait_for_task()
        w.set_stage("Process", "Radiography")
        before, result = w._radiography_settings_snapshot(), w._live_result
        path = self.root / "settings.json"
        with mock.patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(path), "")):
            w.save_radiography_settings()
        data = json.loads(path.read_text())
        data["pipeline"]["merge_all_samples"] = True
        data["pipeline"]["raw_filter"]["size"] = 4
        with mock.patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            for content in ("{}", "{", json.dumps(data)):
                path.write_text(content)
                w.load_radiography_settings()
                self.assertIn("Could not load settings", w.live_status.text())
                self.assertEqual(w._radiography_settings_snapshot(), before)
                self.assertIs(w._live_result, result)
        with mock.patch.object(QtWidgets.QFileDialog, "getExistingDirectory", return_value=""):
            w.radio_save_checkpoint.setChecked(True)
            w.run_radiography()
        self.assertIsNone(w._live_task)
        self.assertIs(w._live_result, result)

    def test_radiography_optional_crop_restores_bounds_and_skips_in_both_modes(self):
        w = self.window
        w.add_source_paths("white", [self.write("white.tif", 100)])
        w.add_source_paths("projections", [self.write("one.tif", 25), self.write("two.tif", 50)])
        w.set_stage("Process", "Radiography")
        panel = self.select_radiography_step("crop")
        panel.preview_step.click()
        self.wait_for_task()
        self.assertFalse(w.radio_crop_check.isChecked())
        self.assertFalse(panel.canvases[0].roi.isVisible())
        w.radio_crop_check.click()
        for field, value in zip(panel.crop_fields, (2, 22, 3, 20)):
            field.setValue(value)
        w.radio_crop_button.click()
        self.wait_for_task()
        self.assertEqual(panel.canvases[1].image.shape, (20, 17))
        saved = w._radiography_settings_snapshot()
        w.radio_crop_check.click()
        self.wait_for_task()
        self.assertIsNone(w._radiography_settings_snapshot()["pipeline"]["radiography_crop"])
        self.assertTrue(panel.crop_row.isHidden())
        self.assertTrue(panel.canvases[1].isHidden())
        self.assertFalse(w.radio_crop_button.isEnabled())
        panel.next_step.click()
        self.assertEqual(panel.selected_stage(), "merge")
        panel.timer.stop()
        panel.mode.setCurrentIndex(1)
        self.select_radiography_step("crop")
        panel.preview_step.click()
        self.wait_for_task()
        w.radio_crop_check.click()
        self.wait_for_task()
        self.assertEqual(w._radiography_config()[0].crop, [2, 22, 3, 20])
        self.assertEqual(panel.canvases[1].image.shape, (20, 17))
        w.radio_crop_check.click()
        self.wait_for_task()
        panel.next_step.click()
        w.run_radiography()
        self.wait_for_task()
        self.assertIsNone(w._live_result.config.crop)
        for product in w._live_result.products.values():
            self.assertEqual(product.transmission.shape, (48, 64))
        w._use_radiography_settings({"settings": saved})
        self.assertTrue(w.radio_crop_check.isChecked())

    def test_reprocess_or_restore_on_continue(self):
        w = self.window
        w.add_source_paths("white", [self.write("white.tif",100)])
        w.add_source_paths("projections", [self.write("a_0.tif",30),self.write("a_1.tif",40)])
        w.set_stage("Process","Radiography")
        panel = self.select_radiography_step("merge")
        w.reference_combo.setCurrentText("Mean")
        panel.process_step.click()
        self.wait_for_task()
        self.assertEqual(panel.process_step.text(),"Reprocess")
        for action in ("Cancel","Discard changes","Reprocess first"):
            w.reference_combo.setCurrentText("Median")
            self.assertTrue(panel.next_step.isEnabled())
            def click():
                box = self.app.activeModalWidget()
                next(b for b in box.buttons() if b.text()==action).click()
            QtCore.QTimer.singleShot(0,click)
            panel.next_step.click()
            self.wait_for_task()
            if action == "Cancel":
                self.assertEqual(panel.selected_stage(),"merge")
            else:
                self.assertEqual(panel.selected_stage(),"raw_filter")
                self.assertEqual(w.reference_combo.currentText(),"Mean" if action=="Discard changes" else "Median")
                panel = self.select_radiography_step("merge")

    def test_guided_radiography_all_groups_and_backtracking(self):
        w = self.window
        w.add_source_paths("white", [self.write("white.tif", 100)])
        w.add_source_paths("projections", [self.write("one_0.tif", 25), self.write("two_0.tif", 50)])
        w.set_stage("Process", "Radiography")
        panel = self.select_radiography_step("crop")

        def automatic_preview():
            deadline = time.monotonic() + 3
            while panel.timer.isActive() and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(.01)
            self.wait_for_task()
            self.assertIsNotNone(panel.canvases[0].image, w.live_status.text())

        automatic_preview()
        self.assertFalse(w.radio_crop_check.isChecked())
        self.assertTrue(panel.crop_row.isHidden())
        w.radio_crop_check.click()
        self.assertFalse(panel.crop_row.isHidden())
        for field, value in zip(panel.crop_fields, (2, 22, 3, 20)):
            field.setValue(value)
        for step in ("crop", "merge", "raw_filter", "alignment", "normalize", "dose",
                     "normalized_filter", "denoise", "attenuation"):
            self.assertEqual(panel.selected_stage(), step, w.live_status.text())
            automatic_preview()
            if not panel.process_step.isHidden():
                self.assertFalse(panel.next_step.isEnabled(), step)
                panel.process_step.click()
                self.wait_for_task()
                self.assertEqual(panel.selected_stage(), step)
            self.assertTrue(panel.next_step.isEnabled(), (step, w.live_status.text()))
            if step == "crop":
                self.assertEqual(w.session["pipeline"]["radiography_crop"], [2, 22, 3, 20])
            if step == "merge":
                self.assertIn(("two", "sample", "merge"), w._radiography_step_state)
                panel.next_sample.click()
                automatic_preview()
                np.testing.assert_allclose(panel.canvases[1].image, 50)
                panel.previous_sample.click()
                automatic_preview()
            panel.next_step.click()
            self.wait_for_task()
        self.assertEqual(w.stage, "Review", w.live_status.text())
        self.assertEqual(list(w._live_result.products), ["one", "two"])
        w.set_stage("Process", "Radiography")
        panel.mode.setCurrentIndex(1)
        with mock.patch("neutron_imaging_gui.radiography_stages._merge_files",
                        side_effect=AssertionError("unexpected repeat merge")):
            self.select_radiography_step("normalize")
            panel.sample.setCurrentText("two")
            automatic_preview()
            np.testing.assert_allclose(panel.canvases[1].image, .5)
            self.assertEqual(panel.canvases[1].image.shape, (20, 17))
            self.assertTrue(panel.process_step.isHidden())

    def test_radiography_alignment_preview_settings_and_reduction(self):
        w = self.window
        w.resize(1280, 760)
        w.show()
        y, x = np.indices((48, 64))
        white = (100 - 40 * np.exp(-((y - 21)**2 + (x - 35)**2) / 10)).astype(np.float32)
        tifffile.imwrite(self.root / "white.tif", white)
        tifffile.imwrite(self.root / "part.tif", np.roll(white, 2, axis=0) / 2)
        w.add_source_paths("white", [self.root / "white.tif"])
        w.add_source_paths("projections", [self.root / "part.tif"])
        w.set_stage("Process", "Radiography")
        w.raw_filter_check.setChecked(False)
        w._set_detector_crop([4, 44, 10, 60])
        panel = self.select_radiography_step("alignment")
        controls = panel.alignment
        self.assertFalse(controls.enabled_check.isChecked())
        panel.preview_step.click()
        self.wait_for_task()
        self.app.processEvents()
        default = panel.norm_canvases[0].image.copy()
        self.assertIsNone(panel.norm_canvases[1].image)
        event = mock.Mock()
        event.button.return_value = QtCore.Qt.LeftButton
        event.double.return_value = False
        view = panel.canvases[0].view_box
        event.scenePos.return_value = view.mapViewToScene(QtCore.QPointF(25.5, 17.5))
        panel._pick_spot(event)
        self.assertEqual(controls.points, [[21, 35]], w.live_status.text())
        self.assertTrue(controls.enabled_check.isChecked())
        controls.half.setValue(8)
        controls.subpixel.setChecked(False)
        self.assertTrue(panel.timer.isActive())
        panel.timer.timeout.emit()
        self.wait_for_task()
        np.testing.assert_array_equal(panel.norm_canvases[0].image, default)
        np.testing.assert_allclose(panel.norm_canvases[1].image, .5, atol=1e-6)
        self.assertIn("Y +2.000", panel.status.text())
        self.assertTrue(panel.matches.isVisible())
        np.testing.assert_allclose(panel.matches.getData(), [[25.5],[19.5]])
        path = self.root / "align.json"
        with mock.patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(path), "")):
            w.save_radiography_settings()
        controls.undo.click()
        self.assertFalse(controls.enabled_check.isChecked())
        with mock.patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            w.load_radiography_settings()
        self.assertEqual(controls.points, [[21, 35]])
        w.run_radiography()
        self.wait_for_task()
        product = w._live_result.products["part"]
        self.assertEqual(product.normalization_diagnostics["white_shift_yx_pixels"], [2., 0.])
        np.testing.assert_allclose(product.transmission, .5, atol=1e-6)
        w.set_stage("Process", "Radiography")
        w.radio_output_combo.setCurrentText("Merged counts only")
        self.assertIsNone(w._radiography_config()[0].white_alignment)

    def test_subfolder_import_groups_by_name_and_uid_and_resets_merge_all(self):
        w = self.window
        w.set_stage("Dataset", "Radiography")
        first = self.write("iPod_imaging_85mm_3f245f6a_0001.tif", 10)
        self.write("WhiteField_85mm_becda359_0001.tif", 100)
        nested = self.root / "more"
        nested.mkdir()
        self.write("more/iPod_imaging_85mm_12345678_0001.tif", 20)
        self.write("more/other_85mm_3f245f6a_0001.tif", 40)
        w.import_dataset_folder(self.root)
        self.wait_for_task()
        self.assertEqual(w.session["sources"]["projections"], [first])
        self.assertEqual(len(w.session["sources"]["white"]), 1)
        w.set_stage("Process", "Radiography")
        w.radio_grouping.setCurrentIndex(w.radio_grouping.findData("all"))
        w.include_subfolders.setChecked(True)
        w.add_source_paths("projections", [nested, nested])
        self.wait_for_task()
        w.set_stage("Process", "Radiography")
        panel = w.radiography_process
        self.assertEqual(w.radio_grouping.currentData(), "uid")
        self.assertEqual(panel.sample.count(), 3)
        w.radio_grouping.setCurrentIndex(w.radio_grouping.findData("name"))
        self.assertEqual(panel.sample.count(), 2)
        panel.sample.setCurrentText("iPod_imaging_85mm")
        self.assertEqual(len(panel.selected_files()[1]), 2)
        w.reference_combo.setCurrentText("Mean")
        w.run_radiography()
        self.wait_for_task()
        self.assertEqual(list(w._live_result.products), ["iPod_imaging_85mm", "other_85mm"])
        np.testing.assert_allclose(w._live_result.products["iPod_imaging_85mm"].transmission, .15)
        with mock.patch.object(w, "_confirm_discard", return_value=True):
            w.import_dataset_folder(self.root)
            self.wait_for_task()
        self.assertEqual(len(w.session["sources"]["projections"]), 3)
        self.assertEqual(w.radio_grouping.currentData(), "uid")

    def test_large_variant_asks_for_storage_separate_from_tomography(self):
        w = self.window
        w.add_source_paths("projections", [self.write("part.tif", 12)])
        w.set_stage("Process", "Radiography")
        folder = self.root / "variants"
        with mock.patch("neutron_imaging_gui.processing.SMALL_INPUT_BYTES", 1), \
                mock.patch.object(QtWidgets.QFileDialog, "getExistingDirectory", return_value=str(folder)) as ask:
            w.radiography_process.test.click()
            self.wait_for_task()
            ask.assert_called_once()
        variant = w.session["radiography_variants"][0]
        self.assertTrue(Path(variant["checkpoint"]).is_relative_to(folder))
        self.assertTrue(Path(variant["checkpoint"]).is_dir())
        self.assertFalse((self.root / "run").exists())

    def test_radiography_step_compare_restores_one_setting_and_reopens_tab(self):
        w = self.window
        w.cpu_spin.setValue(1)
        w.add_source_paths("white", [self.write("white.tif", 100)])
        w.add_source_paths("projections", [
            self.write("sample_a_0000.tif", 10), self.write("sample_a_0001.tif", 20),
            self.write("sample_a_0002.tif", 90),
        ])
        w.set_stage("Process", "Radiography")
        w.outlier_check.setChecked(False)
        w.dose_check.setChecked(True)
        self.assertIsNone(w._dose_roi_frame)
        panel = self.select_radiography_step("merge")
        for method, expected in (("Median", 20), ("Mean", 40)):
            w.reference_combo.setCurrentText(method)
            panel.preview_step.click()
            self.wait_for_task()
            np.testing.assert_allclose(panel.canvases[1].image, expected)

        panel.view_mode.setCurrentIndex(panel.view_mode.findData("previous"))
        np.testing.assert_allclose(panel.canvases[2].image, 20)
        self.assertIn("Median", panel.canvases[0].title_label.text())
        self.assertIn("Mean", panel.canvases[1].title_label.text())
        w.dose_check.setChecked(False)
        panel.use_previous.click()
        self.assertEqual(w.reference_combo.currentText(), "Median")
        self.assertFalse(w.dose_check.isChecked())
        panel.preview_step.click()
        self.wait_for_task()
        np.testing.assert_allclose(panel.canvases[1].image, 20)

        w.dose_check.setChecked(True)
        self.select_radiography_step("normalize")
        panel.preview_step.click()
        self.wait_for_task()
        np.testing.assert_allclose(panel.canvases[1].image, 0.2)
        self.assertTrue(panel.canvases[2].isHidden())
        self.assertIsNone(w._live_result)
        self.assertFalse(w.reduce_button.isEnabled())

        w.session_path = self.root / "radiography-steps.nig.json"
        self.assertTrue(w.save_workspace())
        self.assertTrue(w.open_session_path(w.session_path))
        self.wait_for_task()
        self.assertEqual(panel.selected_stage(), "normalize")
        self.assertIsNone(panel.canvases[1].image)

    def test_radiography_variants_compare_one_group_and_apply_to_all_groups(self):
        from neutron_imaging_gui.radiography_process import RadiographyComparisons, read_variant_image

        w = self.window
        w.cpu_spin.setValue(1)
        w.add_source_paths("white", [self.write("white.tif", 100)])
        w.add_source_paths("projections", [
            self.write("sample_a_0000.tif", 10), self.write("sample_a_0001.tif", 20),
            self.write("sample_a_0002.tif", 90), self.write("sample_b_0000.tif", 55),
        ])
        w.set_stage("Process", "Radiography")
        panel = w.radiography_process
        self.assertEqual(panel.sample.count(), 2)
        self.select_radiography_step("denoise")
        self.assertTrue(w.radio_crop_group.isHidden())
        self.assertFalse(w.radiography_denoise_group.isHidden())
        self.select_radiography_step("crop")
        self.assertFalse(w.radio_crop_group.isHidden())
        self.select_radiography_step("summary")
        w.outlier_check.setChecked(False)
        for method in ("Median", "Mean"):
            w.reference_combo.setCurrentText(method)
            panel.test.click()
            self.wait_for_task()
            self.assertEqual(w.stage, "Process")
            self.assertIsNone(w._live_result)
        records = w.session["radiography_variants"]
        self.assertEqual([item["number"] for item in records], [1, 2])
        self.assertFalse((self.root / "run" / "reductions").exists())
        for record, expected in zip(records, (0.2, 0.4)):
            self.assertIn("replay", record)
            image, _, inputs = read_variant_image(record, "Final transmission")
            np.testing.assert_allclose(image, expected)
            self.assertEqual(len(inputs), 3)
        dialog = RadiographyComparisons(records)
        try:
            deadline = time.monotonic() + 10
            while dialog._task is not None and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.005)
            self.assertIsNone(dialog._task)
            self.assertIsNotNone(dialog.canvases[2].image, dialog.status.text())
            np.testing.assert_allclose(dialog.canvases[2].image, 0.2)
        finally:
            dialog.reject()
            dialog.deleteLater()

        w.session_path = self.root / "variants.nig.json"
        self.assertTrue(w.save_workspace())
        self.assertTrue(w.open_session_path(w.session_path))
        self.wait_for_task()
        self.assertEqual(len(w.session["radiography_variants"]), 2)
        self.assertEqual(panel.selected_stage(), "summary")
        full_output = str(self.root / "full")
        w.output_edit.setText(full_output)
        w._use_radiography_settings(w.session["radiography_variants"][0])
        self.assertEqual(w.reference_combo.currentText(), "Median")
        self.assertEqual(w.output_edit.text(), full_output)
        w.run_radiography()
        self.wait_for_task()
        self.assertEqual(w.stage, "Review")
        self.assertEqual(len(w._live_result.products), 2)
        first = next(iter(w._live_result.products.values()))
        np.testing.assert_allclose(first.transmission, 0.2)

    def test_workspace_reopens_outlier_denoise_and_summary_checkpoints(self):
        self.dataset()
        w = self.window
        review = w.prepare_review
        w.set_stage("Prepare", "Tomography")
        w.normalized_filter_check.setChecked(True)
        w.denoise_combo.setCurrentText("Median")
        w.prepare_real_dataset()
        self.wait_for_task()
        self.assertIn("Preparation complete", w.live_status.text())
        expected = {
            stage: np.asarray(w._dataset.stage(stage)["projections"][0])
            for stage in ("filtered", "preprocessed")
        }
        review.select_result()
        review.show_images.setChecked(True)
        w.session_path = self.root / "filtered-workspace.json"
        self.assertTrue(w.save_workspace())
        self.assertTrue(w.open_session_path(w.session_path))
        self.wait_for_task()
        self.assertEqual(review.tabs.currentIndex(), review.tab_index["result"])
        self.assertTrue(review.show_images.isChecked())
        self.assertFalse(review.checkpoint_view.isHidden())
        self.assertIsNotNone(w.preprocess_b.image)
        for section, stage in (("normalized_outliers", "filtered"), ("denoise", "preprocessed")):
            with self.subTest(section=section):
                review.tabs.setCurrentIndex(review.tab_index[section])
                self.assertIs(review.stack.currentWidget(), review.browser)
                self.assertEqual(review.browser.stage, stage)
                review.browser.view.setCurrentText("Projection")
                review.browser.index.setValue(0)
                np.testing.assert_array_equal(review.browser.canvas.image, expected[stage])

    def test_workspace_profile_isolates_recent_files_and_recovery(self):
        w = self.window
        profile = self.root / "profile"
        self.assertEqual(Path(w._workspace_settings.fileName()), profile / "settings.ini")
        self.assertEqual(w._recovery_dir, profile / "workspace-recovery")
        path = self.root / "named.nig.json"
        w.session_path = path
        self.assertTrue(w.save_workspace())
        self.assertEqual(w._recent_workspaces(), [str(path.resolve())])
        with mock.patch.dict(os.environ, {"NEUTRON_IMAGING_GUI_PROFILE": str(self.root / "other")}):
            other = LiveWorkspaceWindow(empty=True)
            try:
                self.assertEqual(other._recent_workspaces(), [])
                self.assertNotEqual(other._recovery_dir, w._recovery_dir)
                other._remember_workspace(self.root / "other.json")
            finally:
                other.dirty = False
                other.close()
        self.assertEqual(w._recent_workspaces(), [str(path.resolve())])

    def test_named_autosave_waits_for_processing_and_restores_result(self):
        from neutron_imaging_gui.workspace_model import load_session

        w = self.window
        w.add_source_paths("projections", [self.write("sample_0000.tif", 60)])
        w.add_source_paths("white", [self.write("white.tif", 100)])
        w.set_stage("Process", "Radiography")
        self.enable_reduction_save()
        w.session_path = self.root / "radio-autosave.nig.json"
        self.assertTrue(w.save_workspace())
        expected_settings = w.session_path.read_bytes()

        w.name_edit.setText("Updated radiography")
        w.name_edit.textEdited.emit(w.name_edit.text())
        w.run_radiography()
        self.assertIsNotNone(w._live_task)
        w._autosave_workspace()
        self.assertEqual(w.session_path.read_bytes(), expected_settings)
        self.wait_for_task()
        w._autosave_workspace()
        self.assertFalse(w.dirty)
        saved = load_session(w.session_path)
        self.assertEqual(saved["name"], "Updated radiography")
        self.assertEqual(saved["stages"]["Radiography"], "Review")
        cache = Path(saved["radiography_cache"])
        self.assertEqual(cache.parent.name, "saved")
        self.assertTrue(cache.is_dir())
        self.assertTrue(w.open_session_path(w.session_path))
        self.wait_for_task()
        self.assertEqual(w.stage, "Review")
        np.testing.assert_allclose(w.image_b.image, 0.6)

    def test_workspace_restores_radiography_when_tomography_checkpoint_is_missing(self):
        self.dataset()
        w = self.window
        w.set_stage("Process", "Radiography")
        self.enable_reduction_save()
        w.run_radiography()
        self.wait_for_task()
        w.session["run_dir"] = str(self.root / "missing")
        w.session_path = self.root / "mixed-missing.json"
        self.assertTrue(w.save_workspace())
        self.assertTrue(w.open_session_path(w.session_path))
        self.wait_for_task()
        self.assertIsNone(w._dataset)
        self.assertIsNotNone(w._live_result)
        np.testing.assert_allclose(w.image_b.image, 0.5)

    def test_radiography_refresh_remembers_folder_and_excludes_exported_files(self):
        w = self.window
        self.write("WhiteField.tif", 100)
        self.write("part.tif", 70)
        w.import_dataset_folder(self.root)
        self.wait_for_task()
        with mock.patch.object(QtWidgets.QFileDialog, "getExistingDirectory", return_value="") as picker:
            w.choose_dataset_folder()
            self.assertEqual(picker.call_args.args[2], str(self.root))
            w.choose_folder("projections")
            self.assertEqual(picker.call_args.args[2], str(self.root))
        w.set_stage("Process", "Radiography")
        w._set_detector_crop([1, 20, 2, 26])
        w.run_radiography()
        self.wait_for_task()
        result = w._live_result
        w.set_stage("Dataset", "Radiography")
        w.refresh_directory.click()
        self.wait_for_task()
        self.assertIs(w._live_result, result)
        new = self.write("more.tif", 60)
        white = self.write("WhiteField_0002.tif", 102)
        self.write("more_transmission.tif", 40, description='{"schema":"neutron-imaging-gui/export-v1"}')
        w.refresh_directory.click()
        self.wait_for_task()
        self.assertIn(new, w.session["sources"]["projections"])
        self.assertEqual(len(w.session["sources"]["projections"]), 2)
        self.assertIn(white, w.session["sources"]["white"])
        self.assertEqual(w._radiography_config()[0].crop, [1, 20, 2, 26])
        self.assertIsNone(w._live_result)

    def test_radiography_named_save_without_suffix_reloads_without_sources(self):
        w = self.window
        sample = self.write("input.tif", 10)
        w.add_source_paths("projections", [sample])
        w.set_stage("Process", "Radiography")
        w.run_radiography()
        self.wait_for_task()
        with mock.patch.object(QtWidgets.QFileDialog, "getSaveFileName",
                               return_value=(str(self.root / "experiment"), "")):
            self.assertTrue(w.save_workspace())
        self.assertEqual(w.session_path, self.root / "experiment.json")
        cache = Path(w.session["radiography_cache"])
        self.assertEqual(cache.parent, self.root / "experiment.results")
        self.assertTrue(w.save_workspace())
        self.assertEqual(Path(w.session["radiography_cache"]), cache)
        Path(sample).unlink()
        moved = self.root / "moved"
        moved.mkdir()
        cache.parent.rename(moved / cache.parent.name)
        target = w.session_path.rename(moved / w.session_path.name)
        with mock.patch("neutron_imaging_gui.processing.replay_reduction", side_effect=AssertionError):
            self.assertTrue(w.open_session_path(target))
            self.wait_for_task()
        np.testing.assert_array_equal(w.image_b.image, 10)

    def test_add_sample_folder_preserves_selected_sources_and_empty_import(self):
        white = self.write("WhiteField.tif", 100)
        sample = self.write("sample_0000.tif", 20)
        folder = self.root / "second"
        folder.mkdir()
        extra = folder / "sample_0001.tif"
        tifffile.imwrite(extra, np.full((48, 64), 30, np.uint16))
        self.window.add_source_paths("white", [white])
        self.window.add_source_paths("projections", [sample])
        with mock.patch.object(QtWidgets.QFileDialog, "getExistingDirectory", return_value=str(folder)):
            self.window.choose_folder("projections")
        self.wait_for_task()
        sources = {"white": [white], "dark": [], "projections": [sample, str(extra)]}
        self.assertEqual(self.window.session["sources"], sources)
        empty = self.root / "empty"
        empty.mkdir()
        self.window.import_dataset_folder(empty)
        self.wait_for_task()
        self.assertEqual(self.window.session["sources"], sources)
        self.assertIn("No TIFF", self.window.live_status.text())

    def test_cancel_window_close_keeps_operation_and_monitor_running(self):
        entered, release = threading.Event(), threading.Event()

        def operation(_progress, cancel):
            entered.set()
            release.wait(10)
            return cancel.is_set()

        completed = []
        self.window._poll_timer.start()
        self.window._start_operation("Processing", operation, completed.append)
        try:
            self.assertTrue(entered.wait(5))
            with mock.patch.object(self.window, "_confirm_discard", return_value=False):
                self.assertFalse(self.window.close())
            self.assertFalse(self.window._live_task.cancel.is_set())
            self.assertTrue(self.window._poll_timer.isActive())
        finally:
            release.set()
            self.wait_for_task()
        self.assertEqual(completed, [False])

    def test_raw_preview_export_protects_acquisition_alias(self):
        source = Path(self.write("capture.tif", 37))
        alias = self.root / "export.tif"
        alias.hardlink_to(source)
        before = source.read_bytes()
        self.window.add_source_paths("projections", [source])
        with mock.patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(alias), "")), \
             mock.patch.object(QtWidgets.QMessageBox, "critical") as error:
            self.window._export_array(np.zeros((3, 3)), "detector-preview.tif")
        self.assertIn("input acquisition", error.call_args.args[-1])
        self.assertEqual(source.read_bytes(), before)

    def test_resource_budget_menu_updates_all_modes_and_cancel_preserves_values(self):
        self.window.set_stage("Process", "Radiography")
        view = next(
            action.menu()
            for action in self.window.menuBar().actions()
            if action.text().replace("&", "") == "View"
        )
        action = next(action for action in view.actions() if action.text() == "Resource budget…")

        def edit(accept):
            dialog = self.app.activeModalWidget()
            self.assertEqual(dialog.windowTitle(), "Resource budget")
            dialog.findChild(QtWidgets.QSpinBox, "budget_cpus").setValue(2)
            dialog.findChild(QtWidgets.QSpinBox, "budget_memory").setValue(6)
            self.assertTrue(any("remaining under a 6 GiB budget" in item.text()
                                for item in dialog.findChildren(QtWidgets.QLabel)))
            dialog.findChild(QtWidgets.QSpinBox, "budget_gpus").setValue(0)
            dialog.findChild(QtWidgets.QSpinBox, "budget_prepare_gpus").setValue(1)
            dialog.accept() if accept else dialog.reject()

        QtCore.QTimer.singleShot(0, lambda: edit(False))
        original = self.window._resources()
        action.trigger()
        self.assertEqual(self.window._resources(), original)
        self.assertEqual(self.window.prepare_gpu_spin.value(), 0)
        QtCore.QTimer.singleShot(0, lambda: edit(True))
        action.trigger()
        self.assertEqual(self.window.cpu_spin.value(), 2)
        self.assertEqual(self.window.prepare_cpu_spin.value(), 2)
        self.assertEqual(self.window.prepare_memory_spin.value(), 6)
        self.assertEqual(self.window.gpu_spin.value(), 0)
        self.assertEqual(self.window.prepare_gpu_spin.value(), 1)
        self.assertEqual(self.window.session["prepare_gpus"], 1)
        self.assertEqual(self.window.session["reconstruction"]["memory_gb"], 6)

    def test_prepare_budgets_share_run_controls(self):
        self.assertEqual(self.window.prepare_target_combo.currentText(), "Local")
        self.assertEqual(self.window.prepare_gpu_spin.value(), 0)
        self.window.prepare_gpu_spin.setValue(1)
        self.assertEqual(self.window.session["prepare_gpus"], 1)
        self.assertTrue(self.window.dirty)
        self.window.session["prepare_gpus"] = 2
        self.window._load_live_options()
        self.assertEqual(self.window.prepare_gpu_spin.value(), 2)
        self.window.prepare_cpu_spin.setValue(3)
        self.assertEqual(self.window.cpu_spin.value(), 3)
        self.window.memory_spin.setValue(7)
        self.assertEqual(self.window.prepare_memory_spin.value(), 7)
        self.assertIn("Local effective budget", self.window.prepare_budget_note.text())
        self.assertTrue(
            self.window.prepare_review.dock.isAncestorOf(self.window.prepare_button)
        )
        self.assertFalse(self.window.data_inspector.isAncestorOf(self.window.prepare_button))
        self.assertTrue(self.window.prepare_review.dock.isAncestorOf(self.window.final_folder_button))
        self.assertTrue(all(control.isHidden() for control in self.window.prepare_cluster_controls))

    def test_cluster_email_is_optional_and_shared(self):
        w = self.window
        self.assertFalse(w.email_check.isChecked())
        self.assertFalse(w.email_edit.isEnabled())
        self.assertEqual(w._slurm_email_options(), {})
        with mock.patch.dict(os.environ, NIT_SLURM_EMAIL="test@example.org"):
            group = QtWidgets.QWidget()
            check, field = w._add_email_controls(QtWidgets.QFormLayout(group))
            self.assertFalse(check.isChecked())
            self.assertEqual(field.text(), "test@example.org")
        w.prepare_target_combo.setCurrentText("Cluster")
        self.assertFalse(w.prepare_email_check.isHidden())
        w.prepare_email_check.click()
        self.assertTrue(w.email_edit.isEnabled())
        w.prepare_email_edit.setText("test@example.org")
        self.assertEqual(w._slurm_email_options(), {"mail_user": "test@example.org"})
        w.email_check.click()
        self.assertFalse(w.prepare_email_edit.isEnabled())
        self.assertEqual(w._slurm_email_options(), {})
        w.prepare_target_combo.setCurrentText("Local")
        self.assertTrue(w.prepare_email_check.isHidden())
        self.assertTrue(w.prepare_email_edit.isHidden())

    def test_cluster_preparation_freezes_stage_and_opens_completed_branch(self):
        self.dataset()
        from neutron_imaging_gui.cluster_resources import parse_sinfo_output
        self.window._cluster_discovered_result(parse_sinfo_output("normal*|(null)"), None)
        self.window.prepare_target_combo.setCurrentText("Cluster")
        self.window.prepare_partition.setCurrentIndex(0)
        self.window.gpu_spin.setValue(2)
        self.window.prepare_gpu_spin.setValue(1)
        branch = self.root / "cluster-prepared"
        self.window.output_edit.setText(str(branch))
        w = self.window
        w.set_stage("Prepare", "Tomography")
        r = w.prepare_review
        r.tabs.setCurrentIndex(r.tab_index["overview"])
        self.assertFalse(w.preparation_action_group.isHidden())
        self.assertEqual(w.prepare_button.text(), "Submit all steps to cluster")
        w.processing_resources.storage.setCurrentText("RAM")
        w.processing_resources.scope.setCurrentText("Representative views")
        self.assertFalse(w.prepare_button.isEnabled())
        self.assertFalse(r.use_disk.isHidden())
        r.use_disk.click()
        self.assertTrue(w.prepare_button.isEnabled(), r.dock_status.text())
        self.assertIn("12 × 24 × 32", r.ram_estimate.text())
        r.sampling_controls[w.binning_y].setValue(1)
        r.sampling_controls[w.binning_x].setValue(1)
        self.assertIn("12 × 48 × 64", r.ram_estimate.text())
        w.prepare_cpu_spin.setValue(24)
        self.assertIn("24 CPUs", r.ram_estimate.text())
        r.use_ram.click()
        self.assertEqual(w.prepare_memory_spin.value(), r.suggested_ram)
        w.prepare_memory_spin.setValue(64)
        records = []

        def submit(recipe_path, run_dir, resources, **kwargs):
            record = {
                "kind": "slurm",
                "status": "submitted",
                "recipe_path": str(recipe_path),
                "run_dir": str(run_dir),
                "job_id": "prepare-test",
                "resources": resources,
                "until": kwargs.get("until"),
            }
            records.append(record)
            return record

        with mock.patch(
            "neutron_imaging_tools.execution.submit_slurm", side_effect=submit
        ) as launch:
            w.prepare_email_check.setChecked(True)
            w.prepare_email_edit.setText("invalid")
            w.prepare_button.click()
            launch.assert_not_called()
            self.assertIn("email address", w.live_status.text())
            w.prepare_email_edit.setText("test@example.org")
            w.prepare_button.click()
            self.wait_for_task()
            self.assertEqual(launch.call_args.kwargs["mail_user"], "test@example.org")
            self.assertEqual(launch.call_args.args[2]["partition"], "normal")
            self.assertEqual(launch.call_args.args[2]["cpus"], 24)
            self.assertEqual(launch.call_args.args[2]["memory_gb"], 64)
            frozen = json.loads(Path(launch.call_args.args[0]).read_text())
            self.assertEqual(frozen["loading"]["binning"], [1, 1])
            self.assertEqual(launch.call_args.kwargs["until"], "prepare")
            self.assertEqual(launch.call_args.args[2]["gpus"], 1)
            self.assertEqual(self.window.jobs[-1]["stage"], "prepare")
            self.assertEqual(self.window.preparation_action_state()["state"], "queued")
            self.window.prepare_real_dataset()
            self.assertEqual(launch.call_count, 1)
            record = records[0]
            self.window.jobs[-1]["status"] = "canceled"
            self.window.job_table.selectRow(len(self.window.jobs) - 1)
            self.window.prepare_gpu_spin.setValue(0)
            w.email_check.setChecked(False)
            self.window.resume_demo_job()
            self.wait_for_task()
            self.assertEqual(launch.call_args.args[2]["gpus"], 1)
            self.assertTrue(launch.call_args.kwargs["resume"])
            self.assertNotIn("mail_user", launch.call_args.kwargs)
            self.assertEqual(launch.call_args.kwargs["until"], "prepare")
        record = records[-1]
        with mock.patch.object(self.window, "open_checkpoint") as opened:
            self.window._poll_finished(
                [
                    (
                        record["recipe_path"],
                        record["run_dir"],
                        record["job_id"],
                        {"state": "COMPLETED"},
                    )
                ],
                None,
            )
        opened.assert_called_once_with(str(branch), preserve_settings=True)
        self.window.projection_stride.setValue(2)
        self.window._real_run_dir = str(branch)
        with mock.patch.object(self.window, "open_checkpoint") as opened:
            self.window._poll_finished(
                [
                    (
                        record["recipe_path"],
                        record["run_dir"],
                        record["job_id"],
                        {"state": "COMPLETED"},
                    )
                ],
                None,
            )
        opened.assert_not_called()  # Completion must not overwrite a newly edited selection.

    def test_cluster_backend_remains_available_without_a_local_gpu(self):
        self.window.session["demo"] = False
        self.window._capabilities = {
            "backends": {"leap": {"available": True, "local_available": False, "methods": ["FBP"]}}
        }
        self.window.target_combo.setCurrentText("Cluster")
        self.window._apply_capabilities()
        index = self.window.backend_combo.findText("LEAP")
        self.assertTrue(self.window.backend_combo.model().item(index).isEnabled())
        index = self.window.trial_backend.findText("LEAP")
        self.assertFalse(self.window.trial_backend.model().item(index).isEnabled())
        self.window.target_combo.setCurrentText("Local")
        index = self.window.backend_combo.findText("LEAP")
        self.assertFalse(self.window.backend_combo.model().item(index).isEnabled())
        self.window._capabilities["backends"]["leap"]["available"] = False
        self.window.target_combo.setCurrentText("Cluster")
        self.assertTrue(self.window.backend_combo.model().item(index).isEnabled())
        self.assertFalse(self.window.trial_backend.model().item(index).isEnabled())

    def test_radiography_denoise_controls_roundtrip_and_unavailable_method(self):
        window = self.window
        window.set_stage("Process", "Radiography")
        window.radiography_denoise_sigma_mode.setCurrentText("Manual")
        window.radiography_denoise_sigma.setValue(1.25)
        window.radiography_denoise_strength.setValue(1.5)
        saved = dict(window.session["pipeline"]["radiography_denoise"])
        window.radiography_denoise_sigma.setValue(0.1)
        window.session["pipeline"]["radiography_denoise"] = saved
        window._load_live_options()
        method, params = window._radiography_denoise_settings({})
        self.assertEqual(method, "none")
        self.assertIsNone(params)
        self.assertEqual(window.radiography_denoise_sigma.value(), 1.25)
        self.assertEqual(window.radiography_denoise_strength.value(), 1.5)
        index = window.radiography_denoise_method.findData("bm3d_gpu")
        window.radiography_denoise_method.model().item(index).setEnabled(False)
        window.radiography_denoise_method.setCurrentIndex(index)
        with self.assertRaisesRegex(ValueError, "unavailable"):
            window._radiography_denoise_settings({})

    def test_radiography_exports_prefer_import_folder_and_keep_figure_style(self):
        from neutron_imaging_gui.export_dialogs import CurrentImageExportDialog, BatchExportDialog
        from neutron_imaging_gui.workspace_model import load_session

        w = self.window
        w.add_source_paths("white", [self.write("white.tif", 100)])
        w.add_source_paths("projections", [self.write("a.tif", 70), self.write("b.tif", 90)])
        w.set_stage("Process", "Radiography")
        w.run_radiography()
        self.wait_for_task()
        w.session_path = self.root / "workspace" / "session.json"
        w.session_path.parent.mkdir()
        w.set_stage("Export", "Radiography")
        w.product_combo.setCurrentText("Transmission")

        def save(dialog):
            dialog.colormap_combo.setCurrentIndex(dialog.colormap_combo.findData("magma"))
            dialog.dpi_spin.setValue(95)
            return QtWidgets.QDialog.Accepted

        w.review_tabs.setCurrentIndex(1)
        with mock.patch.object(CurrentImageExportDialog, "exec_", save):
            w.review_tabs.figures.click()
        for name in ("a", "b"):
            self.assertTrue((self.root / f"{name}_transmission.png").exists())
        self.assertTrue(w.save_workspace())
        self.assertEqual(load_session(w.session_path)["display"]["radiography_figure"]["cmap"], "magma")
        with mock.patch.object(BatchExportDialog, "exec", lambda dialog: QtWidgets.QDialog.Accepted):
            w.export_radiography()
            self.wait_for_task()
        self.assertTrue((self.root / "transmission" / "b_transmission.tif").exists(), w.live_status.text())
        self.assertFalse((self.root / "neutron_imaging_export").exists())

    def test_radiography_export_denoised_categories_require_products(self):
        from neutron_imaging_gui.export_dialogs import BatchExportDialog
        for available in (False, True):
            dialog = BatchExportDialog(initial_directory=self.root, has_denoised=available,
                                       parent=self.window)
            for category in ("denoised_transmission", "denoising_difference"):
                self.assertEqual(dialog.category_checks[category].isEnabled(), available)
                self.assertEqual(category in dialog.options().categories, available)
            dialog.deleteLater()

    def test_radiography_denoise_display_keeps_original_and_difference(self):
        from types import SimpleNamespace
        original = np.full((12, 16), 0.5, dtype=np.float32)
        denoised = np.full((12, 16), 0.45, dtype=np.float32)
        product = SimpleNamespace(name="sample", combined=original * 100,
                                  transmission=original, denoised_transmission=denoised,
                                  attenuation=-np.log(denoised))
        self.window._live_result = SimpleNamespace(products={"sample": product},
                                                   white=original * 200, dark=None,
                                                   dark_correction_applied=False)
        self.window.set_stage("Review", "Radiography")
        self.window._update_real_product_choices()
        self.window.compare_check.setChecked(True)
        self.window.product_combo.setCurrentText("Denoised transmission")
        viewer = self.window.radiography_viewer
        self.assertFalse(viewer.controls.isHidden())
        self.assertEqual(viewer.levels.percentiles, (1, 99))
        np.testing.assert_array_equal(self.window.image_a.image, original)
        np.testing.assert_array_equal(self.window.image_b.image, denoised)
        np.testing.assert_allclose(self.window.image_a.image_item.getLevels(),
                                   self.window.image_b.image_item.getLevels())
        right_view = self.window.image_b.view_box
        left_view = self.window.image_a.view_box
        right_view.setRange(xRange=(2, 8), yRange=(1, 7), padding=0)
        self.assertEqual(left_view.targetRect(), right_view.targetRect())
        self.window.product_combo.setCurrentText("Denoising difference")
        np.testing.assert_allclose(self.window.image_b.image, denoised - original)
        low, high = self.window.image_b.image_item.getLevels()
        self.assertAlmostEqual(low, -high)
        self.assertNotEqual(tuple(self.window.image_a.image_item.getLevels()), (low, high))
        viewer.levels.set_limits(-0.2, 0.1)
        np.testing.assert_allclose(self.window.image_b.image_item.getLevels(), [-0.2, 0.1])
        viewer.controls.reset_button.click()
        self.assertFalse(viewer.controls.raw_toggle.isChecked())
        self.window.product_combo.setCurrentText("Transmission")
        np.testing.assert_array_equal(self.window.image_b.image, original)

    def test_radiography_denoise_worker_receives_parameters_and_checkpoint(self):
        self.window.add_source_paths("white", [self.write("white.tif", 100)])
        self.window.add_source_paths("projections", [self.write("sample_0000.tif", 50)])
        self.window.set_stage("Process", "Radiography")
        self.enable_reduction_save()
        index = self.window.radiography_denoise_method.findData("tv")
        self.assertTrue(self.window.radiography_denoise_method.model().item(index).isEnabled())
        self.window.radiography_denoise_method.setCurrentIndex(index)
        self.window.radiography_denoise_sigma_mode.setCurrentText("Manual")
        self.window.radiography_denoise_sigma.setValue(0.02)
        self.window.radiography_denoise_strength.setValue(1.5)
        self.window.method_parameters.setPlainText('{"denoise_params": {"max_num_iter": 7}}')
        self.window.run_radiography()
        self.wait_for_task()
        result = self.window._live_result
        self.assertIsNotNone(result, self.window.live_status.text())
        self.assertEqual(result.config.denoise_method, "tv")
        self.assertEqual(result.config.denoise_params,
                         {"sigma": 0.02, "strength": 1.5, "max_num_iter": 7})
        product = next(iter(result.products.values()))
        np.testing.assert_allclose(product.transmission, 0.5)
        self.assertIsNotNone(product.denoised_transmission)
        self.assertIsNotNone(product.denoising_diagnostics)
        cache = self.window.session["radiography_cache"]
        self.window.session["pipeline"].pop("radiography_denoise")
        self.window._restore_radiography_cache()
        self.wait_for_task()
        self.assertEqual(self.window.radiography_denoise_method.currentData(), "tv")
        self.assertEqual(self.window.radiography_denoise_sigma.value(), 0.02)
        self.assertEqual(self.window.session["radiography_cache"], cache)

    def test_radiography_analysis_uses_selected_panes_after_processing(self):

        w = self.window
        left = self.write("left_0000.tif", 25)
        right = self.write("right_0000.tif", 50)
        w.add_source_paths("white", [self.write("white.tif", 100)])
        w.add_source_paths("projections", [left, right])
        w.set_stage("Process", "Radiography")
        w.session["pipeline"]["radiography_crop"] = [3, 31, 5, 43]
        w.run_radiography()
        self.wait_for_task()
        self.assertEqual(w.stage, "Review")
        w.compare_check.setChecked(True)
        w.left_group_combo.setCurrentText("left")
        w.left_product_combo.setCurrentText("Merged counts")
        w.right_group_combo.setCurrentText("right")
        w.product_combo.setCurrentText("Transmission")
        w.pixel_spin.setValue(0.2)
        w.radiography_viewer.levels.set_gamma(1.8)

        from neutron_imaging_gui.radiography_analysis import ReviewExport

        def export(exporter, **kwargs):
            self.assertEqual(exporter.source.spacing_mm, (0.2, 0.2))
            self.assertEqual(exporter.display["gamma"], 1.8)
            self.assertEqual(exporter.bounds, tuple(w.review_analysis.regions[0]))
            name = "left" if exporter.source.pane == "A" else "right"
            exporter._write_export(self.root / f"{name}.tif", "image")

        w.review_tabs.setCurrentIndex(1)
        with mock.patch.object(ReviewExport, "_export", new=export):
            w.review_tabs.data.click()
            w.review_tabs.pane.setCurrentIndex(1)
            w.review_tabs.data.click()
        for pane, path, array_value in (("left", left, 25), ("right", right, 0.5)):
            with tifffile.TiffFile(self.root / f"{pane}.tif") as saved:
                np.testing.assert_allclose(saved.asarray(), array_value)
                metadata = json.loads(saved.pages[0].description)
            self.assertEqual(metadata["native_pixel_origin_xy"], [5, 3])
            self.assertEqual(metadata["source_inputs"]["sample"][0]["path"], path)

    def set_inline_roi(self, x, y, width, height):
        panel = self.select_radiography_step("dose")
        if panel.dose.grid is None:
            panel.preview_step.click()
            self.wait_for_task()
        panel.dose._place(x, y, x+width, y+height)
        panel.dose.commit()
        panel.preview_step.click()
        self.wait_for_task()

    def test_radiography_group_dose_override_roundtrip(self):
        from neutron_imaging_gui.radiography_settings import encode_settings, load_settings

        w = self.window
        w.add_source_paths("white", [self.write("white.tif", 100)])
        image = np.full((48, 64), 50, np.float32)
        image[10:25, 10:25] = 100
        tifffile.imwrite(self.root / "b.tif", image)
        w.add_source_paths("projections", [self.write("a.tif", 75), self.root / "b.tif"])
        w.set_stage("Process", "Radiography")
        self.set_inline_roi(57, 41, 4, 4)
        panel = w.radiography_process
        self.assertEqual(panel.canvases[0].roi_bounds(), (57, 41, 4, 4))
        panel.slider.setValue(1)
        panel.preview_step.click()
        self.wait_for_task()
        self.assertEqual(panel.canvases[0].roi_bounds(), (57, 41, 4, 4))
        panel.dose.individual.setChecked(True)
        self.set_inline_roi(12, 13, 5, 5)
        path = self.root / "settings.json"
        path.write_text(encode_settings(w._radiography_settings_snapshot()))
        saved = load_settings(path)
        self.assertEqual(saved["pipeline"]["radiography_dose_rois"], {"b": [12, 13, 5, 5]})
        self.assertEqual(saved["dose_roi"], [57, 41, 4, 4])
        panel.dose.reset.click()
        self.assertEqual(panel.canvases[0].roi_bounds(), (57, 41, 4, 4))
        w._use_radiography_settings({"settings": saved})
        w.run_radiography()
        self.wait_for_task()
        products = w._live_result.products
        self.assertAlmostEqual(products["a"].dose_scale, .75)
        self.assertAlmostEqual(products["b"].dose_scale, 1.)
        self.assertEqual(products["b"].normalization_diagnostics["dose_roi_used_native"], [12, 13, 5, 5])

    def test_radiography_dose_roi_previews_normalized_sample_groups_before_reduction(self):
        self.window.add_source_paths("white", [self.write("white.tif", 100)])
        frames = []
        for index in range(3):
            image = np.full((48, 64), 100, dtype=np.float32)
            image[:8, :8] = 200
            path = self.root / f"sample_{index:04d}.tif"
            tifffile.imwrite(path, image, extratags=[(65070, "s", 0, "ReactorPower:5.4", False)])
            frames.append(str(path))
        tifffile.imwrite(self.root / "other.tif", image * 0.75)
        frames.append(str(self.root / "other.tif"))
        self.window.add_source_paths("projections", frames)
        self.window.set_stage("Process", "Radiography")
        self.window.binning_x.setValue(4)
        self.window.binning_y.setValue(4)
        self.window.crop_edit.setText("8:40,8:56")
        self.window.projection_stride.setValue(2)
        self.window.max_projections.setValue(1)
        self.assertTrue(self.window.dose_check.isEnabled())
        self.window.radiography_denoise_method.setCurrentIndex(
            self.window.radiography_denoise_method.findData("tv")
        )
        self.window.dose_check.setChecked(True)
        self.assertFalse(self.window.reduce_button.isEnabled())
        self.window.run_radiography()
        self.assertIsNone(self.window._live_task)
        self.assertIn("Set open-beam ROI", self.window.live_status.text())
        panel = self.select_radiography_step("dose")
        panel.preview_step.click()
        self.wait_for_task()
        self.assertEqual(panel.slider.maximum(), 1)
        self.assertIsNone(self.window.session["display"].get("roi"))
        self.assertEqual(panel.canvases[0].image.shape, (48, 64))
        panel.dose._place(1, 1, 5, 5)
        panel.dose.commit()
        self.assertFalse(panel.timer.isActive())
        self.assertIsNone(self.window._live_task)
        self.assertIsNone(panel.dose.trend)
        panel.preview_step.click()
        self.wait_for_task()
        self.assertIsNone(panel.dose.trend)
        self.assertIn(("other", "sample", "dose"), self.window._radiography_step_state)
        self.assertNotIn(("sample", "sample", "dose"), self.window._radiography_step_state)
        panel.process_step.click()
        self.wait_for_task()
        self.assertEqual(panel.selected_stage(), "dose")
        trend = panel.dose.trend
        np.testing.assert_allclose(trend.before, [1.5, 2])
        np.testing.assert_allclose(trend.after, [1, 1])
        check, curve = panel.dose.chart.choices["ReactorPower"]
        check.setChecked(True)
        self.assertTrue(curve.isVisible())
        np.testing.assert_allclose(curve.getData()[1], [np.nan, 5.4])
        self.assertIn("median 1.5", panel.dose.statistics.text())
        with mock.patch.object(self.window, "_apply_live_state", side_effect=AssertionError("page refresh")):
            panel.next_sample.click()
            panel.timer.timeout.emit()
            self.wait_for_task()
        self.assertIs(panel.dose.trend, trend)
        self.assertTrue(panel.canvases[0].roi.isVisible())
        self.assertEqual(panel.dose.chart.marker.value(), 2)
        self.assertEqual(panel.sample.currentText(), "sample")
        self.assertIn("median 2", panel.dose.statistics.text())
        self.assertEqual(panel.canvases[0].roi_bounds(), (1, 1, 4, 4))
        self.assertEqual(self.window._dose_roi_frame, "native")
        self.assertTrue(self.window.reduce_button.isEnabled())
        self.assertFalse(self.window.jobs_toggle.isChecked())
        self.window.run_radiography()
        self.wait_for_task()
        result = self.window._live_result
        self.assertIsNotNone(result, self.window.live_status.text())
        product = next(iter(result.products.values()))
        self.assertIsNone(self.window._dose_roi_preview)
        self.assertIsNone(self.window._dose_roi_recipe)
        np.testing.assert_array_equal(self.window.image_b.image, product.transmission)
        self.window.product_combo.setCurrentText("Denoised transmission")
        np.testing.assert_array_equal(self.window.image_b.image, product.denoised_transmission)
        self.window.product_combo.setCurrentText("Transmission")
        np.testing.assert_array_equal(self.window.image_b.image, product.transmission)
        self.assertAlmostEqual(result.products["other"].dose_scale, 1.5)
        self.assertAlmostEqual(result.products["sample"].dose_scale, 2)
        np.testing.assert_allclose(product.transmission[10:, 10:], 0.5)
        self.assertEqual(self.window.session["display"]["roi"], [1, 1, 4, 4])
        self.assertEqual(self.window._dose_roi_frame, "native")

    def test_radiography_crop_reduction_keeps_native_dose_roi(self):
        white = self.write("white.tif", 100)
        sample = self.write("sample_0000.tif", 50)
        self.window.add_source_paths("white", [white])
        self.window.add_source_paths("projections", [sample])
        self.window.set_stage("Process", "Radiography")
        self.window._set_detector_crop([2, 10, 3, 12])
        self.set_inline_roi(1, 1, 2, 2)
        np.testing.assert_array_equal(self.window.radiography_process.canvases[0].image, np.full((8, 9), 0.5))
        self.assertTrue(self.window.dose_check.isChecked())
        self.window.run_radiography()
        self.wait_for_task()
        result = self.window._live_result
        self.assertIsNotNone(result, self.window.live_status.text())
        self.assertEqual(tuple(result.config.crop), (2, 10, 3, 12))
        from neutron_imaging_gui.workspace_model import load_session
        self.window.session_path = self.root / "crop-session.json"
        self.assertTrue(self.window.save_workspace())
        saved = load_session(self.window.session_path)
        self.assertEqual(saved["pipeline"]["radiography_crop"], [2, 10, 3, 12])
        self.assertEqual(result.config.dose_roi, (4, 3, 2, 2))
        self.assertEqual(self.window.image_b.image.shape, (8, 9))
        self.assertFalse(self.window.compare_check.isChecked())
        self.window._roi_changed((5, 4, 3, 3))
        self.assertEqual(self.window.session["display"]["roi"], [4, 3, 2, 2])

    def test_radiography_stages_crop_and_independent_viewers(self):
        from types import SimpleNamespace
        self.window.add_source_paths("white", [self.write("white.tif", 100)])
        self.window.set_stage("Process", "Radiography")
        self.window._set_detector_crop([2, 10, 3, 12])
        self.assertEqual(self.window.session["pipeline"]["radiography_crop"], [2, 10, 3, 12])
        self.assertEqual(self.window.crop_edit.text(), "")
        self.assertEqual(self.window.radiography_process.tabs.tabText(0), "Overview")
        self.assertFalse(self.window.reduce_button.isHidden())
        self.select_radiography_step("crop")
        self.assertFalse(self.window.radio_crop_group.isHidden())
        self.assertTrue(self.window.reduce_button.isHidden())
        self.assertTrue(self.window._radio_display_group.isHidden())
        self.assertIs(self.window.views.currentWidget(), self.window.radiography_process.page)
        for _ in range(3):
            self.window._apply_live_state()
            layout = self.window.image_inspector.layout()
            self.assertLess(layout.indexOf(self.window.radio_crop_group), layout.indexOf(self.window._radio_reference_group))
            self.assertIs(self.window.reduce_button.parentWidget(),
                          self.window.stage_docks.radiography_pages["Process"])
        self.assertTrue(self.window.radiography_denoise_group.title().endswith(" · off"))
        self.select_radiography_step("denoise")
        self.assertTrue(self.window.radiography_denoise_sigma_mode.isHidden())
        index = self.window.radiography_denoise_method.findData("tv")
        self.window.radiography_denoise_method.setCurrentIndex(index)
        self.assertFalse(self.window.radiography_denoise_sigma_mode.isHidden())
        self.assertEqual(self.window.stage, "Process")
        self.select_radiography_step("merge")
        self.assertFalse(self.window.reference_combo.isHidden())
        self.select_radiography_step("dose")
        self.assertFalse(self.window.dose_check.isHidden())
        self.assertEqual([self.window.stage_bar.tabText(i) for i in range(self.window.stage_bar.count())],
                         ["Dataset", "Process", "Review"])
        self.window.set_stage("Export", "Radiography")
        self.assertEqual(self.window.stage, "Review")
        self.assertTrue(self.window.radio_crop_group.isHidden())
        self.assertFalse(self.window.reduce_button.isVisibleTo(self.window))
        self.assertTrue(self.window.review_tabs.isHidden())
        a = np.full((8, 9), 0.5, dtype=np.float32)
        b = np.full((8, 9), 0.25, dtype=np.float32)
        def product(name, array):
            return SimpleNamespace(name=name, transmission=array, combined=array * 100,
                                   attenuation=-np.log(array), denoised_transmission=None)
        self.window._live_result = SimpleNamespace(products={"a": product("a", a), "b": product("b", b)},
            white=a * 200, dark=None, dark_correction_applied=False,
            config=SimpleNamespace(crop=(2, 10, 3, 12)))
        self.window.set_stage("Review", "Radiography")
        self.window.compare_check.setChecked(True)
        self.window.resize(1400, 900)
        self.window.show()
        self.app.processEvents()
        self.assertFalse(self.window.left_selector_panel.isHidden())
        self.assertTrue(self.window.radio_result_note.isHidden())
        self.window.left_product_combo.setCurrentText("Merged counts")
        self.window.right_group_combo.setCurrentText("b")
        self.window.product_combo.setCurrentText("Attenuation")
        np.testing.assert_array_equal(self.window.image_a.image, a * 100)
        np.testing.assert_array_equal(self.window.image_b.image, -np.log(b))
        self.window._roi_changed((1, 1, 2, 2))
        self.assertEqual(self.window.session["display"]["roi"], [4, 3, 2, 2])
        self.window._set_detector_crop([0, 4, 0, 4])
        self.assertFalse(self.window.radio_result_note.isHidden())
        self.window._roi_changed((1, 1, 2, 2))
        self.assertEqual(self.window.session["display"]["roi"], [4, 3, 2, 2])

    def test_review_keeps_measurements_and_export_beside_the_image(self):
        w = self.window
        w.set_stage("Review", "Radiography")
        w.resize(1280, 900)
        w.show()
        self.app.processEvents()
        self.assertIs(w.right_selector_panel.parentWidget(), w.image_b)
        self.assertIs(w.left_selector_panel.parentWidget(), w.image_a)
        self.assertLessEqual(w.right_selector_panel.height(), 40)
        self.assertTrue(w.right_group_combo.isHidden())
        w.add_source_paths("white", [self.write("white.tif", 100)])
        w.add_source_paths("projections", [self.write("sample.tif", 70)])
        w.set_stage("Process", "Radiography")
        w.run_radiography()
        self.wait_for_task()
        panel = w.review_analysis
        panel.toggle.setChecked(True)
        panel.axis.setCurrentIndex(2)
        QtCore.QThreadPool.globalInstance().waitForDone(3000)
        self.app.processEvents()
        self.assertTrue(w.image_charts.isHidden())
        self.assertTrue(w.roi_check.isHidden())
        self.assertTrue(w.inspector.isAncestorOf(panel))
        self.assertTrue(panel.plot.isVisible())
        self.assertTrue(panel.stat.isHidden())
        self.assertEqual(panel.mode, "Histogram")
        self.assertEqual(panel.rows[0]["plane"], "Image")
        self.assertEqual(sum(panel.traces[0][1]), panel.rows[0]["valid"])
        w.review_tabs.setCurrentIndex(1)
        self.assertTrue(w.radiography_export_button.isVisible())
        self.assertTrue(w.review_tabs.results.isEnabled())
        self.assertTrue(panel.boxes[1][0].isVisible())
        for suffix in ("csv", "png"):
            path = self.root / f"histogram.{suffix}"
            with mock.patch.object(QtWidgets.QFileDialog, "getSaveFileName",
                                   return_value=(str(path), "")):
                w.review_tabs.results.click()
            self.assertTrue(path.stat().st_size, w.review_tabs.status.text())
        self.assertIn("count", (self.root / "histogram.csv").read_text())
        w.review_tabs.setCurrentIndex(0)
        panel.full.click()
        self.assertEqual(panel.regions[0], [0, 0, 64, 48])
        panel.axis.setCurrentIndex(1)
        QtCore.QThreadPool.globalInstance().waitForDone(3000)
        self.app.processEvents()
        self.assertEqual(len(panel.traces[0][1]), 48)
        panel.toggle.setChecked(False)
        self.assertFalse(panel.boxes[1][0].isVisible())
        self.assertFalse(w.review_tabs.results.isEnabled())

    def test_counts_only_workspace_detects_white_fields_and_reviews_actual_products(self):
        from neutron_imaging_gui.export_dialogs import BatchExportDialog

        w = self.window
        samples = [self.write("first.tif", 10), self.write("repeat.tif", 14)]
        w.add_source_paths("projections", samples)
        w.set_stage("Process", "Radiography")
        self.assertTrue(w.reduce_button.isEnabled())
        self.assertFalse(w.normalized_filter_group.isEnabled())
        w.radio_output_combo.setCurrentText("Normalized transmission")
        self.assertFalse(w.reduce_button.isEnabled())
        w.add_source_paths("white", [self.write("white.tif", 20)])
        w.set_stage("Process", "Radiography")
        self.assertTrue(w.reduce_button.isEnabled())
        w.radio_output_combo.setCurrentText("Merged counts only")
        w.radio_grouping.setCurrentIndex(w.radio_grouping.findData("all"))
        self.assertIn("1 sample group", w.radio_group_summary.text())
        self.assertFalse(w.dose_check.isEnabled())
        w.reference_combo.setCurrentText("Mean")
        w.reduce_button.click()
        self.wait_for_task()
        self.assertEqual(w.stage, "Review", w.live_status.text())
        self.assertEqual(w.product_combo.count(), 1)
        self.assertEqual(w.product_combo.currentText(), "Merged counts")
        np.testing.assert_array_equal(w.image_b.image, 12)
        dialog = BatchExportDialog(result=w._live_result, initial_directory=self.root, parent=w)
        self.assertEqual(dialog.options().categories, ("combined",))
        dialog.close()

    def test_project_reopens_lossless_result_without_replaying_changed_inputs(self):
        w = self.window
        w.add_source_paths("projections", [self.write("part.tif", 12)])
        w.set_stage("Process", "Radiography")
        w.outlier_check.setChecked(False)
        self.assertFalse(w.radio_save_checkpoint.isChecked())
        w.run_radiography()
        self.wait_for_task()
        self.assertFalse((self.root / "run" / "reductions").exists())
        self.assertFalse(w.jobs_toggle.isChecked())
        w.set_stage("Process", "Radiography")
        self.enable_reduction_save()
        w.run_radiography()
        self.wait_for_task()
        old_cache = Path(w.session["radiography_cache"])
        self.assertEqual(old_cache, self.root / "run" / "reductions" / "latest")
        w.set_stage("Process", "Radiography")
        w.radio_save_checkpoint.setChecked(False)
        with mock.patch("neutron_imaging_gui.processing.save_latest_reduction") as save:
            w.run_radiography()
            self.wait_for_task()
            save.assert_not_called()
        self.assertTrue(old_cache.is_dir())
        self.assertNotIn("radiography_cache", w.session)
        np.testing.assert_array_equal(w.image_b.image, 12)
        w.session_path = self.root / "memory-only.json"
        self.assertTrue(w.save_workspace())
        self.assertTrue(w.open_session_path(w.session_path))
        self.wait_for_task()
        self.assertFalse(w.radio_save_checkpoint.isChecked())
        self.assertIn("radiography_replay", w.session)
        self.assertIsNotNone(w._live_result, w.live_status.text())
        self.assertEqual(w.stage, "Review")
        np.testing.assert_array_equal(w.image_b.image, 12)
        legacy = json.loads(w.session_path.read_text())
        legacy.pop("radiography_cache")
        legacy_path = self.root / "legacy.nig.json"
        legacy_path.write_text(json.dumps(legacy))
        self.assertTrue(w.open_session_path(legacy_path))
        self.wait_for_task()
        np.testing.assert_array_equal(w.image_b.image, 12)
        self.write("part.tif", 44)
        self.assertTrue(w.open_session_path(self.root / "memory-only.json"))
        self.wait_for_task()
        self.assertIsNotNone(w._live_result)
        np.testing.assert_array_equal(w.image_b.image, 12)
        self.assertTrue(Path(w.session["radiography_cache"]).is_dir())

    def test_radiography_runs_without_dark_and_displays_groups(self):
        white = self.write("white.tif", 100)
        samples = [self.write("sample_a_0000.tif", 50), self.write("sample_b_0000.tif", 25)]
        self.window.add_source_paths("white", [white])
        self.window.add_source_paths("projections", samples)
        w = self.window
        w.set_stage("Dataset", "Radiography")
        docks = w.stage_docks.radiography_continue
        docks["Dataset"].click()
        self.assertEqual(w.stage, "Process")
        self.assertFalse(docks["Process"].isEnabled())
        self.assertTrue(self.window.dose_check.isEnabled())
        self.assertEqual(self.window.product_combo.currentText(), "Raw detector image")
        self.assertEqual(self.window.reference_combo.currentText(), "MAD adaptive")
        self.assertTrue(self.window.reduce_button.isEnabled())
        self.assertFalse(self.window.prepare_button.isEnabled())
        self.window.run_radiography()
        self.wait_for_task()
        self.assertIsNotNone(self.window._live_result, self.window.live_status.text())
        self.assertFalse(self.window.compare_check.isChecked())
        # Detected default: 85 % of the mocked 8 GiB allocation (ceil to GiB below).
        self.assertEqual(self.window._live_result.config.max_memory_mb, int(8 * 0.85) * 1024)
        self.assertEqual(self.window._live_result.config.process_count, 4)
        self.assertTrue(self.window.dose_check.isEnabled())
        self.assertTrue(self.window.dose_check.isEnabled())
        self.assertFalse(self.window._live_result.dark_correction_applied)
        docks["Process"].click()
        self.assertEqual(w.stage, "Review")
        self.assertEqual(self.window.frame_slider.maximum(), 1)
        np.testing.assert_allclose(self.window.image_b.image, 0.5)
        self.assertEqual(w.image_frame_row.indexOf(w.previous_frame_button) + 1,
                         w.image_frame_row.indexOf(w.next_frame_button))
        w.next_frame_button.click()
        np.testing.assert_allclose(w.image_b.image, 0.25)
        w.previous_frame_button.click()
        np.testing.assert_allclose(w.image_b.image, 0.5)
        w.next_frame_button.click()
        np.testing.assert_allclose(self.window.image_b.image, 0.25)
        self.assertEqual(self.window.product_combo.findText("Dark field"), -1)
        self.window.product_combo.setCurrentText("Attenuation")
        np.testing.assert_allclose(self.window.image_b.image, -np.log(0.25))
        self.window.product_combo.setCurrentText("White field")
        np.testing.assert_allclose(self.window.image_b.image, 100)
        w.review_tabs.setCurrentIndex(1)
        self.assertFalse(w.review_tabs.figures.isEnabled())
        self.assertEqual(w.stage, "Review")
        root = w.project_tree.topLevelItem(0)
        sources, products = (root.child(i) for i in range(2))
        w.project_tree.itemClicked.emit(sources.child(1), 0)
        token = w._load_token
        w.project_tree.itemClicked.emit(sources.child(2), 0)
        self.assertGreater(w._load_token, token)
        w._preview_loaded(token, white, np.ones((48, 64)), "Late preview")
        self.assertIsNone(w.data_canvas.image)
        w.project_tree.itemActivated.emit(products.child(1), 0)
        self.assertEqual(w.stage, "Review")
        self.assertEqual(w.frame_slider.maximum(), 1)
        self.assertEqual(w.right_group_combo.currentIndex(), 1)
        self.assertEqual(w.product_combo.currentText(), "Transmission")
        np.testing.assert_allclose(w.image_b.image, 0.25)

    def place_roi(self, roi, *, frames=(), accept=True):
        """Scrub the inline dose editor and apply or discard the rectangle."""
        seen = {}

        def run(dialog):
            seen["dialog"] = dialog
            seen["first"] = dialog.canvas.image.copy()
            seen["title"] = dialog.canvas.title_label.text()
            for key, value in zip(("x", "y", "w", "h"), roi):
                dialog.fields[key].setValue(value)
            for index in frames:
                dialog.frames.setValue(index)
                deadline = time.monotonic() + 20
                while dialog._current["index"] != index and time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(0.005)
            seen["medians"] = dict(dialog._medians)
            seen["status"] = dialog.status.text()
            seen["count"] = dialog.frames.maximum() + 1
            seen["last"] = dialog.canvas.image.copy()
            seen["last_title"] = dialog.canvas.title_label.text()
            return QtWidgets.QDialog.Accepted if accept else QtWidgets.QDialog.Rejected

        self.window._edit_dose_roi()
        self.wait_for_task()
        editor = self.window.prepare_review.dose_editor
        self.assertIsNotNone(editor, self.window.live_status.text())
        self.assertIs(self.window.prepare_review.stack.currentWidget(), editor)
        run(editor)
        (editor.accepted if accept else editor.rejected).emit()
        return seen

    def test_inline_dose_roi_uses_pre_dose_transmission_and_scrubs_projections(self):
        self.dataset()
        w = self.window
        review = w.prepare_review
        w.set_stage("Prepare", "Tomography")
        review.tabs.setCurrentIndex(review.tab_index["dose"])
        seen = self.place_roi((2, 3, 4, 5), frames=(0, 5, 11))
        # Placed on normalized transmission (0.5), not raw counts (60).
        np.testing.assert_allclose(seen["first"], 0.5)
        self.assertIn("pre-dose transmission", seen["title"])
        self.assertGreaterEqual(set(seen["medians"]), {0, 5, 11})
        self.assertIn("median 0.5000", seen["status"])
        self.assertIs(w.views.currentWidget(), w.preprocess_page)  # No page swap.
        self.assertTrue(w.tomography_dose_check.isChecked())
        self.assertEqual(w._recipe()["preparation"]["dose_roi"], [3, 8, 2, 6])
        self.assertIn("4 × 5 prepared px", w.dose_roi_summary.text())
        review.check_button.click()
        self.wait_for_task()
        self.assertIsNotNone(review.frames.images[1].image, w.live_status.text())
        self.assertEqual(review.frames.images[0].image.shape, (24, 32))
        for box in review.frames.dose_boxes:
            self.assertTrue(box.isVisible())
            self.assertEqual(box.rect().getRect(), (2, 3, 4, 5))
        # Cancel leaves the ROI unchanged.
        self.place_roi((0, 0, 3, 3), accept=False)
        self.assertEqual(w._recipe()["preparation"]["dose_roi"], [3, 8, 2, 6])
        w.binning_x.setValue(4)
        with self.assertRaisesRegex(ValueError, "draw a new ROI|Set open-beam ROI"):
            w._recipe()

    def test_first_preparation_accepts_explicit_roi_on_cropped_binned_raw_projection(self):
        self.window.add_source_paths("white", [self.write("white.tif", 110)])
        self.window.add_source_paths("dark", [self.write("dark.tif", 10)])
        self.window.add_source_paths(
            "projections", [self.write(f"sample_{i}.tif", 60) for i in range(3)]
        )
        self.window.set_stage("Prepare", "Tomography")
        self.window.binning_y.setValue(2)
        self.window.binning_x.setValue(2)
        self.window.crop_edit.setText("4:44,8:56")
        self.window.angle_source_combo.setCurrentText("Manual range")
        self.window.outlier_check.setChecked(False)
        self.window.ring_combo.setCurrentText("None")
        self.assertTrue(self.window.dose_check.isEnabled())
        self.window.tomography_dose_check.setChecked(True)
        with self.assertRaisesRegex(ValueError, "Set open-beam ROI"):
            self.window._recipe()
        # Before any preparation the editor normalizes the view in memory.
        seen = self.place_roi((2, 3, 4, 5), accept=False)
        self.assertIsNone(self.window._dataset)
        self.assertEqual(seen["first"].shape, (20, 24))
        np.testing.assert_allclose(seen["first"], 0.5)
        with self.assertRaisesRegex(ValueError, "Set open-beam ROI|draw a new ROI"):
            self.window._recipe()
        self.place_roi((2, 3, 4, 5))
        self.assertEqual(self.window._recipe()["preparation"]["dose_roi"], [3, 8, 2, 6])
        self.window.prepare_real_dataset()
        self.wait_for_task()
        self.assertIsNotNone(self.window._dataset, self.window.live_status.text())
        np.testing.assert_allclose(self.window._dataset.projection(), 1)
        self.window.open_checkpoint(self.root / "run")
        self.wait_for_task()
        self.assertTrue(self.window.tomography_dose_check.isChecked())
        self.assertEqual(self.window._recipe()["preparation"]["dose_roi"], [3, 8, 2, 6])
        self.window.crop_edit.setText("0:40,0:48")
        with self.assertRaisesRegex(ValueError, "draw a new ROI|Set open-beam ROI"):
            self.window._recipe()

    def test_prepare_merge_and_independent_filter_controls_round_trip(self):
        self.dataset()
        self.window.prepare_reference_combo.setCurrentText("MAD average")
        self.assertEqual(self.window.reference_combo.currentText(), "MAD average")
        self.window.raw_filter_check.setChecked(True)
        self.assertTrue(self.window.outlier_check.isChecked())
        self.window.normalized_filter_check.setChecked(True)
        raw = self.window.raw_filter_controls
        normalized = self.window.normalized_filter_controls
        raw["backend"].setCurrentText("scipy")
        raw["size"].setValue(5)
        raw["threshold_kind"].setCurrentText("Manual")
        raw["dif"].setValue(25)
        normalized["threshold"].setValue(7)
        normalized["threshold_mode"].setCurrentText("per_image")
        normalized["symmetric"].setChecked(True)
        self.window.method_parameters.setPlainText(
            json.dumps({"reference_params": {"clip_sigma": 4}})
        )
        recipe = self.window._recipe()
        self.assertEqual(recipe["preparation"]["reference_method"], "mad")
        self.assertEqual(recipe["preparation"]["reference_params"], {"clip_sigma": 4})
        self.assertEqual(recipe["preparation"]["outliers"]["dif"], 25)
        self.assertEqual(recipe["preparation"]["outliers"]["size"], 5)
        self.assertEqual(recipe["preparation"]["normalized_outliers"]["dif"], "auto")
        self.assertEqual(recipe["preparation"]["normalized_outliers"]["threshold"], 7)
        self.window._restore_scientific_recipe(recipe)
        self.assertEqual(self.window._recipe()["preparation"], recipe["preparation"])
        self.window.outlier_check.setChecked(False)
        self.assertFalse(self.window.raw_filter_check.isChecked())
        self.assertTrue(self.window.normalized_filter_check.isChecked())

    def test_preparation_reopen_and_immutable_variant(self):
        self.dataset()
        self.assertEqual(self.window.geometry_panel.row_spins[0].maximum(), 23)
        self.assertEqual(self.window.row_slider.maximum(), 23)
        self.assertEqual(self.window.center_spin.value(), 15.5)
        self.assertTrue((self.root / "run" / "dataset.json").is_file())
        root = self.window.project_tree.topLevelItem(0)
        stages = next(
            root.child(i)
            for i in range(root.childCount())
            if root.child(i).text(0) == "Prepared checkpoints"
        )
        attenuation = next(stages.child(i) for i in range(stages.childCount())
                           if stages.child(i).text(0) == "Prepared attenuation")
        self.window.project_tree.itemClicked.emit(attenuation, 0)
        review = self.window.prepare_review
        self.assertIs(review.stack.currentWidget(), review.browser)
        self.assertEqual(review.browser.stage, "attenuation-prepared")
        np.testing.assert_allclose(review.browser.canvas.image, -np.log(0.5))
        self.assertEqual(self.window.job_detail.text(), "No submitted jobs")
        self.window.center_spin.setValue(14.25)
        self.window.open_checkpoint(self.root / "run")
        self.wait_for_task()
        self.assertEqual(self.window.center_spin.value(), 14.25)
        self.window.ring_combo.setCurrentText("Sorting")
        self.window.prepare_real_dataset()
        self.wait_for_task()
        self.assertIn("variants", Path(self.window._real_run_dir).parts)
        self.assertTrue((self.root / "run" / "dataset.json").is_file())
        self.assertEqual(self.window.session["loading_options"]["binning"], [2, 2])
        self.window.ring_combo.setCurrentText("None")
        self.window.prepare_real_dataset()
        self.wait_for_task()
        self.assertEqual(Path(self.window._real_run_dir), self.root / "run")
        self.assertEqual(len(list((self.root / "run" / "variants").iterdir())), 1)

    def test_geometry_worker_uses_measured_fit_and_edits_invalidate_preview(self):
        self.dataset()
        measurement = {
            "center": 15.25,
            "center_col": 15.25,
            "roll_deg": 0.1,
            "rows": [1, 12, 22],
            "centers": [15.2, 15.25, 15.3],
            "warnings": ["Possible object truncation at detector edges."],
        }
        with mock.patch(
            "neutron_imaging_gui.live_backend.estimate_dataset_geometry", return_value=measurement
        ) as estimate:
            self.window.estimate_demo()
            self.wait_for_task()
        self.assertEqual(estimate.call_count, 1)
        self.assertEqual(self.window.center_spin.value(), 15.25)
        self.assertEqual(self.window.geometry_panel._geometry["centers"], measurement["centers"])
        self.assertIn("Possible object truncation", self.window.geometry_state.text())
        payload = {
            "images": [np.ones((32, 32)) for _ in range(3)],
            "rows": self.window.session["geometry"]["rows"],
            "geometry": measurement,
            "backend": "tomopy",
            "method": "gridrec",
        }
        with mock.patch(
            "neutron_imaging_gui.live_backend.reconstruct_preview", return_value=payload
        ):
            self.window.preview_geometry()
            self.wait_for_task()
        self.assertIsNotNone(self.window._geometry_payload)
        self.window.set_stage("Trials", "Tomography")
        self.assertIsNotNone(self.window._geometry_payload)
        self.window.correction_combo.setCurrentText("Resample projections")
        self.assertIsNone(self.window._geometry_payload)
        with mock.patch(
            "neutron_imaging_gui.live_backend.reconstruct_preview", return_value=payload
        ):
            self.window.preview_geometry()
            self.wait_for_task()
        self.assertIsNotNone(self.window._geometry_payload)
        self.window.center_spin.setValue(15)
        self.assertIsNone(self.window._geometry_payload)
        self.assertFalse(self.window.geometry_panel._real_slices)

    def test_real_trial_is_saved_and_loaded_without_synthetic_slices(self):
        self.dataset()
        self.window.trial_backend.setCurrentText("TomoPy")
        self.window.trial_method.setCurrentText("gridrec")
        self.window.create_trial()
        self.wait_for_task()
        self.assertEqual(len(self.window.session["trials"]), 1, self.window.live_status.text())
        trial = self.window.session["trials"][0]
        self.assertFalse(trial["demo"])
        self.assertTrue(Path(trial["checkpoint"]).is_dir())
        self.assertTrue(all(canvas.image is not None for canvas in self.window.trial_images))
        self.window._trial_payloads.clear()
        self.window._trial_selected(0, 0)
        self.wait_for_task()
        self.assertIn(trial["id"], self.window._trial_payloads)
        self.window.promote_trial()
        self.assertTrue(self.window.session["geometry"]["adopted"])

    def test_reconstruction_runs_one_variant_and_reopens_its_saved_slice(self):
        self.dataset()
        w = self.window
        w.set_stage("Trials", "Tomography")
        panel = w.reconstruction_comparison
        panel.backend.setCurrentText("TomoPy")
        self.assertEqual(panel.editors.count(), 1)
        self.assertEqual(panel.run_button.text(), "Run variant")
        self.assertFalse(panel.remove_candidate.isEnabled())
        panel.add_candidate.click()
        self.assertEqual(panel.run_button.text(), "Run variants")
        panel.remove_candidate.click()
        self.assertEqual(panel.editors.count(), 1)
        panel.first.setValue(7)
        panel.run_button.click()
        self.wait_for_task()
        self.assertEqual(len(w.session["trials"]), 1)
        first = w.session["trials"][0]
        self.assertIsNone(first["comparison_pair"])
        self.assertIsNone(panel.pair)
        self.assertIs(panel.tabs.currentWidget(), panel.gallery)
        self.assertIsNotNone(panel.gallery.canvases[first["id"]].image)
        self.assertEqual(panel.editors.tabText(0), "Variant 02")

        panel.tabs.setCurrentWidget(panel.setup)
        panel.run_button.click()
        self.wait_for_task()
        self.assertEqual(len(w.session["trials"]), 2)
        second = w.session["trials"][1]
        self.assertNotEqual(first["checkpoint"], second["checkpoint"])
        self.assertIsNone(second["comparison_pair"])
        saved = panel.gallery.canvases[second["id"]].image.copy()
        w.session_path = self.root / "single-variant.nig.json"
        self.assertTrue(w.save_workspace())
        self.assertTrue(w.open_session_path(w.session_path))
        self.wait_for_task()
        self.assertEqual(panel.editors.count(), 1)
        self.assertIs(panel.tabs.currentWidget(), panel.gallery)
        np.testing.assert_array_equal(panel.gallery.canvases[second["id"]].image, saved)
        panel.tabs.setCurrentWidget(panel.view)
        for selector, trial in zip(panel.pair_selectors, (first, second)):
            selector.setCurrentIndex(selector.findData(trial["id"]))
        panel.open_pair.click()
        self.wait_for_task()
        self.assertEqual(panel.pair, [first["id"], second["id"]])
        first_saved = w._backend().load_trial(first["checkpoint"])["images"][0]
        np.testing.assert_array_equal(panel.canvases[0].image, first_saved)
        np.testing.assert_array_equal(panel.canvases[1].image, saved)
        np.testing.assert_array_equal(panel.canvases[2].image, saved - first_saved)

    def test_reconstruction_comparison_runs_real_slices_and_reopens(self):
        self.dataset()
        w = self.window
        w.set_stage("Trials", "Tomography")
        panel = w.reconstruction_comparison
        panel.backend.setCurrentText("TomoPy")
        panel.first.setValue(7)
        panel.count.setValue(3)
        panel.add_candidate.click()
        panel.editors.widget(1).method.setCurrentText("sirt")
        panel.editors.widget(1).iterations.setValue(2)
        self.assertTrue(panel.run_button.isEnabled(), panel.run_button.toolTip())
        panel.run_button.click()
        self.wait_for_task()
        self.assertIsNotNone(panel.payloads, w.live_status.text())
        self.assertEqual([p["rows"] for p in panel.payloads], [[7, 8, 9], [7, 8, 9]])
        self.assertEqual(len(w.session["trials"]), 2)
        self.assertFalse(panel.use_buttons[1].isEnabled())
        panel.slice.setValue(2)
        left, right, diff = [canvas.image.copy() for canvas in panel.canvases]
        np.testing.assert_array_equal(diff, right - left)
        np.testing.assert_array_equal(
            panel.canvases[0].image_item.getLevels(), panel.canvases[1].image_item.getLevels()
        )
        w.session_path = self.root / "compare-reconstructions.json"
        self.assertTrue(w.save_workspace())
        self.assertTrue(w.open_session_path(w.session_path))
        self.wait_for_task()
        self.assertEqual(panel.slice.value(), 2)
        self.assertEqual(panel.first.value(), 7)
        self.assertEqual(panel.count.value(), 3)
        self.assertEqual(panel.editors.count(), 1)
        self.assertEqual(panel.editors.currentWidget().iterations.value(), 2)
        for canvas, expected in zip(panel.canvases, (left, right, diff)):
            np.testing.assert_array_equal(canvas.image, expected)
        item = QtWidgets.QTreeWidgetItem(["Variant 01"])
        item.setData(0, QtCore.Qt.UserRole, ("trial", 0))
        w._project_selected(item, 0)
        self.assertIs(panel.tabs.currentWidget(), panel.gallery)
        self.assertEqual(panel.gallery.focused_variant, w.session["trials"][0]["id"])
        panel.tabs.setCurrentWidget(panel.view)
        self.assertTrue(panel.open_pair.isEnabled())
        panel.open_pair.click()
        self.wait_for_task()
        self.assertIs(panel.tabs.currentWidget(), panel.view)

    def test_reconstruction_batch_gallery_and_arbitrary_pair_restore(self):
        self.dataset()
        w = self.window
        w.set_stage("Trials", "Tomography")
        panel = w.reconstruction_comparison
        panel.backend.setCurrentText("TomoPy")
        panel.row_slider.setValue(7)
        self.assertEqual(panel.first.value(), 7)
        self.assertIs(panel.detector_preview.parentWidget(), panel.controls)
        self.assertIn("Row 7", panel.detector_preview.caption.text())
        panel.count.setValue(2)
        panel.add_candidate.click()
        panel.editors.widget(1).method.setCurrentText("sirt")
        panel.editors.widget(1).iterations.setValue(1)
        panel.add_candidate.click()
        panel.editors.currentWidget().iterations.setValue(2)
        panel.run_button.click()
        self.wait_for_task()
        self.wait_for_task()
        gallery = panel.gallery
        self.assertIs(panel.tabs.currentWidget(), gallery)
        identifiers = [trial["id"] for trial in w.session["trials"]]
        self.assertEqual(len(identifiers), 3)
        self.assertEqual(panel.editors.count(), 1)
        self.assertEqual([trial["variant_number"] for trial in w.session["trials"]], [1, 2, 3])
        self.assertEqual(set(gallery.canvases), set(identifiers))
        panel.levels.set_limits(-.5, 2)
        panel.levels.set_colormap("viridis")
        panel.levels.set_gamma(1.6)
        zoom = QtCore.QRectF(3, 5, 12, 14)
        gallery.canvases[identifiers[2]].view_box.setRange(zoom, padding=0)
        gallery.set_detector_row(8)
        gallery.variants.item(1).setCheckState(QtCore.Qt.Unchecked)
        self.assertTrue(gallery.compare_button.isEnabled())
        gallery.compare_button.click()
        self.wait_for_task()
        self.assertIs(panel.tabs.currentWidget(), panel.view)
        self.assertEqual(panel.pair, [identifiers[0], identifiers[2]])
        self.assertEqual(panel.slice.value(), 1)
        a, b, difference = [canvas.image for canvas in panel.canvases]
        np.testing.assert_array_equal(difference, b - a)
        for canvas in panel.canvases[:2]:
            self.assertEqual(tuple(canvas.image_item.getLevels()), (-.5, 2))
            self.assertEqual(canvas._gamma, 1.6)
            self.assertEqual(canvas.view_box.targetRect(), zoom)
        self.assertEqual(panel.canvases[2]._gamma, 1.0)
        self.assertEqual(panel.canvases[2].view_box.targetRect(), zoom)
        zoom.translate(2, 1)
        panel.canvases[1].view_box.setRange(zoom, padding=0)
        self.assertEqual(gallery.canvases[identifiers[0]].view_box.targetRect(), zoom)
        panel.swap.click()
        self.wait_for_task()
        self.assertEqual(panel.pair, [identifiers[2], identifiers[0]])
        np.testing.assert_array_equal(panel.canvases[2].image, a - b)

        panel.tabs.setCurrentWidget(panel.setup)
        panel.add_candidate.click()
        panel.add_candidate.click()
        panel.tabs.setCurrentWidget(gallery)
        w.session_path = self.root / "variant-batch.nig.json"
        self.assertTrue(w.save_workspace())
        self.assertTrue(w.open_session_path(w.session_path))
        self.wait_for_task()
        self.wait_for_task()
        self.assertIs(panel.tabs.currentWidget(), gallery)
        self.assertEqual(panel.editors.count(), 3)
        self.assertEqual(gallery.detector_row, 8)
        self.assertEqual(set(gallery.canvases), {identifiers[0], identifiers[2]})
        self.assertEqual(panel.levels.limits, (-.5, 2))
        self.assertEqual(panel.levels.colormap, "viridis")
        self.assertEqual(panel.levels.gamma, 1.6)
        self.assertTrue(gallery.level_controls.raw_toggle.isChecked())
        w.session["trials"][2]["parent"] = str(self.root / "other-preparation")
        w._load_comparison_pair([identifiers[0], identifiers[2]], detector_row=8, show=True)
        self.wait_for_task()
        self.assertIsNotNone(panel.canvases[0].image)
        self.assertIsNotNone(panel.canvases[1].image)
        self.assertIsNone(panel.canvases[2].image)
        self.assertIn("shared prepared dataset", panel.info.text())

    def test_reconstruction_comparison_uses_candidate_settings_and_promotes_only_run_parameters(self):
        self.dataset()
        w = self.window
        w.set_stage("Trials", "Tomography")
        w._capabilities["backends"]["leap"].update(available=True, local_available=True)
        w._apply_capabilities()
        panel = w.reconstruction_comparison
        panel.backend.setCurrentText("LEAP")
        panel.first.setValue(8)
        panel.add_candidate.click()
        a, b = (panel.editors.widget(i) for i in range(2))
        b.method.setCurrentText("RWLS")
        b.tv.setChecked(True)
        self.assertEqual(a.method.currentText(), "FBP")
        self.assertEqual(b.method.currentText(), "RWLS")
        self.assertEqual(b.method.findText("RWLS + TV"), -1)
        self.assertFalse(a.beta.isEnabled())
        self.assertTrue(b.tv.isChecked())
        self.assertTrue(b.beta.isEnabled())
        b.tv.setChecked(False)
        self.assertEqual(b.settings()["regularization"], {})
        self.assertFalse(b.delta.isEnabled())
        b.restore({"method": "RWLS + TV", "regularization": {"beta": 17, "delta": .002}})
        self.assertEqual(b.settings()["method"], "RWLS")
        self.assertTrue(b.tv.isChecked())
        self.assertEqual(b.settings()["regularization"], {"beta": 17, "delta": .002})
        b.iterations.setValue(11)
        b.padding.setValue(6)
        b.beta.setValue(10)
        b.delta.setValue(.003)
        b.preconditioner.setCurrentText("RAMP")

        def preview(_run_dir, recipe, rows, *, contiguous, **kwargs):
            self.assertTrue(contiguous)
            recon = recipe["reconstruction"]
            self.assertEqual(rows, [8])
            value = 1 if recon["method"] == "FBP" else 2
            return dict(images=[np.full((32, 32), value, np.float32)], rows=rows,
                        backend="leap", method=recon["method"], geometry=recipe["geometry"], recipe=recipe)

        with mock.patch("neutron_imaging_gui.live_workspace.perf_counter", side_effect=[0, 1, 10, 12]), \
             mock.patch("neutron_imaging_gui.live_backend.reconstruct_preview", side_effect=preview) as run:
            panel.run_button.click()
            self.wait_for_task()
        self.assertEqual(run.call_count, 2)
        baseline, refined = [call.args[1]["reconstruction"] for call in run.call_args_list]
        self.assertEqual(baseline["regularization"], {})
        self.assertEqual(refined["regularization"], {"beta": 10, "delta": .003})
        self.assertEqual(refined["num_iter"], 11)
        self.assertEqual(refined["pad_each"], 6)
        self.assertEqual(refined["preconditioner"], "RAMP")
        np.testing.assert_array_equal(panel.canvases[2].image, 1)
        panel.tabs.setCurrentWidget(panel.setup)
        self.assertTrue(panel.delta_measure.isEnabled())
        from neutron_imaging_gui import reconstruction_roi
        with mock.patch.object(QtWidgets.QInputDialog, "getItem", return_value=(w.session["trials"][0]["name"], True)), \
             mock.patch.object(reconstruction_roi, "ReconstructionROIDialog") as dialog:
            dialog.return_value.exec_.return_value = QtWidgets.QDialog.Accepted
            dialog.return_value.suggested_delta = 0.0004
            panel.delta_measure.click()
        self.assertEqual(panel.editors.currentWidget().delta.value(), 0.0004)
        w.full_height_check.setChecked(False)
        w.z_start_spin.setValue(3)
        w.z_stop_spin.setValue(13)
        w.chunk_spin.setValue(7)
        panel.gallery.select_candidate(w.session["trials"][1]["id"])
        panel.tabs.setCurrentWidget(panel.gallery)
        self.assertEqual(panel.use_variant.text(), "Use Variant 02 in Run")
        panel.use_variant.click()
        self.assertEqual(w.stage, "Run")
        applied = w._recipe()["reconstruction"]
        for key in ("method", "num_iter", "pad_each", "preconditioner", "regularization"):
            self.assertEqual(applied[key], refined[key])
        self.assertEqual(applied["z_range"], [3, 13])
        self.assertEqual(applied["chunk_size"], 7)
        self.assertIn("Full volume (24 slices) ~48 s", w.chunk_summary.text())
        self.assertIn("selected 10 slices ~20 s", w.chunk_summary.text())
        self.assertIn("tuning slice", w.slab_plan_note.text())
        w.iteration_spin.setValue(12)
        self.assertNotIn("Full volume", w.chunk_summary.text())

    def test_leap_calibration_selection_and_adopted_recipe(self):
        self.dataset()
        index = self.window.estimator_combo.findText("LEAP conjugate rays")
        if not self.window.estimator_combo.model().item(index).isEnabled():
            self.skipTest("LEAP calibration unavailable")
        self.window.estimator_combo.setCurrentIndex(index)
        measurement = {"center": 15.125, "roll_deg": -.3125, "estimator": "leap"}
        with mock.patch(
            "neutron_imaging_gui.live_backend.estimate_dataset_geometry", return_value=measurement
        ) as estimate:
            self.window.estimate_demo()
            self.wait_for_task()
        self.assertEqual(estimate.call_args.args[1], "leap")
        self.window.adopt_geometry()
        geometry = self.window._recipe()["geometry"]
        self.assertEqual((geometry["estimator"], geometry["center"], geometry["roll_deg"]),
                         ("leap", 15.125, -.3125))
        self.assertIn("-0.3125°", self.window.run_geometry_label.text())

    def test_launch_freezes_recipe_without_submitting_in_tests(self):
        self.dataset()
        self.window.target_combo.setCurrentText("Local")
        original_center = self.window.center_spin.value()

        def launch(recipe_path, run_dir, resources):
            return {
                "kind": "local",
                "status": "launched",
                "recipe_path": str(recipe_path),
                "run_dir": str(run_dir),
                "status_path": str(self.root / "status.json"),
            }

        with mock.patch(
            "neutron_imaging_tools.execution.launch_local", side_effect=launch
        ) as start:
            self.window.simulate_reconstruction()
            self.window.center_spin.setValue(original_center + 1)
            self.wait_for_task()
        self.assertEqual(start.call_count, 1)
        self.assertEqual(len(self.window.jobs), 1)
        path = Path(self.window.jobs[0]["record"]["recipe_path"])
        frozen = json.loads(path.read_text())
        self.assertEqual(frozen["geometry"]["center"], original_center)
        self.assertNotEqual(frozen["geometry"]["center"], self.window.center_spin.value())
        session_path = self.root / "workspace.json"
        self.window.session_path = session_path
        self.window.save_workspace()
        saved_center = self.window.center_spin.value()
        self.window.open_session_path(session_path)
        self.wait_for_task()
        self.assertEqual(len(self.window.jobs), 1)
        self.assertEqual(self.window.jobs[0]["record"]["recipe_path"], str(path))
        self.assertEqual(self.window.center_spin.value(), saved_center)

    def test_restores_multiscale_stripes_and_numeric_learned_geometry(self):
        from neutron_imaging_tools.workflow import default_recipe

        recipe = default_recipe()
        recipe["preparation"].update(ring_method="bm3d", ring={"mode": "streak", "multiscale": True})
        recipe["geometry"].update(estimator="learned", center=17.25)
        self.window._real_run_dir = str(self.root / "run")
        self.window._restore_scientific_recipe(recipe)
        self.assertEqual(self.window.ring_combo.currentText(), "BM3D · multiscale")
        self.assertEqual(self.window.estimator_combo.currentText(), "Learned center picker")

    def test_checkpoint_restores_scientific_parameters_and_explicit_angles(self):
        self.dataset()
        from neutron_imaging_gui import live_backend

        recipe = self.window._recipe()
        recipe["input"]["angles_deg"] = [0, 29, 61, 90, 119, 151, 180, 209, 241, 270, 299, 331]
        recipe["preparation"].update(ring_method="sorting", ring={"size": 7})
        recipe["preparation"]["outliers"]["threshold"] = 17
        recipe["geometry"].update(
            pixel_size_mm=0.2, pixel_height_mm=0.4, center=14.75, correction="resample"
        )
        recipe["reconstruction"].update(num_iter=13, chunk_size=7, pad_each=2)
        checkpoint = self.root / "custom-run"
        live_backend.prepare_dataset(recipe, checkpoint)
        self.window.open_checkpoint(checkpoint)
        self.wait_for_task()
        restored = self.window._recipe()
        self.assertEqual(restored["input"]["angles_deg"], recipe["input"]["angles_deg"])
        self.assertEqual(self.window.angle_source_combo.currentData(), "saved")
        self.assertFalse(self.window.angle_field_combo.isEnabled())
        self.window.angle_source_combo.setCurrentText("TIFF metadata")
        self.assertNotIn("angles_deg", self.window._recipe()["input"])
        self.assertTrue(self.window.angle_field_combo.isEnabled())
        self.window.angle_source_combo.setCurrentText("Saved checkpoint angles")
        self.assertEqual(self.window._recipe()["input"]["angles_deg"], recipe["input"]["angles_deg"])
        self.assertEqual(restored["preparation"], recipe["preparation"])
        self.assertEqual(restored["loading"], recipe["loading"])
        self.assertEqual(restored["geometry"]["pixel_size_mm"], 0.2)
        self.assertEqual(restored["geometry"]["pixel_height_mm"], 0.4)
        self.assertEqual(restored["reconstruction"]["num_iter"], 13)
        self.assertEqual(restored["reconstruction"]["chunk_size"], 7)
        self.assertEqual(restored["reconstruction"]["pad_each"], 2)
        self.assertEqual(self.window.center_spin.value(), 14.75)
        self.assertEqual(self.window.ring_combo.currentText(), "Sorting")
        self.assertFalse(self.window.voxel_spin.isEnabled())

    def test_radiography_filter_settings_and_lossless_reopen_without_sources(self):
        white = self.write("white.tif", 100)
        sample = self.write("sample_0000.tif", 50)
        self.window.add_source_paths("white", [white])
        self.window.add_source_paths("projections", [sample])
        self.window.set_stage("Process", "Radiography")
        self.enable_reduction_save()
        self.window.raw_filter_check.setChecked(True)
        self.window.raw_filter_controls["backend"].setCurrentText("scipy")
        self.window.raw_filter_controls["size"].setValue(5)
        self.window.raw_filter_controls["threshold_kind"].setCurrentText("Manual")
        self.window.raw_filter_controls["dif"].setValue(7)
        self.window.normalized_filter_check.setChecked(True)
        self.window.normalized_filter_controls["threshold"].setValue(9)
        self.window.reference_combo.setCurrentText("Mean")
        self.window.run_radiography()
        self.wait_for_task()
        result = self.window._live_result
        self.assertIsNotNone(result, self.window.live_status.text())
        self.assertEqual(result.config.raw_filter["dif"], 7)
        self.assertEqual(result.config.raw_filter["backend"], "scipy")
        self.assertEqual(result.config.normalized_filter["threshold"], 9)
        self.window.set_stage("Process", "Radiography")
        self.set_inline_roi(1, 2, 4, 5)
        self.window.set_stage("Review", "Radiography")
        self.window.session_path = self.root / "radio.json"
        self.assertTrue(self.window.save_workspace())
        cache = self.window.session["radiography_cache"]
        self.assertTrue(Path(cache).is_dir())
        Path(white).unlink()
        Path(sample).unlink()
        self.assertTrue(self.window.open_session_path(self.root / "radio.json"))
        self.wait_for_task()
        self.assertEqual(self.window.mode, "Radiography")
        self.assertEqual(self.window._dose_roi_frame, "native")
        self.assertEqual(self.window.session["display"]["roi"], [1, 2, 4, 5])
        self.assertTrue(self.window.dose_check.isEnabled())
        self.assertTrue(self.window.dose_check.isChecked())
        np.testing.assert_allclose(self.window.image_b.image, 0.5)
        from neutron_imaging_gui.exporting import build_export_manifest

        self.assertEqual(
            build_export_manifest(self.window._live_result)["processing"]["raw_filter"]["dif"], 7
        )

    def test_empty_or_duplicate_source_add_does_not_invalidate_checkpoints(self):
        self.dataset()
        handle = self.window._dataset
        self.window.add_source_paths("projections", [self.root / "missing.tif"])
        self.assertIs(self.window._dataset, handle)
        self.window.add_source_paths("projections", self.window.session["sources"]["projections"])
        self.assertIs(self.window._dataset, handle)
        self.window.clear_sources("white")
        self.assertIsNone(self.window._dataset)
        self.assertIsNone(self.window.preprocess_a.image)
        self.assertIsNone(self.window.volume_panel.canvases[0].image)
        self.assertFalse(self.window.simulate_button.isEnabled())
        self.assertFalse(self.window.create_trial_button.isEnabled())

    def test_workspace_saves_draft_preparation_and_execution_settings(self):
        self.dataset()
        self.window.prepare_reference_combo.setCurrentText("Mean")
        self.window.crop_edit.setText("4:44,8:56")
        self.window.binning_x.setValue(4)
        self.window.tomography_dose_check.setChecked(True)
        # A draft with dose requested but no valid ROI is still saveable.
        self.window.partition_edit.setText("test_partition")
        self.window.account_edit.setText("test_account")
        self.window.python_edit.setText("/custom/python")
        self.window.iteration_spin.setValue(31)
        self.window.output_edit.setText(str(self.root / "another-run"))
        self.window.session_path = self.root / "draft.json"
        self.assertTrue(self.window.save_workspace())
        self.assertTrue(self.window.open_session_path(self.root / "draft.json"))
        self.wait_for_task()
        self.assertEqual(self.window.prepare_reference_combo.currentText(), "Mean")
        self.assertEqual(self.window.crop_edit.text(), "4:44,8:56")
        self.assertEqual(self.window.binning_x.value(), 4)
        self.assertTrue(self.window.tomography_dose_check.isChecked())
        self.assertEqual(self.window.partition_edit.text(), "test_partition")
        self.assertEqual(self.window.account_edit.text(), "test_account")
        self.assertEqual(self.window.python_edit.text(), "/custom/python")
        self.assertEqual(self.window.iteration_spin.value(), 31)
        self.assertEqual(self.window.output_edit.text(), str(self.root / "another-run"))

    def test_roi_browses_selected_projection_sequence_and_preserves_rectangle(self):
        self.window.add_source_paths("white", [self.write("white.tif", 100)])
        self.window.add_source_paths("dark", [self.write("dark.tif", 0)])
        self.window.add_source_paths(
            "projections", [self.write(f"sample_{i}.tif", 10 + i) for i in range(6)]
        )
        self.window.set_stage("Prepare", "Tomography")
        self.window.binning_x.setValue(2)
        self.window.binning_y.setValue(2)
        self.window.projection_stride.setValue(2)
        self.window.max_projections.setValue(3)
        self.window.angle_source_combo.setCurrentText("Manual range")
        seen = self.place_roi((2, 3, 4, 5), frames=(1, 2))
        # Stride 2, max 3 selects raw views 0, 2, 4, shown as pre-dose transmission.
        self.assertEqual(seen["count"], 3)
        np.testing.assert_allclose(seen["first"], 0.10, rtol=1e-5)
        np.testing.assert_allclose(seen["last"], 0.14, rtol=1e-5)
        self.assertIn("3 / 3", seen["last_title"])
        self.assertEqual(set(seen["medians"]), {0, 1, 2})  # Rectangle kept while scrubbing.
        self.assertEqual(self.window.session["display"]["roi"], [2, 3, 4, 5])
        self.assertTrue(self.window.tomography_dose_check.isChecked())
        self.assertEqual(self.window._recipe()["preparation"]["dose_roi"], [3, 8, 2, 6])
        self.window.binning_x.setValue(4)
        with self.assertRaisesRegex(ValueError, "draw a new ROI|Set open-beam ROI"):
            self.window._recipe()

    def test_roi_fast_scrubbing_displays_latest_request(self):
        from neutron_imaging_gui.prepare_preview_inputs import PreparePreviewInputs

        self.window.add_source_paths("white", [self.write("white.tif", 100)])
        self.window.add_source_paths("dark", [self.write("dark.tif", 0)])
        self.window.add_source_paths(
            "projections", [self.write(f"p{i}.tif", i + 1) for i in range(4)]
        )
        self.window.set_stage("Prepare", "Tomography")
        self.window.angle_source_combo.setCurrentText("Manual range")
        original = PreparePreviewInputs.pre_dose_projection
        entered, release = threading.Event(), threading.Event()
        calls = []

        def read(source, index, progress=None, cancel_event=None):
            calls.append(index)
            if index == 1:
                entered.set()
                self.assertTrue(release.wait(10))
            return original(source, index, progress, cancel_event)

        seen = {}

        def run(dialog):
            dialog.frames.setValue(1)
            self.assertTrue(entered.wait(10))
            dialog.frames.setValue(2)  # Superseded while 1 is still loading.
            dialog.frames.setValue(3)
            release.set()
            deadline = time.monotonic() + 20
            while dialog._current["index"] != 3 and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.005)
            seen["index"] = dialog._current["index"]
            seen["image"] = dialog.canvas.image.copy()
            return QtWidgets.QDialog.Rejected

        with mock.patch.object(PreparePreviewInputs, "pre_dose_projection", read):
            self.window._edit_dose_roi()
            self.wait_for_task()
            editor = self.window.prepare_review.dose_editor
            run(editor)
            editor.rejected.emit()
        self.assertEqual(seen["index"], 3)
        np.testing.assert_allclose(seen["image"], 0.04, rtol=1e-5)  # (4 - 0) / (100 - 0)
        self.assertNotIn(2, calls)  # Only the latest pending request is loaded.

    def test_geometry_worker_freezes_request_and_edited_trial_preview_stays_invalid(self):
        self.dataset()
        entered, release = threading.Event(), threading.Event()
        original_center = self.window.center_spin.value()
        original_rows = list(self.window.session["geometry"]["rows"])
        self.window.trial_backend.setCurrentText("TomoPy")
        self.window.trial_method.setCurrentText("gridrec")

        def reconstruct(run_dir, recipe, rows, **kwargs):
            entered.set()
            self.assertTrue(release.wait(10))
            self.assertEqual(recipe["geometry"]["center"], original_center)
            self.assertEqual(rows, original_rows)
            return {
                "images": [np.ones((32, 32))] * 3,
                "rows": rows,
                "geometry": recipe["geometry"],
                "backend": "tomopy",
                "method": "gridrec",
            }

        with mock.patch(
            "neutron_imaging_gui.live_backend.reconstruct_preview", side_effect=reconstruct
        ):
            self.window.create_trial()
            self.assertTrue(entered.wait(10))
            self.window.center_spin.setValue(original_center + 1)
            release.set()
            self.wait_for_task()
        self.assertEqual(self.window.session["trials"][0]["geometry"]["center"], original_center)
        self.assertIsNone(self.window._geometry_payload)
        self.assertFalse(self.window.geometry_panel._real_slices)

    def test_trial_promotion_reopens_its_original_prepared_branch(self):
        self.dataset()
        parent = self.window._real_run_dir
        self.window.trial_backend.setCurrentText("TomoPy")
        self.window.trial_method.setCurrentText("gridrec")
        self.window.create_trial()
        self.wait_for_task()
        trial = self.window.session["trials"][0]
        self.window.ring_combo.setCurrentText("Sorting")
        self.window.prepare_real_dataset()
        self.wait_for_task()
        self.assertNotEqual(self.window._real_run_dir, parent)
        self.window.trial_table.selectRow(0)
        self.window.promote_trial()
        self.wait_for_task()
        self.assertEqual(self.window._real_run_dir, parent)
        self.assertEqual(self.window.ring_combo.currentText(), "None")
        self.assertEqual(self.window.session["geometry"]["center"], trial["geometry"]["center"])
        self.assertTrue(self.window.session["geometry"]["adopted"])

    def test_dataset_image_slider_tracks_rows_and_roles(self):
        w = self.window
        w.add_source_paths("white", [self.write("white.tif", 100)])
        w.add_source_paths("projections", [self.write(f"p{i}.tif", i) for i in range(6)])
        for mode in ("Tomography", "Radiography"):
            w.set_stage("Dataset", mode)
            w.source_tabs.setCurrentIndex(0)
            self.assertEqual(w.source_slider.maximum(), 5)
            w.source_slider.setSliderDown(True)
            for i in (2, 5, 1, 4):
                w.source_slider.setValue(i)
            w.source_slider.setSliderDown(False)
            self.assertEqual(w.file_table.currentRow(), 4)
            self.assertEqual(w.source_position.text(), "5 / 6")
            deadline = time.monotonic() + 5
            while w._preview_task is not None and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(.005)
            self.assertIsNone(w._preview_task)
            np.testing.assert_array_equal(w.data_canvas.image, 4)
            w.file_table.setCurrentCell(2, 0)
            self.assertEqual(w.source_slider.value(), 2)
            w.source_tabs.setCurrentIndex(1)
            self.assertFalse(w.source_slider.isEnabled())
            self.assertEqual(w.source_position.text(), "1 / 1")
            w.source_tabs.setCurrentIndex(2)
            self.assertEqual(w.source_position.text(), "0 / 0")
            self.assertIsNone(w.data_canvas.image)

    def test_tomography_white_only_then_add_darks(self):
        w = self.window
        w.add_source_paths("projections", [
            self.write(f"p{i}.tif", 60, description=f"RotationAngle:{i * 25}") for i in range(6)
        ])
        w.set_stage("Dataset", "Tomography")
        step = w.stage_docks.continue_buttons["Dataset"]
        self.assertFalse(step.isEnabled())
        w.add_source_paths("white", [self.write("white.tif", 110)])
        self.assertTrue(step.isEnabled())
        self.assertIn("without dark", w.stage_docks.status["Dataset"].text())
        step.click()
        self.assertEqual(w.stage, "Prepare")
        w.outlier_check.setChecked(False)
        w.ring_combo.setCurrentText("None")
        self.assertTrue(w.preparation_action_state()["enabled"])
        w.prepare_real_dataset()
        self.wait_for_task()
        self.assertIsNotNone(w._dataset, w.live_status.text())
        np.testing.assert_allclose(w._dataset.projection(), 60 / 110)
        first = w._real_run_dir
        w.add_source_paths("dark", [self.write("dark.tif", 10)])
        w.set_stage("Prepare", "Tomography")
        w.prepare_real_dataset()
        self.wait_for_task()
        self.assertIsNotNone(w._dataset, w.live_status.text())
        self.assertNotEqual(w._real_run_dir, first)
        np.testing.assert_allclose(w._dataset.projection(), .5)

    def test_tiff_viewer_navigation_and_role_selection(self):
        from neutron_imaging_gui.tiff_dialog import TiffDialog
        from neutron_imaging_gui.radiography_settings import encode_settings, load_settings

        w = self.window
        paths = [self.write(f"sample_{i}.tif", 100, description=f"Motor:{i}; BeamMonitor:{i + 10}")
                 for i in range(2)]
        w.add_source_paths("projections", paths)
        w.file_table.setCurrentCell(1, 0)
        self.assertTrue(w.tiff_button.isEnabled())

        def choose(dialog):
            self.assertEqual(dialog.files.currentIndex(), 1)
            dialog.search.setText(field.lower())
            dialog.previous.click()
            self.assertEqual(dialog.files.currentIndex(), 0)
            visible = [i for i in range(dialog.table.rowCount()) if not dialog.table.isRowHidden(i)]
            self.assertEqual(len(visible), 1)
            dialog.table.setCurrentCell(visible[0], 0)
            self.assertTrue(dialog.use.isEnabled())
            dialog.use.click()
            return dialog.result()

        with mock.patch.object(TiffDialog, "exec", choose):
            field = "Motor"
            w.angle_source_combo.setCurrentText("Manual range")
            w._inspect_tiff()
            self.assertEqual(w.angle_source_combo.currentData(), "metadata")
            self.assertEqual(w.angle_field_combo.currentText(), "TIFF[270] Motor")
            w.set_stage("Dataset", "Radiography")
            w.file_table.setCurrentCell(1, 0)
            field = "BeamMonitor"
            w._inspect_tiff()
        snapshot = w._radiography_settings_snapshot()
        path = self.root / "channel.json"
        path.write_text(encode_settings(snapshot), encoding="utf8")
        w._apply_tiff_selection("dose channel", "auto")
        w._use_radiography_settings({"settings": load_settings(path)})
        self.assertEqual(w._tiff_target(), ("dose channel", "TIFF[270] BeamMonitor"))

    def test_stage_three_angle_fields_round_trip(self):
        self.dataset()
        for field in ("SampleTheta3_VAL", "SampleTheta3_RVAL"):
            self.window.angle_field_combo.setCurrentText(field)
            recipe = self.window._recipe()
            self.assertEqual(recipe["input"]["angle_key"], field)
            self.window.angle_field_combo.setCurrentText("auto")
            self.window._restore_scientific_recipe(recipe)
            self.assertEqual(self.window.angle_field_combo.currentText(), field)

    def test_angle_metadata_selection_transform_and_inspection_round_trip(self):
        self.dataset()
        self.window.angle_field_combo.setCurrentText("SampleTheta2_RVAL")
        self.window.angle_scale_spin.setValue(-0.001)
        self.window.angle_offset_spin.setValue(90)
        self.window.angle_unwrap_check.setChecked(True)
        recipe = self.window._recipe()
        self.assertEqual(recipe["input"]["angle_key"], "SampleTheta2_RVAL")
        self.assertEqual(recipe["input"]["angle_scale"], -0.001)
        self.assertEqual(recipe["input"]["angle_offset_deg"], 90)
        self.assertTrue(recipe["input"]["angle_unwrap"])
        self.window._restore_scientific_recipe(recipe)
        self.assertEqual(self.window._recipe()["input"], recipe["input"])
        report = {
            "available_fields": ["custom:Theta"],
            "selected_field": "custom:Theta",
            "angles_deg": [0, 90],
            "indices": [0, 1],
            "rows": [],
            "warnings": [],
            "summary": {},
        }
        with (
            mock.patch(
                "neutron_imaging_gui.live_backend.inspect_angles", return_value=report
            ) as inspect,
            mock.patch("neutron_imaging_gui.angle_dialog.AngleInspectorDialog") as dialog,
        ):
            self.window.inspect_projection_angles()
            self.wait_for_task()
        self.assertEqual(inspect.call_args.args[1]["angle_key"], "SampleTheta2_RVAL")
        self.assertEqual(self.window.angle_field_combo.currentText(), "SampleTheta2_RVAL")
        self.assertGreaterEqual(self.window.angle_field_combo.findText("custom:Theta"), 0)
        dialog.assert_called_once_with(report, parent=self.window)

    def test_matched_filter_order_and_legacy_preparation_require_reprepare(self):
        self.dataset()
        self.window.raw_filter_check.setChecked(True)
        self.window.prepare_real_dataset()
        self.wait_for_task()
        recipe = self.window._recipe()
        self.assertEqual(
            recipe["preparation"]["raw_filter_scope"], "projections_white_dark_after_merge"
        )
        self.window._restore_scientific_recipe(recipe)
        self.assertTrue(self.window._preparation_is_current())
        self.window._dataset.raw_filter_scope = None  # A projections-only old run.
        self.assertFalse(self.window._preparation_is_current())
        self.assertFalse(hasattr(self.window, "bad_pixel_combo"))

    def test_local_cancel_and_resume_use_original_frozen_recipe(self):
        self.dataset()
        self.window.target_combo.setCurrentText("Local")
        old_center = self.window.center_spin.value()
        old_cpus = self.window.cpu_spin.value()

        def launch(recipe_path, run_dir, resources, **kwargs):
            number = len(attempts)
            record = {
                "kind": "local",
                "status": "launched",
                "recipe_path": str(recipe_path),
                "run_dir": str(run_dir),
                "status_path": str(self.root / f"attempt{number}.json"),
                "resources": resources,
            }
            attempts.append(record)
            return record

        attempts = []
        with mock.patch(
            "neutron_imaging_tools.execution.launch_local", side_effect=launch
        ) as start:
            self.window.simulate_reconstruction()
            self.wait_for_task()
            progress = self.root / "progress.json"
            progress.write_text(json.dumps({"fraction": .4, "blocks": [["chunk-a-0000000", 0, 8],
                                                                        ["chunk-a-0000008", 8, 16]]}))
            self.window.jobs[0]["record"]["progress_path"] = str(progress)
            self.window.job_table.selectRow(0)
            self.assertTrue(self.window.stop_button.isEnabled())
            self.assertFalse(self.window.cancel_live_button.isEnabled())
            self.assertIn("Jobs / Activity", self.window.cancel_live_button.toolTip())
            self.assertIn("Cancel selected job", self.window.cancel_live_button.toolTip())
            with mock.patch(
                "neutron_imaging_tools.execution.cancel_local", return_value={"status": "canceled"}
            ) as cancel:
                self.window.stop_demo_job()
                self.wait_for_task()
            self.assertEqual(cancel.call_args.args[0], attempts[0]["status_path"])
            self.assertEqual(self.window.jobs[0]["status"], "canceled")
            self.assertNotIn("Jobs / Activity", self.window.cancel_live_button.toolTip())
            self.assertIn("2 saved chunks · 16 slices (z 0–15)", self.window.checkpoint_count.text())
            self.assertEqual(Path(self.window.checkpoint_path.text()), Path(attempts[0]["run_dir"]) / "checkpoints")
            self.assertTrue(self.window.resume_button.isEnabled())
            self.assertFalse(self.window.stop_button.isEnabled())
            self.window.center_spin.setValue(old_center + 1)
            self.window.cpu_spin.setValue(old_cpus + 1)
            self.window.resume_demo_job()
            self.wait_for_task()
        self.assertEqual(start.call_count, 2)
        self.assertTrue(start.call_args.kwargs["resume"])
        frozen = json.loads(Path(start.call_args.args[0]).read_text())
        self.assertEqual(frozen["geometry"]["center"], old_center)
        self.assertEqual(start.call_args.args[2]["cpus"], old_cpus)
        self.assertEqual(len(self.window.jobs[0]["previous_attempts"]), 1)
        self.assertEqual(self.window.jobs[0]["record"]["status_path"], attempts[1]["status_path"])

    def test_long_progress_messages_preserve_window_and_drawer_geometry(self):
        w = self.window
        w.resize(1366, 768)
        w.set_stage("Run", "Tomography")
        w.show()
        self.app.processEvents()
        initial = w.size(), w.main_splitter.sizes(), w.vertical_splitter.sizes()
        release = threading.Event()

        def running(progress, cancel):
            progress(.25, "LEAP RWLS iteration 2/4 · " + "long_filename_" * 100)
            release.wait(5)

        try:
            w._start_operation("Submitting…", running, lambda _: None)
            self.wait_for_widget(lambda: "iteration" in w.live_status.text(), w.live_status)
            self.app.processEvents()
            self.assertFalse(w.jobs_toggle.isChecked())
            self.assertEqual(w.live_progress.value(), 25)
            with mock.patch("neutron_imaging_gui.stage_progress.time") as clock:
                clock.monotonic.side_effect = [10, 12]
                clock.time.return_value = 1750000000
                w._task_progress((.25, "Denoising projection 1/21 · 20 Rayon threads"))
                w._task_progress((.25, "Denoising projection 3/21 · 20 Rayon threads"))
                self.assertIn("about 18 s", w.live_progress.toolTip())
                self.assertIn("Estimated completion", w.live_progress.toolTip())
            w._task_progress(("samples", 1, 5, "Loading"))
            self.assertNotIn("Estimated completion", w.live_progress.toolTip())
            self.assertEqual(w.live_progress.value(), 25)
            w._task_progress(("samples", 5, 5, "Saving"))
            self.assertEqual(w.live_progress.value(), 99)
            self.assertEqual((w.size(), w.main_splitter.sizes(), w.vertical_splitter.sizes()), initial)
        finally:
            release.set()
            self.wait_for_task()

    def test_partial_volume_from_saved_slabs_without_job_history(self):
        self.dataset()
        w = self.window
        store = w._dataset.store
        key = "abcdef0123456789"
        for z in (3, 6):
            store.write_stage(
                f"chunk-{key}-{z:07d}", {"volume": np.full((2, 5, 6), z, np.float32)},
                {"z_start": z, "z_stop": z + 2},
            )
        w.session_path = self.root / "partial_volume.json"
        self.assertTrue(w.save_workspace())
        self.assertTrue(w.open_session_path(w.session_path))
        self.wait_for_task()

        def partial_items():
            return w.project_tree.findItems(
                "Partial volume", QtCore.Qt.MatchStartsWith | QtCore.Qt.MatchRecursive
            )

        item, = partial_items()
        self.assertIn("4 slices", item.text(0))
        w._project_selected(item, 0)
        viewer = w._progress_slices[(w._real_run_dir, key)]
        self.assertEqual(viewer.row.value(), 7)
        np.testing.assert_allclose(viewer.canvas.image, 6)
        viewer.row.setValue(5)
        self.assertIsNone(viewer.canvas.image)
        viewer.row.setValue(3)
        np.testing.assert_allclose(viewer.canvas.image, 3)
        viewer.close()
        store.write_stage(f"reconstruction-{key}", {"volume": np.zeros((5, 5, 6), np.float32)}, {})
        w._rebuild_tree()
        self.assertFalse(partial_items())

    def test_cluster_auto_retry_is_bounded_and_preserves_checkpoint_request(self):
        w = self.window
        self.assertFalse(w.auto_retry_check.isChecked())
        w.auto_retry_check.setChecked(True)

        def submit(recipe_path, run_dir, resources, **kwargs):
            directory = self.root / f"submission-{start.call_count}"
            directory.mkdir()
            return dict(kind="slurm", job_id=str(start.call_count), run_dir=str(run_dir),
                        recipe_path=str(recipe_path), status_path=str(directory / "status.json"),
                        status="submitted", resources=resources, until="reconstruct")

        with mock.patch("neutron_imaging_tools.execution.submit_slurm", side_effect=submit) as start:
            resources = {"walltime": "1-06:00:00", "partition": "mit_preemptable"}
            original = start(str(self.root / "recipe.json"), str(self.root), resources)
            job = dict(name="Reconstruction", target="Cluster", status="submitted",
                       record=original, progress=0, elapsed=0, settings={})
            w.jobs = [job]
            w._arm_auto_retry(original, {"mail_user": "notify@example.org"})
            for reason, count in [("NODE_FAIL", 2), ("TIMEOUT", 3), ("TIMEOUT", 3)]:
                state = dict(source="sacct", state=reason, node_list="node3")
                with mock.patch("neutron_imaging_tools.execution.poll_slurm", return_value=state):
                    w._poll_jobs()
                    self.wait_for_task()
                self.assertEqual(start.call_count, count, w.live_status.text())
                self.assertTrue(start.call_args.kwargs["resume"])
                self.assertEqual(start.call_args.kwargs["mail_user"], "notify@example.org")
                self.assertEqual(start.call_args.args[:2], (original["recipe_path"], original["run_dir"]))
                self.assertEqual(start.call_args.args[2]["exclude_nodes"], ["node3"])
            self.assertEqual(start.call_args.args[2]["walltime"], "48:00:00")
            self.assertEqual(start.call_args.args[2]["replaces"], "2")
            self.assertEqual(len(job["previous_attempts"]), 2)
            self.assertTrue(Path(original["status_path"]).with_name("auto-retry.claim").exists())
            w.job_table.selectRow(0)
            w.resume_demo_job()
            self.wait_for_task()
            self.assertEqual(start.call_count, 4)
            self.assertNotIn("mail_user", start.call_args.kwargs)

    def test_auto_retry_ignores_failures_cancellation_and_recovered_jobs(self):
        w = self.window
        w.auto_retry_check.setChecked(True)
        for reason in ("FAILED", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL", "TIMEOUT"):
            record = dict(kind="slurm", job_id="4", run_dir=str(self.root),
                          status_path=str(self.root / "status.json"), until="reconstruct")
            w.jobs = [dict(record=record, status=reason)]
            if reason != "TIMEOUT":
                w._arm_auto_retry(record, {})
            self.assertFalse(w._retry_interrupted_job())

    def test_cluster_submission_and_polling_are_explicit_and_persisted(self):
        # This test drives the progress reader explicitly. A timer read of
        # the previous snapshot could otherwise race the second update.
        self.window._progress_timer.stop()
        self.dataset()
        progress_path = self.root / "job-progress.json"
        stage = "chunk-job-fixture"
        self.window._dataset.store.write_stage(
            stage, {"volume": np.full((1, 5, 6), 2.25, np.float32)}, {},
        )
        self.window.target_combo.setCurrentText("Cluster")
        self.window.cluster_resources.set_selection("gpu_test", ["h100", "h200"])
        self.window.account_edit.setText("project_test")
        self.window.cpu_spin.setValue(3)
        self.window.gpu_spin.setValue(1)

        self.window.email_check.setChecked(True)
        self.window.email_edit.setText("notify@example.org")

        def submit(recipe_path, run_dir, resources, **kwargs):
            return {
                "kind": "slurm",
                "status": "submitted",
                "recipe_path": str(recipe_path),
                "run_dir": str(run_dir),
                "job_id": "12345",
                "progress_path": str(progress_path),
                "resources": resources,
            }

        self.window.auto_retry_check.setChecked(True)
        self.window.background_retry_check.setChecked(True)
        with mock.patch(
            "neutron_imaging_tools.execution.submit_slurm", side_effect=submit
        ) as start, mock.patch(
            "neutron_imaging_gui.slurm_recovery.schedule_check", return_value="12346"
        ) as check:
            self.window.simulate_reconstruction()
            self.wait_for_task()
        check.assert_called_once()
        self.assertEqual(self.window.jobs[0]["record"]["recovery_job_id"], "12346")
        self.assertFalse(self.window._auto_retries)
        self.assertEqual(start.call_count, 1)
        self.assertEqual(start.call_args.kwargs["mail_user"], "notify@example.org")
        self.assertEqual(start.call_args.args[2]["partition"], "gpu_test")
        self.assertEqual(start.call_args.args[2]["gpu_types"], ["h100", "h200"])
        self.assertEqual(start.call_args.args[2]["account"], "project_test")
        self.assertEqual(start.call_args.args[2]["cpus"], 3)
        progress_path.write_text(json.dumps({
            "fraction": 0.35, "message": "RWLS iteration 1/4", "blocks": [[stage, 3, 4]],
        }))
        with mock.patch(
            "neutron_imaging_tools.execution.poll_slurm", return_value={"state": "RUNNING"}
        ) as poll:
            self.window._poll_jobs()
            self.wait_for_task()
        poll.assert_called_once_with("12345")
        self.assertEqual(self.window.jobs[0]["status"], "RUNNING")
        self.assertEqual(self.window.job_table.cellWidget(0, 3).value(), 35)
        self.assertIn("iteration 1/4", self.window.live_status.text())
        self.assertEqual(self.window.live_progress.value(), 350)
        progress_path.write_text(json.dumps({
            "fraction": 0.351, "message": "Slices 3:4 · LEAP RWLS iteration 2/4",
            "blocks": [[stage, 3, 4]],
        }))
        self.window._poll_progress()
        self.wait_for_widget(lambda: self.window._progress_task is None, self.window.live_status)
        self.assertIn("iteration 2/4", self.window.live_status.text())
        self.assertEqual(self.window.live_progress.value(), 351)
        self.assertEqual(self.window.live_progress.text(), "35.1%")
        self.assertFalse(self.window.simulate_button.isEnabled())
        self.window.set_stage("Dataset", "Radiography")
        self.assertLess(self.window.live_progress.value(), 0)
        self.window.set_stage("Run", "Tomography")
        self.assertIn("iteration 2/4", self.window.live_status.text())
        self.window.job_table.setCurrentCell(0, 0)
        self.window._show_running_slices()
        viewer = self.window._progress_slices[str(progress_path)]
        self.assertEqual(viewer.row.value(), 3)
        np.testing.assert_allclose(viewer.canvas.image, np.full((5, 6), 2.25))
        viewer.close()
        self.window.jobs[0]["started"] = time.time() - 11 * 3600
        self.window.jobs[0]["elapsed"] = 11 * 3600
        self.window._refresh_jobs()
        self.assertEqual(self.window.job_table.item(0, 4).text(), "00:00")
        with mock.patch("neutron_imaging_tools.execution.poll_slurm", side_effect=[
            {"state": "RUNNING", "elapsed_seconds": 3990},
            {"state": "PENDING", "elapsed_seconds": 0},
            {"state": "RUNNING", "elapsed_seconds": 18},
        ]):
            for expected in ("1:06:30", "00:00", "00:18"):
                self.window._poll_jobs()
                self.wait_for_task()
                self.assertEqual(self.window.job_table.item(0, 4).text(), expected)
        self.window.set_stage("Run", "Tomography")
        self.window.session_path = self.root / "cluster.json"
        self.assertTrue(self.window.save_workspace())
        self.assertNotIn("notify@example.org", Path(self.window.session_path).read_text())
        self.assertTrue(self.window.open_session_path(self.root / "cluster.json"))
        self.wait_for_task()
        self.assertEqual(self.window.stage, "Run")
        self.assertEqual(self.window.jobs[0]["record"]["job_id"], "12345")
        self.assertEqual(self.window.job_table.item(0, 4).text(), "00:18")
        self.assertEqual(self.window.account_edit.text(), "project_test")

    def test_reopen_discovers_external_reconstruction_and_saved_slices(self):
        self.dataset()
        w = self.window
        w.set_stage("Run", "Tomography")
        run = Path(w._real_run_dir)
        w.session_path = self.root / "before-submission.json"
        self.assertTrue(w.save_workspace())
        project = w.session_path

        attempt = run / "attempts" / "slurm-replacement"
        attempt.mkdir(parents=True)
        recipe = w._recipe()
        recipe["output"]["directory"] = str(run)
        (attempt / "recipe.json").write_text(json.dumps(recipe))
        record = {
            "kind": "slurm", "status": "submitted", "until": "reconstruct",
            "job_id": "33893024", "submitted": "2026-12-21T04:02:22+00:00",
            "run_dir": str(run), "status_path": str(attempt / "status.json"),
            "recipe_path": str(attempt / "recipe.json"),
            "progress_path": str(attempt / "progress.json"),
        }
        (attempt / "status.json").write_text(json.dumps(record))

        self.assertTrue(w.open_session_path(project))
        self.wait_for_task()
        self.assertEqual(w.jobs, [])
        self.assertTrue(w.refresh_jobs_button.isEnabled())
        with mock.patch(
            "neutron_imaging_tools.execution.poll_slurm", return_value={"state": "PENDING"}
        ):
            w._poll_jobs()
            self.wait_for_task()
            self.assertEqual(len(w.jobs), 1)
            self.assertEqual(w.jobs[0]["status"], "PENDING")
            self.assertEqual(w.job_table.item(0, 4).text(), "00:00")
            self.assertIn("33893024", w.job_table.item(0, 0).text())
            self.assertEqual(w.job_table.currentRow(), 0)
            w._poll_jobs()
            self.wait_for_task()
            self.assertEqual(len(w.jobs), 1)

        w._show_running_slices()
        view = w._progress_slices[record["progress_path"]]
        stage = "chunk-replacement-fixture"
        w._dataset.store.write_stage(stage, {"volume": np.full((2, 5, 6), 3.5, np.float32)}, {})
        (attempt / "progress.json").write_text(json.dumps({
            "fraction": 0.2, "message": "Saved chunk", "blocks": [[stage, 3, 5]],
        }))
        w._poll_progress()
        self.wait_for_widget(lambda: w._progress_task is None, w.live_status)
        self.assertEqual(view.row.value(), 4)
        np.testing.assert_allclose(view.canvas.image, np.full((5, 6), 3.5))
        view.close()
        self.assertTrue(w.save_workspace())
        self.assertEqual(len(json.loads(project.read_text())["execution_jobs"]), 1)

    def test_completed_volume_export_uses_its_checkpoint_provenance(self):
        from neutron_imaging_gui.export_dialogs import CurrentImageExportDialog
        from neutron_imaging_gui.volume_export_dialog import VolumeExportDialog

        self.dataset()
        store = self.window._dataset.store
        store.write_stage(
            "attenuation-test",
            {"projections": np.ones((12, 24, 32), np.float32)},
            {},
            parent="preprocessed",
        )
        metadata = {
            "geometry": {"center": 14.25, "roll_deg": 0.1},
            "reconstruction": {"method": "FBP", "backend": "leap", "z_range": [3, 7]},
            "axes": ["z", "y", "x"],
            "units": "inverse_mm",
            "voxel_spacing_mm": [0.2, 0.1, 0.1],
            "index_origin": [3, 0, 0],
            "world_origin_mm": [0.6, -1.6, -1.6],
        }
        selected_volume = np.full((4, 32, 32), 2.5, np.float32)
        selected_volume[3].fill(7.5)
        store.write_stage(
            "reconstruction-test",
            {"volume": selected_volume},
            metadata,
            parent="attenuation-test",
        )
        store.write_stage(
            "reconstruction-newer",
            {"volume": np.full((4, 32, 32), 3.5, np.float32)},
            {**metadata, "geometry": {"center": 16.0, "roll_deg": 0}},
            parent="attenuation-test",
        )
        self.window.open_checkpoint(self.window._real_run_dir)
        self.wait_for_task()
        self.window.set_stage("Results", "Tomography")
        self.wait_for_volume_slices()
        np.testing.assert_allclose(self.window.volume_panel.canvases[0].image, 3.5)
        iterator = QtWidgets.QTreeWidgetItemIterator(self.window.project_tree)
        older = None
        while iterator.value() is not None:
            item = iterator.value()
            if item.data(0, QtCore.Qt.UserRole) == ("reconstruction_stage", "reconstruction-test"):
                older = item
                break
            iterator += 1
        self.assertIsNotNone(older)
        self.assertIn("GiB on disk", older.toolTip(0))
        self.assertIn("Source checkpoint", older.toolTip(0))
        self.window._project_selected(older, 0)
        self.wait_for_task()
        self.wait_for_volume_slices()
        np.testing.assert_allclose(self.window.volume_panel.canvases[0].image, 2.5)
        self.window.volume_panel.set_indices(1, 9, 11)
        self.window.volume_panel.levels.set_percentiles(5, 95)
        self.window.volume_panel.levels.set_colormap("magma")
        self.window.volume_panel.levels.set_gamma(1.7)
        self.window.volume_panel.drag_crosshairs.setChecked(True)
        self.window.session_path = self.root / "selected-volume.json"
        self.assertTrue(self.window.save_workspace())
        self.assertTrue(self.window.open_session_path(self.root / "selected-volume.json"))
        self.wait_for_task()
        self.wait_for_volume_slices()
        self.assertEqual(self.window._dataset.reconstruction_stage, "reconstruction-test")
        self.assertEqual(self.window.stage, "Results")
        self.assertEqual(self.window.volume_panel.indices, (1, 9, 11))
        self.assertEqual(self.window.volume_panel.levels.percentiles, (5, 95))
        self.assertEqual(self.window.volume_panel.levels.colormap, "magma")
        self.assertEqual(self.window.volume_panel.levels.gamma, 1.7)
        self.assertTrue(self.window.volume_panel.drag_crosshairs.isChecked())
        np.testing.assert_allclose(self.window.volume_panel.canvases[0].image, 2.5)
        self.window.set_stage("Results", "Tomography")
        self.window.center_spin.setValue(12)
        target = self.root / "axial.tif"
        with mock.patch.object(CurrentImageExportDialog, "exec_", self.export_to(target)):
            self.window.volume_panel.set_indices(z=3)
            np.testing.assert_array_equal(self.window.volume_panel.canvases[0].image, selected_volume[1])
            self.window.export_volume_slice()
            self.assertIsNotNone(self.window._live_task)
            self.window.volume_panel.set_indices(z=0)
            self.wait_for_task()
        np.testing.assert_array_equal(tifffile.imread(target), selected_volume[3])
        with tifffile.TiffFile(target) as saved:
            provenance = json.loads(saved.pages[0].description)
        self.assertEqual(provenance["checkpoint_stage"], "reconstruction-test")
        self.assertEqual(provenance["reconstruction_metadata"]["geometry"]["center"], 14.25)
        self.assertEqual(provenance["slice_index"], 3)
        self.assertEqual(provenance["slice_acquisition_index"], 6)
        self.assertEqual(provenance["voxel_spacing_mm"], [0.2, 0.1, 0.1])

        protected = store.stage_path("reconstruction-test") / "protected.tif"
        self.wait_for_volume_slices()
        with mock.patch.object(CurrentImageExportDialog, "exec_", self.export_to(protected)):
            self.window.export_volume_slice()
        self.assertFalse(protected.exists())
        self.assertIn("immutable checkpoints", self.window.live_status.text())

        styled = self.root / "axial.pdf"
        with mock.patch.object(CurrentImageExportDialog, "exec_", self.export_to(styled, "pdf_styled")):
            self.window.export_volume_slice()
        self.assertTrue(styled.read_bytes().startswith(b"%PDF"))

        self.assertTrue(self.window.export_volume_stack_button.isEnabled())
        stack = self.root / "volume.tif"
        with mock.patch.object(VolumeExportDialog, "exec_", self.export_to(stack, "tiff")):
            self.window.export_volume_stack_button.click()
            self.wait_for_task()
        with tifffile.TiffFile(stack) as exported:
            np.testing.assert_array_equal(exported.asarray(), self.window._dataset.volume[:])
            metadata = json.loads(exported.pages[0].description)
        self.assertEqual(metadata["source_stage"], "reconstruction-test")
        self.assertEqual(metadata["volume_index_origin"], [3, 0, 0])

        calibrated = self.root / "volume-calibrated.ome.tif"
        choose_calibrated = self.export_to(calibrated, "ome-tiff", "deflate")

        def accept_calibrated(dialog):
            self.assertIn("X 100 · Y 100 · Z 200 µm", [
                label.text() for label in dialog.findChildren(QtWidgets.QLabel)
            ])
            return choose_calibrated(dialog)

        with mock.patch.object(VolumeExportDialog, "exec_", accept_calibrated):
            self.window.export_volume_stack_button.click()
            self.wait_for_task()
        with tifffile.TiffFile(calibrated) as exported:
            np.testing.assert_array_equal(exported.asarray(), self.window._dataset.volume[:])
            self.assertEqual(exported.pages[0].compression.name, "DEFLATE")
            self.assertIn('PhysicalSizeZ="200.0"', exported.ome_metadata)

    def test_crop_box_saves_selected_voxels_and_reopens_in_results(self):
        from neutron_imaging_gui.export_dialogs import CurrentImageExportDialog

        self.dataset()
        w = self.window
        original = np.arange(7 * 12 * 14, dtype=np.float32).reshape(7, 12, 14)
        source = "reconstruction-crop-test"
        w._dataset.store.write_stage(
            source, {"volume": original}, {
                "geometry": {"center": 15.5, "roll_deg": 0},
                "reconstruction": {"backend": "leap", "method": "FBP", "z_range": [3, 10]},
                "index_origin": [3, 0, 0], "voxel_spacing_mm": [.2, .12, .1],
                "world_origin_mm": [-.9, -.6, -.7],
            }, parent="attenuation-prepared",
        )
        w.open_checkpoint(w._real_run_dir)
        self.wait_for_task()
        w.set_stage("Results", "Tomography")
        w.volume_panel.set_indices(4, 6, 7)

        w.postprocessing.open_section("crop")
        editor = w.postprocessing._panels["crop"]
        self.assertIs(editor.window(), w)
        self.wait_for_volume_slices(editor.viewer)
        self.assertFalse(editor.save_button.isEnabled())
        for canvas, bounds in zip(editor.viewer.canvases, [(0, 0, 14, 12), (0, 0, 12, 7), (0, 0, 14, 7)]):
            self.assertEqual(canvas.roi_bounds(), bounds)
        axial = editor.viewer.canvases[0].roi
        with QtCore.QSignalBlocker(axial):
            axial.setSize((7, 6))
            axial.setPos((2, 3))
        axial.sigRegionChangeFinished.emit(axial)
        editor.fields[0][0].setValue(2)
        editor.fields[0][1].setValue(6)
        self.assertEqual(editor.bounds(), [[2, 6], [3, 9], [2, 9]])
        sagittal = editor.viewer.canvases[1].roi
        self.assertEqual(tuple(sagittal.pos()), (3, 2))
        self.assertEqual(tuple(sagittal.size()), (6, 4))
        self.assertTrue(editor.save_button.isEnabled())
        editor.save_button.click()
        self.wait_for_task()
        self.assertEqual(w.stage, "Postprocess")
        self.assertEqual(w.postprocessing.section, "filter", w.live_status.text())
        self.assertIs(w.postprocessing._panels["filter"].handle, w._dataset)
        w.postprocessing.open_section("compare")
        self.wait_for_volume_slices()
        cropped = original[2:6, 3:9, 2:9]
        stage = w._dataset.reconstruction_stage
        self.assertTrue(stage.startswith("volume-postprocessed-working-"), w.live_status.text())
        self.assertEqual(w.volume_panel.indices, (2, 3, 5))
        np.testing.assert_array_equal(w.volume_panel.canvases[0].image, cropped[2])
        self.assertEqual(w.postprocessing.section, "compare")
        compare = w.postprocessing._panels["compare"]
        self.wait_for_widget(lambda: compare.comparison.canvases[1].image is not None, compare.status)
        self.assertEqual(compare.reference.currentData(), source)
        before, after, difference = (canvas.image for canvas in compare.comparison.canvases)
        np.testing.assert_array_equal(before, cropped[2])
        np.testing.assert_array_equal(after, before)
        np.testing.assert_array_equal(difference, 0)
        np.testing.assert_array_equal(w._dataset.volume[:], cropped)
        np.testing.assert_array_equal(w._dataset.store.open_stage(source)["volume"][:], original)

        w.session_path = self.root / "cropped-workspace.json"
        self.assertTrue(w.save_workspace())
        self.assertTrue(w.open_session_path(w.session_path))
        self.wait_for_task()
        self.wait_for_volume_slices()
        self.assertEqual(w._dataset.reconstruction_stage, stage)
        self.assertEqual(w.stage, "Results")
        self.assertEqual(w.postprocessing.section, "compare")
        self.assertEqual(w.volume_panel.indices, (2, 3, 5))
        self.assertEqual(w._dataset.volume_index_origin, (5, 3, 2))
        np.testing.assert_allclose(w._dataset.volume_world_origin_mm, [-.5, -.24, -.5])
        output = self.root / "crop-axial.tif"
        with mock.patch.object(CurrentImageExportDialog, "exec_", self.export_to(output)):
            w.export_volume_slice()
        with tifffile.TiffFile(output) as exported:
            np.testing.assert_array_equal(exported.asarray(), cropped[2])
            metadata = json.loads(exported.pages[0].description)
        self.assertEqual(metadata["slice_acquisition_index"], 7)
        self.assertAlmostEqual(metadata["slice_position_mm"], -.1)
        self.assertEqual(metadata["checkpoint_stage"], stage)
        self.assertEqual(metadata["reconstruction_metadata"]["volume_crop"]["source_stage"], source)

        for name, array in ((source, original), (stage, cropped)):
            iterator = QtWidgets.QTreeWidgetItemIterator(w.project_tree)
            while iterator.value() is not None:
                item = iterator.value()
                if item.data(0, QtCore.Qt.UserRole) == ("reconstruction_stage", name):
                    break
                iterator += 1
            self.assertIsNotNone(iterator.value())
            w._project_selected(iterator.value(), 0)
            self.wait_for_task()
            self.assertEqual(w._dataset.reconstruction_stage, name)
            np.testing.assert_array_equal(w._dataset.volume[:], array)

        from scipy.ndimage import gaussian_filter

        w.postprocessing.open_section("rings")
        self.assertEqual(w.postprocessing._panels["rings"].method.currentData(), "ring")
        w.postprocessing.open_section("filter")
        denoise = w.postprocessing._panels["filter"]
        self.assertIs(denoise.window(), w)
        self.assertGreaterEqual(denoise.method.findData("bm3d_cpu"), 0)
        self.assertGreaterEqual(denoise.method.findData("tv"), 0)
        self.assertFalse(denoise.save_button.isEnabled())
        denoise.preview_button.click()
        self.wait_for_widget(denoise.save_button.isEnabled, denoise.status)
        before, after, difference = (canvas.image for canvas in denoise.canvases)
        np.testing.assert_array_equal(before, cropped[denoise.slice_index])
        np.testing.assert_array_equal(difference, after - before)
        denoise.analyze_button.click()
        self.assertEqual(w.postprocessing.section, "analyze")
        analysis = w.postprocessing._panels["analyze"]
        self.assertIs(analysis.window(), w)
        self.wait_for_widget(lambda: analysis.axial.image is not None, analysis.status)
        np.testing.assert_array_equal(analysis.axial.image, after)
        w.postprocessing.open_section("filter")
        denoise.save_button.click()
        self.wait_for_task()
        filtered = w._dataset.reconstruction_stage
        self.assertEqual(w.postprocessing.section, "rings", w.live_status.text())
        self.assertEqual(filtered, stage)
        self.assertEqual(w._dataset.volume_metadata["volume_postprocessing"]["source_stage"], source)
        np.testing.assert_allclose(w._dataset.volume[:], gaussian_filter(cropped, (0, 1, 1)))
        self.assertEqual(len(w._dataset.volume_metadata["volume_workflow"]["history"]), 2)
        self.assertEqual([s["name"] for s in w._dataset.store.list_stages() if "volume" in s["arrays"]],
                         sorted([source, stage]))
        w.session_path = self.root / "filtered-workspace.json"
        self.assertTrue(w.save_workspace())
        self.assertTrue(w.open_session_path(w.session_path))
        self.wait_for_task()
        self.assertEqual(w._dataset.reconstruction_stage, filtered)
        self.assertEqual(w.postprocessing.section, "rings")
        self.assertEqual(w.stage, "Postprocess")
        self.assertIn("Filtered cropped reconstruction · Gaussian", w.volume_panel.notice.text())
        self.assertEqual(w._dataset.volume_index_origin, (5, 3, 2))
        np.testing.assert_allclose(w._dataset.volume[:], gaussian_filter(cropped, (0, 1, 1)))
        w.postprocessing.open_section("export")
        self.assertIs(w.export_volume_stack_button.window(), w)
        self.assertTrue(w.export_volume_stack_button.isVisibleTo(w))
        path = w.session_path
        self.assertTrue(w.save_workspace())
        w.close()
        self.window = LiveWorkspaceWindow(session_path=path)
        self.app.processEvents()
        self.wait_for_task()
        self.assertEqual(self.window._dataset.reconstruction_stage, filtered)
        self.assertEqual(self.window.stage, "Results")
        self.assertEqual(self.window.postprocessing.section, "export")

    def _postprocessing_input(self):
        self.dataset()
        w = self.window
        source = "reconstruction-reprocess"
        original = np.arange(7 * 12 * 14, dtype=np.float32).reshape(7, 12, 14)
        w._dataset.store.write_stage(
            source, {"volume": original}, {
                "geometry": {"center": 15.5, "roll_deg": 0},
                "reconstruction": {"backend": "leap", "method": "FBP", "z_range": [0, 7]},
                "voxel_spacing_mm": [.2, .12, .1],
            }, parent="attenuation-prepared",
        )
        w.open_checkpoint(w._real_run_dir)
        self.wait_for_task()
        w.set_stage("Results", "Tomography")
        return original, source

    def test_postprocessing_steps_use_one_working_volume_through_compare(self):
        from scipy.ndimage import gaussian_filter
        from neutron_imaging_gui.volume_postprocessing import _plane_filter

        original, source = self._postprocessing_input()
        w = self.window
        tools = w.postprocessing
        tools.open_section("crop")
        crop = tools._panels["crop"]
        crop.set_bounds([[1, 6], [1, 11], [1, 13]])
        crop.save_button.click()
        self.wait_for_task()
        working = w._dataset.reconstruction_stage
        expected = original[1:6, 1:11, 1:13]
        for step, target in (("filter", "rings"), ("rings", "compare")):
            self.assertEqual(tools.section, step, w.live_status.text())
            panel = tools._panels[step]
            panel.preview_button.click()
            self.wait_for_widget(panel.save_button.isEnabled, panel.status)
            np.testing.assert_allclose(panel.canvases[0].image, expected[panel.slice_index])
            if step == "filter":
                expected = gaussian_filter(expected, (0, 1, 1))
            else:
                self.assertIn("Compare", panel.skip_button.toolTip())
                ring = _plane_filter(expected.shape[1:], w._dataset.volume_spacing_mm[1:], "ring",
                                     panel.settings()["parameters"])
                expected = np.stack([ring(plane) for plane in expected])
            panel.save_button.click()
            self.wait_for_task()
            self.assertEqual(tools.section, target, w.live_status.text())
            self.assertEqual(w._dataset.reconstruction_stage, working)
            np.testing.assert_allclose(w._dataset.volume[:], expected)
        self.assertEqual(w.stage, "Results")
        store = w._dataset.store
        self.assertEqual({s["name"] for s in store.list_stages() if "volume" in s["arrays"]}, {source, working})
        np.testing.assert_array_equal(store.open_stage(source)["volume"][:], original)
        history = w._dataset.volume_metadata["volume_workflow"]["history"]
        self.assertEqual([list(item["steps"]) for item in history], [["crop"], ["filter"], ["rings"]])

    def test_close_postprocessing_cancels_preview_and_waits_without_blocking_qt(self):
        self._postprocessing_input()
        w = self.window
        w.setAttribute(QtCore.Qt.WA_DeleteOnClose, False)
        w.show()
        w.set_stage("Postprocess", "Tomography")
        w.postprocessing.open_section("crop")
        w.postprocessing.open_section("filter")
        panel = w.postprocessing._panels["filter"]
        entered, release = threading.Event(), threading.Event()

        def delayed(*args, cancel_event, **kwargs):
            entered.set()
            release.wait(5)
            raise RuntimeError("Preview stopped")

        with mock.patch("neutron_imaging_gui.volume_postprocessing.preview_volume_postprocessing", delayed), \
                mock.patch.object(w, "_confirm_discard", return_value=True) as confirm:
            panel.preview_button.click()
            try:
                self.wait_for_widget(entered.is_set, panel.status)
                task = panel._task
                self.assertFalse(w.close())
                self.assertTrue(task.cancel.is_set())
                self.assertFalse(release.is_set())
                self.assertIsNotNone(w._dataset)
                self.assertTrue(w._close_retry.isActive())
            finally:
                release.set()
            self.wait_for_widget(lambda: not w.isVisible(), w.live_status)
            confirm.assert_called_once()
        self.assertIsNone(w._dataset)
        self.assertFalse(w.postprocessing._panels)

    def test_postprocessing_actions_share_preprocessing_dock(self):
        self._postprocessing_input()
        w = self.window
        w.resize(1200, 760)
        w.show()
        tools = w.postprocessing
        tools.open_section("overview")
        self.assertTrue(w.inspector_dock.isAncestorOf(tools._panels["overview"].run_button))
        for key in ("crop", "filter", "rings"):
            tools.open_section(key)
            self.app.processEvents()
            panel = tools._panels[key]
            self.assertTrue(w.inspector.isAncestorOf(panel.controls))
            self.assertTrue(panel.controls.isVisible())
            row = (panel.preview_button, panel.save_button, panel.skip_button)
            for control in row:
                self.assertTrue(w.inspector_dock.isAncestorOf(control))
                self.assertTrue(control.isVisible())
                self.assertTrue(w.rect().contains(control.mapTo(w, control.rect().center())))
            self.assertEqual(len({control.y() for control in row}), 1)
            self.assertLess(row[0].x(), row[1].x())
            self.assertLess(row[1].x(), row[2].x())
            panel.add_button.click()
            self.assertTrue(tools._panels["overview"].enabled_steps[key].isChecked())
            self.assertFalse(panel.save_button.isVisible())
        tools.open_section("view")
        self.assertTrue(w.inspector_column.isHidden())
        w.set_stage("Prepare", "Tomography")
        self.assertTrue(w.prepare_review.dock.isVisible())
        self.assertFalse(tools._panels["overview"].run_button.isVisible())

    def test_bm4d_preview_reports_completed_blocks_to_status_bar(self):
        from neutron_imaging_gui.volume_postprocessing import postprocessing_capabilities

        if not postprocessing_capabilities()["bm4d"]["available"]:
            self.skipTest("Optional BM4D is not installed")
        data, _ = self._postprocessing_input()
        w = self.window
        w.set_stage("Postprocess", "Tomography")
        w.postprocessing.open_section("filter")
        panel = w.postprocessing._panels["filter"]
        panel.method.setCurrentIndex(panel.method.findData("bm4d"))
        advance, finish = threading.Event(), threading.Event()

        def preview(handle, index, settings, *, progress, cancel_event):
            progress(0., "BM4D preview · block 1 of 4")
            advance.wait(10)
            progress(.25, "BM4D preview · block 2 of 4")
            finish.wait(10)
            return data[index], data[index], 1

        bar = w.live_progress
        with mock.patch("neutron_imaging_gui.volume_postprocessing.preview_volume_postprocessing", preview):
            try:
                panel.preview_button.click()
                self.wait_for_widget(lambda: "block 1" in w.live_status.text(), panel.status)
                self.assertEqual(bar.maximum(), 0)
                advance.set()
                self.wait_for_widget(lambda: "block 2" in w.live_status.text(), panel.status)
                self.assertEqual(bar.value() / bar.maximum(), .25)
                self.assertIn("Estimating", bar.toolTip())
            finally:
                advance.set()
                finish.set()
            self.wait_for_widget(lambda: panel.preview_image is not None, panel.status)
        self.assertEqual(bar.value(), bar.maximum())
        self.assertEqual(bar.format(), "%p%")
        w._showing_job = object()
        try:
            w._show_preview_progress(.5, "BM4D preview · block 3 of 4")
            self.assertEqual(bar.value(), bar.maximum())
        finally:
            w._showing_job = None

    def test_bm4d_only_in_volume_denoise_and_cluster_script(self):
        import subprocess
        from neutron_imaging_gui.volume_postprocessing import postprocessing_capabilities
        from neutron_imaging_gui.postprocessing_jobs import submit_plan

        if not postprocessing_capabilities()["bm4d"]["available"]:
            self.skipTest("Optional BM4D is not installed")
        _, source = self._postprocessing_input()
        w = self.window
        w.set_stage("Postprocess", "Tomography")
        overview = w.postprocessing._panels["overview"]
        overview.edit("filter")
        panel = w.postprocessing._panels["filter"]
        panel.method.setCurrentIndex(panel.method.findData("bm4d"))
        self.assertTrue(panel.bm4d_note.isVisibleTo(w))
        panel.auto_noise.setChecked(False)
        panel.noise.setValue(0.4)
        panel.bm3d_strength.setValue(1.2)
        panel.add_button.click()
        overview.edit("crop")
        crop = w.postprocessing._panels["crop"]
        crop.set_bounds([[0, 3], [1, 11], [1, 13]])
        crop.add_button.click()
        self.assertFalse(overview.run_button.isEnabled())
        self.assertIn("3D volume", overview.status.text())
        overview.edit("crop")
        crop.set_bounds([[1, 6], [1, 11], [1, 13]])
        crop.add_button.click()
        self.assertTrue(overview.run_button.isEnabled(), overview.status.text())
        plan = dict(steps=overview.steps, source_stage=source,
                    source_identity=w._dataset.store.manifest(source)["identity"])
        with mock.patch("neutron_imaging_gui.postprocessing_jobs.subprocess.run",
                        return_value=mock.Mock(returncode=0, stdout="12345")):
            record = submit_plan(w._real_run_dir, plan, w._resources())
        subprocess.run(["bash", record["script_path"]], check=True, timeout=90)
        stage = json.loads(Path(record["recipe_path"]).with_name("result.json").read_text())["reconstruction_stage"]
        saved = w._dataset.store.open_stage(stage, verify_data=True)
        self.assertEqual(saved["volume"].shape, (5, 10, 12))
        operation = saved.attrs["metadata"]["volume_postprocessing"]
        self.assertEqual(operation["steps"]["filter"], {
            "method": "bm4d", "parameters": {"sigma": .4, "strength": 1.2}})
        self.assertIn("bm4d", operation)
        panel.method.setCurrentIndex(0)
        overview.restore_steps(operation["steps"])
        self.assertEqual(panel.method.currentData(), "bm4d")
        self.assertEqual(panel.settings()["parameters"], {"sigma": .4, "strength": 1.2})

    def test_rejected_postprocessing_submission_keeps_scheduler_message(self):
        from neutron_imaging_gui.postprocessing_jobs import submit_plan

        plan = {"working_identity": None, "steps": {}}
        rejected = mock.Mock(returncode=1, stderr="Invalid account for test@example.org")
        with mock.patch("neutron_imaging_gui.postprocessing_jobs.subprocess.run", return_value=rejected):
            with self.assertRaisesRegex(RuntimeError, "Invalid account"):
                submit_plan(self.root, plan, self.window._resources(), mail_user="test@example.org")
        details, = self.root.glob("attempts/postprocess-*/submission-error.json")
        self.assertNotIn("test@example.org", details.read_text())
        self.assertEqual(json.loads(details.read_text())["resources"]["gpus"], 0)

    def test_postprocessing_overview_runs_selected_steps_and_submits_frozen_plan(self):
        from scipy.ndimage import gaussian_filter
        import subprocess

        original, source = self._postprocessing_input()
        w = self.window
        tools = w.postprocessing
        w.set_stage("Run", "Tomography")
        w.stage_docks.continue_buttons["Run"].click()
        self.assertEqual(tools.section, "view")
        w.set_stage("Postprocess", "Tomography")
        self.assertEqual(tools.section, "overview")
        overview = tools._panels["overview"]
        self.assertFalse(overview.run_button.isEnabled())
        overview.edit("filter")
        tools._panels["filter"].sigma.setValue(1.5)
        tools.open_section("overview")
        overview.edit("crop")
        tools.open_section("overview")
        self.assertFalse(overview.run_button.isEnabled())
        tools.open_section("crop")
        tools._panels["crop"].set_bounds([[2, 6], [3, 9], [2, 9]])
        tools.open_section("overview")
        self.assertTrue(overview.run_button.isEnabled(), overview.status.text())
        overview.run_button.click()
        self.wait_for_task()
        self.assertEqual(tools.section, "compare", w.live_status.text())
        cropped = w._dataset.reconstruction_stage
        np.testing.assert_allclose(w._dataset.volume[:], gaussian_filter(original[2:6, 3:9, 2:9], (0, 1.5, 1.5)))
        self.assertEqual(w._dataset.volume_metadata["volume_crop"]["source_stage"], source)
        self.assertEqual(w._dataset.volume_metadata["volume_postprocessing"]["source_stage"], source)
        self.assertFalse(any(entry["name"].startswith("volume-crop-") for entry in w._dataset.store.list_stages()))
        tools._panels["compare"].reprocess_button.click()
        self.wait_for_task()
        self.assertEqual(w._dataset.reconstruction_stage, source)
        self.assertEqual(tools.section, "overview")
        overview = tools._panels["overview"]
        self.assertEqual(overview.steps["crop"], [[2, 6], [3, 9], [2, 9]])
        self.assertEqual(overview.steps["filter"]["parameters"], {"sigma": 1.5})
        overview.run_button.click()
        self.wait_for_task()
        self.assertEqual(w._dataset.reconstruction_stage, cropped)
        tools.open_section("overview")
        overview = tools._panels["overview"]
        overview.enabled_steps["rings"].setChecked(True)
        self.assertFalse(overview.run_button.isEnabled())
        self.assertIn("radial coverage", overview.status.text())
        tools.open_section("rings")
        tools._panels["rings"].center_x.setValue(3)
        tools.open_section("overview")
        from neutron_imaging_gui.cluster_resources import parse_sinfo_output
        w._cluster_discovered = False
        with mock.patch("neutron_imaging_gui.live_workspace.discover_cluster_resources",
                        return_value=parse_sinfo_output("normal*|(null)")):
            overview.target.setCurrentText("Cluster")
            self.wait_for_widget(lambda: w._cluster_task is None, w.live_status)
        self.assertEqual(overview.partition.itemText(0), "normal")
        overview.partition.setCurrentIndex(0)
        overview.cpu_spin.setValue(3)
        overview.memory_spin.setValue(13)
        overview.email_check.setChecked(True)
        overview.email_edit.setText("test@example.org")
        self.assertEqual(overview.run_button.text(), "Submit all steps to cluster")
        from neutron_imaging_gui.volume_export_dialog import VolumeExportDialog

        exported = self.root / "finished-volume.ome.tif"
        overview.export_when_complete.setChecked(True)
        with mock.patch.object(VolumeExportDialog, "exec_", self.export_to(exported, "ome-tiff", "deflate")), \
                mock.patch("neutron_imaging_gui.postprocessing_jobs.subprocess.run",
                        return_value=mock.Mock(returncode=0, stdout="12345;test")) as submit:
            overview.run_button.click()
            self.wait_for_task()
        self.assertTrue(w.jobs, w.live_status.text())
        for arg in ("sbatch", "--partition=normal", "--cpus-per-task=3", "--mem=13G",
                    "--mail-user=test@example.org", "--mail-type=BEGIN,END,FAIL"):
            self.assertIn(arg, submit.call_args.args[0])
        record = w.jobs[-1]["record"]
        self.assertEqual(record["job_id"], "12345")
        self.assertEqual(record["resources"]["gpus"], 0)
        recipe = Path(record["recipe_path"])
        self.assertNotIn("test@example.org", recipe.read_text())
        self.assertEqual(json.loads(recipe.read_text())["steps"]["rings"]["memory_gb"], 13)
        self.assertEqual(json.loads(recipe.read_text())["source_stage"], cropped)
        self.assertEqual(json.loads(recipe.read_text())["export"], {
            "destination": str(exported), "format_name": "ome-tiff", "compression": "deflate",
        })
        subprocess.run(["bash", record["script_path"]], check=True, timeout=90)
        self.assertEqual(json.loads(recipe.with_name("result.json").read_text())["export_path"], str(exported))
        self.assertEqual(w._read_job_progress(record)["fraction"], 1)
        with mock.patch("neutron_imaging_tools.execution.poll_slurm", return_value={"state": "COMPLETED"}):
            w._poll_jobs()
            self.wait_for_widget(lambda: w._poll_task is None, w.live_status)
            self.wait_for_task()
        self.assertEqual(w._dataset.volume_metadata["volume_postprocessing"]["source_stage"], source)
        self.assertEqual(w._dataset.reconstruction_stage, cropped)
        self.assertEqual(len(w._dataset.volume_metadata["volume_workflow"]["history"]), 2)
        self.assertEqual(w._dataset.volume_metadata["volume_postprocessing"]["method"], "ring")
        np.testing.assert_array_equal(tifffile.imread(exported), w._dataset.volume[:])

    def test_postprocessing_reprocess_uses_saved_input_and_settings(self):
        from scipy.ndimage import gaussian_filter

        original, source = self._postprocessing_input()
        w = self.window
        tools = w.postprocessing
        tools.open_section("filter")
        panel = tools._panels["filter"]
        self.assertEqual(panel.preview_button.text(), "Preview")
        self.assertEqual(panel.save_button.text(), "Process all")
        panel.sigma.setValue(1.5)
        panel.preview_button.click()
        self.wait_for_widget(panel.save_button.isEnabled, panel.status)
        panel.save_button.click()
        self.wait_for_task()
        first = w._dataset.reconstruction_stage
        self.assertEqual(tools.section, "rings", w.live_status.text())
        with mock.patch.object(QtWidgets.QInputDialog, "getText", return_value=("Trial 1", True)):
            tools.save_as()
            self.wait_for_task()
        tools.open_section("compare")
        tools._panels["compare"].reprocess_button.click()
        self.wait_for_task()
        self.assertEqual(w._dataset.reconstruction_stage, source)
        panel = tools._panels["filter"]
        self.assertEqual(panel.sigma.value(), 1.5)
        self.assertFalse(panel.save_button.isEnabled())
        panel.sigma.setValue(2)
        panel.preview_button.click()
        self.wait_for_widget(panel.save_button.isEnabled, panel.status)
        panel.save_button.click()
        self.wait_for_task()
        second = w._dataset.reconstruction_stage
        np.testing.assert_allclose(w._dataset.volume[:], gaussian_filter(original, (0, 2, 2)))
        self.assertEqual(first, second)
        saved = w._backend().open_dataset(w._real_run_dir, reconstruction_stage="volume-postprocessed-saved-Trial 1")
        np.testing.assert_allclose(saved.volume[:], gaussian_filter(original, (0, 1.5, 1.5)))
        saved.volume.store.close()
        tools.open_section("compare")
        tools._panels["compare"].next_button.click()
        tools._panels["rings"].skip_button.click()
        self.assertEqual(tools.section, "compare")
        tools.open_section("crop")
        crop = tools._panels["crop"]
        bounds = [[2, 6], [3, 9], [2, 9]]
        crop.set_bounds(bounds)
        crop.preview_button.click()
        self.assertEqual(crop.viewer.native_indices(), (4, 6, 5))
        crop.save_button.click()
        self.wait_for_task()
        self.assertEqual(tools.section, "filter")
        tools.open_section("overview")
        overview = tools._panels["overview"]
        self.assertEqual(overview.history.count(), 2)
        overview.reprocess_button.click()
        self.wait_for_task()
        self.assertEqual(w._dataset.reconstruction_stage, second)
        self.assertEqual(tools._panels["crop"].bounds(), bounds)
        np.testing.assert_allclose(w._dataset.volume[:], gaussian_filter(original, (0, 2, 2)))

    def test_project_checkpoint_sizes_and_geometry_cache_deletion(self):
        self.dataset()
        w = self.window
        store = w._dataset.store
        run = w._real_run_dir
        removable = "attenuation-aaaaaaaaaaaaaaaa"
        protected = "attenuation-bbbbbbbbbbbbbbbb"
        for name, center in ((removable, 14.0), (protected, 15.0)):
            store.write_stage(name, {
                "projections": np.ones(w._dataset.shape, np.float32),
                "angles_deg": w._dataset.angles_deg,
            }, {"geometry": {"center": center, "roll_deg": 0.0}}, parent="preprocessed")
        store.write_stage("chunk-protected", {"volume": np.ones((1, 4, 4), np.float32)},
                          {}, parent=protected)
        geometry = deepcopy(w.session["geometry"])

        def item_for(name):
            iterator = QtWidgets.QTreeWidgetItemIterator(w.project_tree)
            while iterator.value() is not None:
                item = iterator.value()
                if item.data(0, QtCore.Qt.UserRole) == ("preparation_stage", (run, name)):
                    return item
                iterator += 1
            return None

        w._rebuild_tree()
        self.assertTrue(w.project_tree.isColumnHidden(1))
        w.project_size_check.setChecked(True)
        self.wait_for_task()
        self.assertFalse(w.project_tree.isColumnHidden(1))
        item = item_for(removable)
        self.assertIsNotNone(item)
        self.assertIn("aaaaaaaa", item.text(0))
        self.assertEqual(item.text(1), w.prepare_review._size(
            w.prepare_review.storage_report["stages"][removable]))
        self.assertIn("on disk", item.toolTip(1))

        with (mock.patch.object(w.project_tree, "itemAt", return_value=item_for(protected)),
              mock.patch.object(QtWidgets.QMenu, "exec_", new=lambda menu, _pos: menu.actions()[0]),
              mock.patch.object(QtWidgets.QMessageBox, "question") as confirm):
            w._project_menu(QtCore.QPoint())
        confirm.assert_not_called()
        self.assertTrue(store.stage_path(protected).exists())

        w._project_selected(item, 0)
        self.assertEqual(w.prepare_review.project_stage, (run, removable))
        with (mock.patch.object(w.project_tree, "itemAt", return_value=item_for(removable)),
              mock.patch.object(QtWidgets.QMenu, "exec_", new=lambda menu, _pos: menu.actions()[0]),
              mock.patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes)):
            w._project_menu(QtCore.QPoint())
        self.wait_for_task()
        self.assertFalse(store.stage_path(removable).exists())
        self.assertIsNone(item_for(removable))
        self.assertTrue(store.stage_path(protected).exists())
        self.assertTrue(store.stage_path("attenuation-prepared").exists())
        self.assertEqual(w.session["geometry"], geometry)
        self.assertIsNone(w.prepare_review.project_stage)
        self.assertNotIn(removable, w.prepare_review.storage_report["stages"])

    def test_volume_comparison_refreshes_after_reference_checkpoint_is_deleted(self):
        self.dataset()
        window = self.window
        store = window._dataset.store
        reference = "reconstruction-reference"
        fallback = "reconstruction-fallback"
        target = "reconstruction-target"
        for name, intensity in ((reference, 4), (fallback, 7), (target, 10)):
            volume = np.full((3, 8, 9), intensity, np.float32)
            if name == fallback:
                volume[2].fill(7.5)
            store.write_stage(name, {"volume": volume}, {"units": "inverse_mm"},
                              parent="attenuation-prepared")
        window.open_checkpoint(window._real_run_dir, reconstruction_stage=target)
        self.wait_for_task()
        window.set_stage("Results", "Tomography")
        window.postprocessing.open_section("compare")
        compare = window.postprocessing._panels["compare"]
        before = compare.comparison.canvases[0]
        self.wait_for_widget(lambda: compare.reference.findData(reference) >= 0, compare.status)
        compare.reference.setCurrentIndex(compare.reference.findData(reference))
        self.wait_for_widget(lambda: before.image is not None and np.all(before.image == 4),
                             compare.status)

        iterator = QtWidgets.QTreeWidgetItemIterator(window.project_tree)
        while iterator.value() is not None:
            if iterator.value().data(0, QtCore.Qt.UserRole) == ("reconstruction_stage", reference):
                break
            iterator += 1
        self.assertIsNotNone(iterator.value())
        with (mock.patch.object(window.project_tree, "itemAt", return_value=iterator.value()),
              mock.patch.object(QtWidgets.QMenu, "exec_", new=lambda menu, _pos: menu.actions()[0]),
              mock.patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes)):
            window._project_menu(QtCore.QPoint())
        self.wait_for_task()
        self.assertFalse(store.stage_path(reference).exists())
        self.assertEqual(window._dataset.reconstruction_stage, target)
        compare = window.postprocessing._panels["compare"]
        self.wait_for_widget(lambda: compare.reference.currentData() == fallback, compare.status)
        self.assertEqual(compare.reference.findData(reference), -1)
        compare.z.setValue(2)
        before, after, difference = compare.comparison.canvases
        self.wait_for_widget(lambda: difference.image is not None and np.all(difference.image == 2.5),
                             compare.status)
        np.testing.assert_array_equal(before.image, 7.5)
        np.testing.assert_array_equal(after.image, 10)

    def test_preparation_summary_reuses_older_branch_with_no_new_submission(self):
        self.dataset()
        window = self.window
        original = window._real_run_dir
        self.assertEqual(window.preparation_action_state()["state"], "prepared")
        window.ring_combo.setCurrentText("Sorting")
        window.prepare_real_dataset()
        self.wait_for_task()
        self.assertNotEqual(window._real_run_dir, original)
        window.ring_combo.setCurrentText("None")
        window.prepare_target_combo.setCurrentText("Cluster")
        self.assertEqual(window.preparation_action_state()["state"], "saved")
        with mock.patch("neutron_imaging_tools.execution.submit_slurm") as submit:
            window.prepare_real_dataset()
            self.wait_for_task()
            submit.assert_not_called()
        self.assertEqual(window._real_run_dir, original)
        self.assertEqual(window.preparation_action_state()["state"], "prepared")
        window.output_edit.setText(str(self.root / "different-destination"))
        self.assertEqual(window.preparation_action_state()["state"], "ready")

    def test_gpu_stripes_can_be_selected_for_cluster_without_local_cuda(self):
        from neutron_imaging_gui.workspace_model import GPU_VO_LABEL

        self.dataset()
        window = self.window
        window._capabilities["advanced"]["vo_gpu"] = {
            "available": False, "error": "No local CUDA device",
        }
        window._update_ring_capabilities()
        index = window.ring_combo.findText(GPU_VO_LABEL)
        self.assertFalse(window.ring_combo.model().item(index).isEnabled())
        window.prepare_gpu_spin.setValue(0)
        window.prepare_target_combo.setCurrentText("Cluster")
        self.assertTrue(window.ring_combo.model().item(index).isEnabled())
        window.ring_combo.setCurrentIndex(index)
        action = window.preparation_action_state()
        self.assertTrue(action["enabled"])
        self.assertEqual(action["recipe"]["preparation"]["ring_method"], "vo_gpu")
        self.assertEqual(window._prepare_gpu_count(), 1)
        window.session_path = self.root / "gpu-prepare.json"
        self.assertTrue(window.save_workspace())
        self.assertTrue(window.open_session_path(window.session_path))
        self.wait_for_task()
        self.assertEqual(window.prepare_target_combo.currentText(), "Cluster")
        self.assertEqual(window.ring_combo.currentText(), GPU_VO_LABEL)
        self.assertEqual(window._recipe()["preparation"]["ring_method"], "vo_gpu")
        window.prepare_target_combo.setCurrentText("Local")
        self.assertEqual(window.ring_combo.currentText(), GPU_VO_LABEL)
        action = window.preparation_action_state()
        self.assertFalse(action["enabled"])
        self.assertEqual(action["message"], "No local CUDA device")

    def test_gpu_bm3d_requests_cluster_gpu_and_reopens_recipe(self):
        from neutron_imaging_gui.workspace_model import GPU_BM3D_LABEL

        self.dataset()
        w = self.window
        w._capabilities["denoising_gpu"] = {"available": False, "reason": "No local CUDA device"}
        w._update_ring_capabilities()
        index = w.denoise_combo.findText(GPU_BM3D_LABEL)
        self.assertFalse(w.denoise_combo.model().item(index).isEnabled())
        w.prepare_target_combo.setCurrentText("Cluster")
        w.prepare_gpu_spin.setValue(0)
        self.assertTrue(w.denoise_combo.model().item(index).isEnabled())
        w.denoise_combo.setCurrentIndex(index)
        w.prepare_review._parameters("denoise_params", {"chunk_size": 4096})
        self.assertEqual(w._prepare_gpu_count(), 1)
        self.assertEqual(w.preparation_action_state()["recipe"]["preparation"]["denoise"], "bm3d_gpu")
        w.session_path = self.root / "gpu-denoise.json"
        self.assertTrue(w.save_workspace())
        self.assertTrue(w.open_session_path(w.session_path))
        self.wait_for_task()
        self.assertEqual(w.denoise_combo.currentText(), GPU_BM3D_LABEL)
        self.assertEqual(w._recipe()["preparation"]["denoise_params"], {"chunk_size": 4096})
        w.prepare_target_combo.setCurrentText("Local")
        self.assertFalse(w.preparation_action_state()["enabled"])
        self.assertEqual(w.preparation_action_state()["message"], "No local CUDA device")

    def test_prepare_submission_rejects_changed_original_tiff(self):
        self.dataset()
        self.write("WhiteField_0000.tif", 120)
        with mock.patch("neutron_imaging_tools.execution.submit_slurm") as submit:
            self.window.prepare_target_combo.setCurrentText("Cluster")
            self.window.prepare_real_dataset()
            self.wait_for_task()
            submit.assert_not_called()
        self.assertIn("Original TIFFs differ", self.window.live_status.text())

    def test_preparation_edits_require_new_branch_and_crop_change_resets_geometry(self):
        self.dataset()
        self.assertTrue(self.window.create_trial_button.isEnabled())
        self.window.center_spin.setValue(9.25)
        self.window.ring_combo.setCurrentText("Sorting")
        self.assertFalse(self.window.create_trial_button.isEnabled())
        self.window.prepare_real_dataset()
        self.wait_for_task()
        self.assertEqual(self.window.center_spin.value(), 9.25)
        self.assertTrue(self.window.create_trial_button.isEnabled())
        self.window.crop_edit.setText("0:48,4:64")
        self.assertFalse(self.window.create_trial_button.isEnabled())
        self.assertFalse(self.window.estimate_button.isEnabled())
        self.assertFalse(self.window.adopt_button.isEnabled())
        self.window.prepare_real_dataset()
        self.wait_for_task()
        self.assertEqual(self.window.center_spin.value(), 14.5)
        self.assertTrue(self.window.create_trial_button.isEnabled())
        layout = self.window.preprocess_inspector.layout()
        order = [
            layout.indexOf(widget)
            for widget in (
                self.window.reference_merge_group,
                self.window.raw_filter_group,
                self.window.normalization_note,
                self.window.dose_group,
                self.window.normalized_filter_group,
                self.window.ring_combo.parentWidget(),
                self.window.denoise_combo.parentWidget(),
                self.window.expert_toggle,
            )
        ]
        self.assertEqual(order, sorted(order))
        self.assertTrue(self.window.legacy_operations_group.isHidden())
        self.assertTrue(self.window.expert_group.isHidden())

    def test_reconstruction_depth_controls_preserve_range_and_allow_full_height(self):
        self.dataset()
        self.assertTrue(self.window.full_height_check.isChecked())
        self.assertEqual(self.window.z_stop_spin.value(), 24)
        self.window.full_height_check.setChecked(False)
        self.window.z_start_spin.setValue(3)
        self.window.z_stop_spin.setValue(11)
        self.assertEqual(self.window._recipe()["reconstruction"]["z_range"], [3, 11])
        self.window.session_path = self.root / "depth.json"
        self.assertTrue(self.window.save_workspace())
        self.assertTrue(self.window.open_session_path(self.root / "depth.json"))
        self.wait_for_task()
        self.assertFalse(self.window.full_height_check.isChecked())
        self.assertEqual(self.window.z_start_spin.value(), 3)
        self.assertEqual(self.window.z_stop_spin.value(), 11)
        self.window.full_height_check.setChecked(True)
        self.assertIsNone(self.window._recipe()["reconstruction"]["z_range"])
        self.window.full_height_check.setChecked(False)
        self.window.z_start_spin.setValue(12)
        self.window.z_stop_spin.setValue(11)
        self.assertFalse(self.window.simulate_button.isEnabled())
        with mock.patch("neutron_imaging_tools.execution.launch_local") as launch:
            self.window.simulate_reconstruction()
        launch.assert_not_called()
        self.assertIn("depth", self.window.live_status.text())

    def test_gpu_availability_refresh_preserves_scheduler_selection(self):
        from neutron_imaging_gui.cluster_resources import GPUCount

        w = self.window
        w.cluster_resources.set_selection("gpu", ["h200"])
        dialog = w.availability_dialog
        with mock.patch("neutron_imaging_gui.live_workspace.query_gpu_availability",
                        side_effect=[{("gpu", "h200"): GPUCount(16, 5, 3)}, RuntimeError("offline")]):
            w.gpu_availability.click()
            self.wait_for_widget(lambda: w._availability_task is None, dialog.status)
            self.assertTrue(dialog.isVisible())
            self.assertIn("Free / total", dialog.status.text())
            self.assertEqual(dialog.table.item(0, 1).text(), "5 / 16")
            self.assertIn("one node: 3", dialog.table.item(0, 1).toolTip())
            dialog.refresh.click()
            self.wait_for_widget(lambda: w._availability_task is None, dialog.status)
            self.assertTrue(dialog.table.isHidden())
            self.assertIn("offline", dialog.status.text())
            self.assertTrue(dialog.refresh.isEnabled())
        dialog.close()
        self.assertEqual(w.cluster_resources.partition_name(), "gpu")
        self.assertEqual(w.cluster_resources.gpu_types(), ("h200",))

    def test_scheduler_budget_and_automatic_cluster_chunk_plan(self):
        from neutron_imaging_gui.cluster_resources import parse_sinfo_output

        self.dataset()
        w = self.window
        w._cluster_discovered_result(
            parse_sinfo_output("gpu|gpu:l40s:4\ngpu|gpu:h200:8"), None
        )
        w.set_stage("Run", "Tomography")
        w.target_combo.setCurrentText("Cluster")
        w.cluster_resources.partition.setCurrentText("gpu")
        for control in (w.cpu_spin, w.memory_spin, w.gpu_spin, w.walltime_edit):
            self.assertTrue(w.scheduler_group.isAncestorOf(control))
            self.assertTrue(control.isVisibleTo(w.run_inspector))
            self.assertTrue(control.isEnabled())
        self.assertIn("cluster", w.simulate_button.text())
        w.cpu_spin.setValue(8)
        w.memory_spin.setValue(128)
        w.gpu_spin.setValue(2)
        w.method_combo.setCurrentText("FBP")
        with mock.patch.object(w, "_run_shape", return_value=(781, 2300, 2255)):
            w._refresh_slab_plan()
            self.assertIn("44.7 GiB estimated", w.chunk_summary.text())
            small = w._slab_suggestion
            w.cluster_resources._checks["h200"].click()
            self.assertIn("131.3 GiB estimated", w.chunk_summary.text())
            self.assertGreater(w._slab_suggestion, small)
            w.memory_spin.setValue(8)
            self.assertIsNone(w._slab_suggestion)
            self.assertIn("Startup allowance", w.slab_plan_note.text())
            w.method_combo.setCurrentText("RWLS")
            w.chunk_spin.setValue(32)
            self.assertIn("5× FBP", w.slab_plan_note.text())
            self.assertIn("extra GPU staging", w.slab_plan_note.text())
            self.assertGreater(w._ram_suggestion, 32)
            w.apply_ram_suggestion.click()
            self.assertEqual(w._resources()["memory_gb"], w._ram_suggestion)
            self.assertEqual(w._slab_suggestion, 32)
            w.memory_spin.setValue(8)
            w.cluster_vram_spin.setValue(12)
            w.cluster_resources._checks["l40s"].click()
            self.assertIn("12.0 GiB cluster budget", w.chunk_summary.text())
            w.cluster_vram_spin.setValue(0)
            w.gpu_spin.setValue(5)
            self.assertIn("131.3 GiB estimated", w.chunk_summary.text())
        w.target_combo.setCurrentText("Local")
        self.assertFalse(w.scheduler_group.isAncestorOf(w.cpu_spin))
        self.assertIn("local", w.simulate_button.text())
        w.target_combo.setCurrentText("Cluster")
        self.assertTrue(w.scheduler_group.isAncestorOf(w.cpu_spin))
        self.assertEqual(w._resources()["cpus"], 8)
        self.assertEqual(w._resources()["gpus"], 5)
        self.assertEqual(w._resources()["memory_gb"], 8)

    def test_chunk_plan_applies_to_recipe_and_keeps_remote_gpu_budget_separate(self):
        from neutron_imaging_gui.reconstruction_plan import GIB, deskew_bounds

        self.dataset()
        w = self.window
        w.set_stage("Run", "Tomography")
        w.target_combo.setCurrentText("Cluster")
        self.assertIn("RAM only", w.slab_plan_note.text())
        w.cluster_vram_spin.setValue(12)
        self.assertIn("12.0 GiB cluster budget", w.slab_plan_note.text())
        w.slab_rate_spin.setValue(20)
        w.apply_slab_suggestion.click()
        self.assertEqual(w._recipe()["reconstruction"]["chunk_size"], 3)
        self.assertIn("~60 s", w.slab_plan_note.text())
        w.walltime_edit.setText("00:00:45")
        self.assertIn("One chunk may exceed walltime", w.slab_plan_note.text())
        w.walltime_edit.setText("00:02:00")
        self.assertIn("Estimated runtime exceeds walltime", w.slab_plan_note.text())
        w.walltime_edit.setText("1-00:00:00")
        self.assertNotIn("exceeds walltime", w.slab_plan_note.text())
        with mock.patch("neutron_imaging_gui.live_workspace.local_gpu_free_bytes", return_value=6 * GIB):
            w.target_combo.setCurrentText("Local")
            w.refresh_gpu_memory.click()
        self.assertIn("6.0 GiB free locally", w.slab_plan_note.text())
        self.assertEqual(w.slab_rate_spin.value(), 0)
        w.target_combo.setCurrentText("Cluster")
        w.correction_combo.setCurrentText("Resample projections")
        w.roll_spin.setValue(10)
        y0, y1, x0, x1 = deskew_bounds((24, 32), 10, *w._run_detector_pitches())
        self.assertEqual(w.z_stop_spin.value(), y1 - y0)
        self.assertIn(f"{y1-y0} × {x1-x0} × {x1-x0}", w.slab_plan_note.text())
        w.full_height_check.setChecked(False)
        w.session["reconstruction"]["z_range"] = [0, 24]
        w.simulate_reconstruction()
        self.assertIn("Reconstruction depth", w.live_status.text())

    def test_switching_from_tv_to_sirt_clears_unsupported_regularization(self):
        self.dataset()
        self.assertEqual(self.window.method_combo.findText("RWLS + TV"), -1)
        self.window.method_combo.setCurrentText("RWLS")
        self.window.tv_enabled.setChecked(True)
        self.assertTrue(self.window.tv_enabled.isChecked())
        self.assertTrue(self.window._recipe()["reconstruction"]["regularization"])
        self.window.method_combo.setCurrentText("SIRT")
        self.assertFalse(self.window.tv_enabled.isChecked())
        self.assertFalse(self.window.tv_enabled.isEnabled())
        self.assertEqual(self.window._recipe()["reconstruction"]["regularization"], {})

    def test_mixed_workflow_session_restores_both_caches_and_active_stage(self):
        self.dataset()
        self.window.set_stage("Process", "Radiography")
        self.enable_reduction_save()
        self.window.run_radiography()
        self.wait_for_task()
        self.assertIsNotNone(self.window._live_result)
        self.assertIsNotNone(self.window._dataset)
        self.window.set_stage("Review", "Radiography")
        self.window.session_path = self.root / "mixed.json"
        self.assertTrue(self.window.save_workspace())
        self.assertTrue(self.window.open_session_path(self.root / "mixed.json"))
        self.wait_for_task()
        self.assertEqual((self.window.mode, self.window.stage), ("Radiography", "Review"))
        self.assertIsNotNone(self.window._live_result)
        self.assertIsNotNone(self.window._dataset)
        np.testing.assert_allclose(self.window.image_b.image, 0.5)
        self.window.set_stage("Prepare", "Tomography")
        self.assertEqual(self.window.frame_slider.maximum(), 11)
        self.assertIsNotNone(self.window.preprocess_b.image)
        self.window.set_stage("Dataset", "Tomography")
        self.assertEqual(self.window.file_table.rowCount(), 12)
        self.assertEqual(self.window.file_table.item(0, 0).text(), "projection_0000.tif")

    def test_geometry_measurement_preserves_newer_manual_edits(self):
        self.dataset()
        original_center = self.window.center_spin.value()
        original_rows = list(self.window.session["geometry"]["rows"])
        entered, release = threading.Event(), threading.Event()

        def estimate(run_dir, method, settings, **kwargs):
            entered.set()
            self.assertTrue(release.wait(10))
            self.assertEqual(settings["center"], original_center)
            self.assertEqual(settings["rows"], original_rows)
            return {
                "center": original_center - 1,
                "center_col": original_center - 1,
                "roll_deg": 0.25,
                "rows": original_rows,
                "warnings": [],
            }

        with mock.patch(
            "neutron_imaging_gui.live_backend.estimate_dataset_geometry", side_effect=estimate
        ):
            self.window.estimate_demo()
            self.assertTrue(entered.wait(10))
            self.window.center_spin.setValue(original_center + 1)
            self.window.roll_spin.setValue(0.5)
            release.set()
            self.wait_for_task()
        self.assertEqual(self.window.center_spin.value(), original_center + 1)
        self.assertEqual(self.window.roll_spin.value(), 0.5)
        self.assertEqual(self.window._geometry_measurement["center"], original_center - 1)
        self.assertIn("newer manual geometry retained", self.window.live_status.text())

    def test_cancelled_read_does_not_apply_its_late_callback(self):
        entered, release = threading.Event(), threading.Event()
        applied = []

        def operation(progress, cancel):
            entered.set()
            self.assertTrue(release.wait(10))
            return "late result"

        self.window._start_operation("Reading source metadata…", operation, applied.append)
        self.assertTrue(entered.wait(10))
        self.window.cancel_live_operation()
        release.set()
        self.wait_for_task()
        self.assertEqual(applied, [])
        self.assertTrue(self.window.live_status.text().startswith("Cancelled:"))

    def test_radiography_hides_tomography_loading_and_angle_controls(self):
        self.window.set_stage("Dataset", "Tomography")
        self.assertFalse(self.window.scientific_loading_group.isHidden())
        self.window.set_stage("Dataset", "Radiography")
        root = self.window.project_tree.topLevelItem(0)
        self.assertNotIn("Geometry", [root.child(i).text(0) for i in range(root.childCount())])
        for widget in (self.window.reopen_checkpoints_button, self.window.refresh_jobs_button,
                       self.window.stop_button, self.window.resume_button, self.window.job_table,
                       self.window.view_job_log_button):
            self.assertTrue(widget.isHidden())
        self.assertEqual(self.window.jobs_toggle.text(), "Activity log")
        self.assertTrue(self.window.scientific_loading_group.isHidden())
        self.assertTrue(
            self.window.binning_x.isHidden() or self.window.binning_x.parentWidget().isHidden()
        )
        self.assertTrue(self.window.angle_field_combo.parentWidget().isHidden())
        self.window.set_stage("Dataset", "Tomography")
        self.assertFalse(self.window.scientific_loading_group.isHidden())
        root = self.window.project_tree.topLevelItem(0)
        self.assertIn("Geometry", [root.child(i).text(0) for i in range(root.childCount())])

    def test_roi_after_preparation_uses_changed_stride_and_projection_limit(self):

        self.dataset()
        # The checkpoint retains the previous TIFF values. A changed selection
        # must normalize the current acquisition sequence for ROI placement.
        self.write(
            "projection_0003.tif", 73, description="RotationAngle: 90; DetectorPixelSize: 50"
        )
        self.place_roi((2, 3, 4, 5))
        self.window.projection_stride.setValue(3)
        self.window.max_projections.setValue(2)
        seen = {}

        def run(dialog):
            seen["count"] = dialog.frames.maximum() + 1
            seen["first"] = dialog.canvas.image.copy()
            seen["roi"] = dialog.roi()
            dialog.frames.setValue(1)
            deadline = time.monotonic() + 20
            while dialog._current["index"] != 1 and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.005)
            seen["second"] = dialog.canvas.image.copy()
            return QtWidgets.QDialog.Rejected

        self.window._edit_dose_roi()
        self.wait_for_task()
        editor = self.window.prepare_review.dose_editor
        run(editor)
        editor.rejected.emit()
        self.assertEqual(seen["count"], 2)
        np.testing.assert_allclose(seen["first"], 0.5)
        np.testing.assert_allclose(seen["second"], 0.63)  # (73 - 10) / (110 - 10)
        self.assertEqual(seen["roi"], [2, 3, 4, 5])
        self.assertEqual(self.window.session["display"]["roi"], [2, 3, 4, 5])

    def test_workspace_reopens_geometry_preview_and_selected_trial(self):
        self.dataset()
        w = self.window
        w.trial_backend.setCurrentText("TomoPy")
        w.trial_method.setCurrentText("gridrec")
        w.set_stage("Geometry", "Tomography")
        w.reconstruct_rows_button.click()
        self.wait_for_task()
        previews = [image.copy() for image in w._geometry_payload["images"]]
        geometry_workspace = self.root / "geometry-workspace.json"
        w.session_path = geometry_workspace
        self.assertTrue(w.save_workspace())
        self.assertTrue(w.open_session_path(geometry_workspace))
        self.wait_for_task()
        self.assertEqual(w.stage, "Geometry")
        for actual, expected in zip(w._geometry_payload["images"], previews):
            np.testing.assert_array_equal(actual, expected)

        w.create_trial()
        self.wait_for_task()
        trial = w.session["trials"][0]
        saved_preview = w._trial_payloads[trial["id"]]
        saved_slices = [(row, image.copy()) for row, image in zip(saved_preview["rows"], saved_preview["images"])]
        self.assertTrue(Path(trial["checkpoint"]).is_dir())
        trial_workspace = self.root / "saved-trial-project.json"
        w.session_path = trial_workspace
        self.assertTrue(w.save_workspace())
        self.assertEqual(w.session["selected_trial"], trial["id"])
        from neutron_imaging_gui import live_backend

        load_trial = live_backend.load_trial

        def load_after_preparation(path):
            self.assertIsNotNone(self.window._dataset)
            return load_trial(path)

        with mock.patch.object(live_backend, "load_trial", side_effect=load_after_preparation) as load:
            self.assertTrue(w.open_session_path(trial_workspace))
            self.wait_for_task()
            load.assert_called_once_with(trial["checkpoint"])
        self.assertEqual(w.stage, "Trials")
        gallery = w.reconstruction_comparison.gallery
        self.assertIs(w.reconstruction_comparison.tabs.currentWidget(), gallery)
        self.assertEqual(gallery.focused_variant, trial["id"])
        for row, expected in saved_slices:
            gallery.set_detector_row(row)
            np.testing.assert_array_equal(gallery.canvases[trial["id"]].image, expected)

        self.window = LiveWorkspaceWindow(session_path=trial_workspace)
        self.window._poll_timer.stop()
        try:
            self.app.processEvents()  # Dispatch the deferred startup checkpoint open.
            self.wait_for_task()
            self.assertIsNotNone(self.window._dataset)
            self.assertEqual(self.window.reconstruction_comparison.gallery.focused_variant, trial["id"])

            legacy = json.loads(trial_workspace.read_text())
            legacy.pop("selected_trial")
            legacy.pop("geometry_preview")
            legacy["reconstruction_comparison"].pop("gallery")
            legacy_workspace = self.root / "legacy-workspace.json"
            legacy_workspace.write_text(json.dumps(legacy))
            self.assertTrue(self.window.open_session_path(legacy_workspace))
            self.wait_for_task()
            self.assertEqual(self.window.trial_table.currentRow(), -1)
            self.window.trial_table.setCurrentCell(0, 0)
            self.wait_for_task()
            self.assertIn(trial["id"], self.window._trial_payloads)
        finally:
            self.window.dirty = False
            self.window.close()
            self.window = w

    def test_demo_can_be_reloaded_after_real_data(self):
        self.window.add_source_paths("projections", [self.write("sample.tif", 50)])
        with mock.patch.object(self.window, "_confirm_discard", return_value=True):
            self.window.load_demo()
        self.assertTrue(self.window.session["demo"])
        self.assertEqual(self.window.product_combo.findText("Dark field"), 4)
        self.assertEqual(self.window.simulate_button.text(), "Simulate reconstruction")
        self.assertTrue(self.window.simulate_button.isEnabled())
        self.assertTrue(self.window.reduce_button.isHidden())


if __name__ == "__main__":
    unittest.main()
