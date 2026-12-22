"""Pinned action docks for radiography and tomography stages outside Prepare."""

from __future__ import annotations

from qtpy import QtCore, QtWidgets

from .workspace import button, label, stage_tab_title

NEXT = {"Dataset": "Prepare", "Geometry": "Trials", "Trials": "Run", "Run": "Results"}
RADIOGRAPHY_NEXT = {"Dataset": "Process", "Process": "Review"}


class StageDocks:
    def __init__(self, window):
        self.window = w = window
        self.pages = {}
        self.status = {}
        self.continue_buttons = {}
        # The base Dataset panel ends in its own Continue; the dock replaces it.
        for widget in w.data_inspector.findChildren(QtWidgets.QPushButton):
            if widget.text() == "Continue":
                widget.hide()
                widget.setParent(None)
        actions = {
            "Dataset": [],
            "Geometry": [w.estimate_button, w.reconstruct_rows_button, w.adopt_button],
            "Trials": [w.create_trial_button, w.promote_button,
                       w.reconstruction_comparison.run_button, w.reconstruction_comparison.use_row],
            "Run": [w.simulate_button],
        }
        # Demo-only and duplicate actions stay off the real workspace's dock.
        for widget in (w.sweep_button, w.save_ui_button, w.save_workspace_button):
            widget.hide()
        self.radiography_pages = {}
        self.radiography_status = {}
        self.radiography_continue = {}
        w.image_save_workspace_button.hide()
        w.export_image_button.hide()
        w.radiography_export_button.setText("Export processed TIFFs…")
        w.radiography_export_button.setToolTip("Choose products and metadata for all sample groups.")
        panel = w.radiography_process
        for stage, widgets in {
            "Dataset": [],
            "Process": [panel.preview_step, w.reduce_button],
            "Review": [],
        }.items():
            page, note = self._page(widgets)
            if stage == "Process":
                actions_row = QtWidgets.QHBoxLayout()
                actions_row.setSpacing(6)
                actions_row.addWidget(panel.process_step)
                actions_row.addWidget(panel.next_step)
                page.layout().addLayout(actions_row)
            target = RADIOGRAPHY_NEXT.get(stage)
            if target:
                step = button(f"Continue · {target} ▸",
                              lambda _=False, s=target: self._continue_radiography(s))
                page.layout().addWidget(step, alignment=QtCore.Qt.AlignRight)
                step.setToolTip({
                    "Dataset": "Choose processing settings for these exposures.",
                    "Process": "Inspect the processed images.",
                }[stage])
                self.radiography_continue[stage] = step
            page.hide()
            w.inspector_dock_layout.addWidget(page)
            self.radiography_pages[stage] = page
            self.radiography_status[stage] = note
        for stage, widgets in actions.items():
            page, note = self._page(widgets)
            if stage == "Geometry":
                motion = QtWidgets.QHBoxLayout()
                motion.setSpacing(5)
                motion.addWidget(w.rigid_button, 1)
                motion.addWidget(w.motion_button, 1)
                page.layout().insertLayout(2, motion)
                page.layout().insertWidget(3, w.rigid_clear)
            # One primary action per dock: the step that commits the stage.
            for widget in widgets[:-1] if stage == "Geometry" else ():
                widget.setProperty("primary", False)
            if stage in NEXT:
                target = NEXT[stage]
                destination = "Reconstruction Tuning" if target == "Trials" else stage_tab_title(target)
                step = button(f"Continue · {destination} ▸",
                              lambda _=False, s=target: self._continue_tomography(s))
                step.setToolTip({
                    "Dataset": "Review references and preprocessing settings.",
                    "Geometry": "Compare reconstruction settings on selected rows.",
                    "Trials": "Open Run with its current reconstruction settings.",
                    "Run": "View the reconstruction directly. Postprocessing is optional.",
                }[stage])
                page.layout().addWidget(step, alignment=QtCore.Qt.AlignRight)
                self.continue_buttons[stage] = step
            page.hide()
            w.inspector_dock_layout.addWidget(page)
            self.pages[stage] = page
            self.status[stage] = note

    @staticmethod
    def _page(widgets):
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        note = label("", muted=True)
        note.setWordWrap(True)
        note.setAccessibleName("Stage status")
        layout.addWidget(note)
        for widget in widgets:
            widget.setParent(None)
            layout.addWidget(widget)
        return page, note

    @staticmethod
    def _primary(widget, value):
        widget.setProperty("primary", bool(value))
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def _continue_tomography(self, target):
        if target == "Prepare":
            review = self.window.prepare_review
            review.tabs.setCurrentIndex(review.tab_index["overview"])
        elif target == "Trials":
            self.window._select_tuning_setup()
        elif target == "Results" and self.window.postprocessing.handle is not None:
            self.window.postprocessing.open_section("view")
        self.window.set_stage(target, "Tomography")

    def show_geometry_state(self):
        w = self.window
        geometry = w.session["geometry"]
        accepted = geometry.get("adopted")
        title = ("✓ Accepted" if accepted else
                 "Changed · accept again" if geometry.get("adopted_values") else "Working geometry")
        motion = w._geometry_values(geometry)["motion"]
        self.status["Geometry"].setText(
            f"{title} · {motion}\nCenter {geometry['center']:.3f} px · roll {geometry['roll']:+.4f}°"
            f" · {w.correction_combo.currentText()}"
        )
        self._primary(w.adopt_button, not accepted)
        self._primary(self.continue_buttons["Geometry"], accepted)

    def _continue_radiography(self, target):
        if target == "Process":
            self.window.session["display"]["radiography_process_step"] = "summary"
        self.window.set_stage(target, "Radiography")

    def _sync_radiography(self, *, real, busy):
        w = self.window
        active = w.stage if w.stage in self.radiography_pages else None
        for stage, page in self.radiography_pages.items():
            page.setVisible(stage == active)
        if active is None:
            return
        w.inspector_dock.setVisible(True)
        step = self.radiography_continue.get(active)
        if active == "Review":
            result = w._live_result is not None
            w.inspector_dock.setVisible(not real or not result)
            self.radiography_status[active].setText(
                "Process the dataset first." if real else "Interface preview · simulated results"
            )
            w.review_tabs.setEnabled(result and not busy)
            return
        if not real:
            w.radiography_process.sync_actions(ready=False, busy=busy, real=False)
            self.radiography_status[active].setText("Interface preview · simulated results")
            if step is not None:
                step.setEnabled(True)
                self._primary(step, True)
            w.export_image_button.setEnabled(True)
            return
        result = w._live_result is not None
        samples = bool(w.session["sources"]["projections"])
        normalizes = w._radio_normalizes()
        needs_roi = (normalizes and w.dose_check.isChecked()
                     and (w._dose_roi_frame != "native" or not w.session["display"].get("roi")))
        text, ready = {
            "Dataset": ("Add sample images, and white (and optionally dark) fields for "
                        "transmission, then Continue." if not samples else
                        "Sources ready. Continue to processing.", samples),
            "Process": ("", result),  # Step-specific guidance below.
        }[active]
        self.radiography_status[active].setText(text)
        if step is not None:
            step.setEnabled(ready and not busy)
            self._primary(step, ready and active != "Process")
        if active == "Process":
            w.reduce_button.setEnabled(w.reduce_button.isEnabled() and not needs_roi)
            panel = w.radiography_process
            panel.sync_actions(ready=w.reduce_button.isEnabled(), busy=busy, real=True)
            self.sync_process_actions()

    def sync_process_actions(self):
        w = self.window
        summary = w.radiography_process.selected_stage() == "summary"
        self.radiography_continue["Process"].setVisible(summary and w._live_result is not None)
        w.reduce_button.setVisible(summary)
        note = self.radiography_status["Process"]
        if not summary:
            note.setText("Preview one group. Use Process step for all groups, then continue."
                         if w.radiography_process.mode.currentIndex() == 0 else
                         "Configure each tab, then process all groups in Overview.")
        elif not w.session["sources"]["projections"]:
            note.setText("Add sample images in Dataset.")
        elif w._radio_normalizes() and not w.session["sources"]["white"]:
            note.setText("Add white fields or choose merged counts in Normalize.")
        elif w._radio_normalizes() and w.dose_check.isChecked() and (
            w._dose_roi_frame != "native" or not w.session["display"].get("roi")
        ):
            note.setText("Set an open-beam ROI in Dose or turn off dose correction.")
        else:
            note.setText("Process all groups to update Review." if w._live_result is not None
                         else "Process all groups with the current settings.")

    def sync(self, *, real, prepared, current, busy):
        w = self.window
        # Demo mode keeps the same layout, since the buttons now live here.
        active = w.stage if w.mode == "Tomography" and w.stage in self.pages else None
        for stage, page in self.pages.items():
            page.setVisible(stage == active)
        w.prepare_review.dock.setVisible(w.mode == "Tomography" and w.stage == "Prepare")
        if w.mode == "Radiography":
            self._sync_radiography(real=real, busy=busy)
            return
        for page in self.radiography_pages.values():
            page.hide()
        if active is None:
            w.inspector_dock.setVisible(w.stage == "Prepare" or w.postprocessing.has_sidebar)
            return
        w.inspector_dock.setVisible(True)
        if not real:
            self.status[active].setText("Interface preview · simulated results")
            step = self.continue_buttons.get(active)
            if step is not None:
                step.setEnabled(True)
                self._primary(step, True)
            return
        geometry = w.session["geometry"]
        trials = w.session.get("trials", [])
        volume = prepared and getattr(w._dataset, "volume", None) is not None
        sources = w.session["sources"]
        can_prepare = prepared or bool(sources["projections"] and sources["white"])
        dataset_hint = "Continue to review preparation."
        if not can_prepare:
            dataset_hint = "Add projections and white fields. Dark fields are optional."
        elif not sources["dark"]:
            dataset_hint = "Preliminary · projection / white without dark correction. Continue to Prepare."
        adopted = bool(geometry.get("adopted"))
        text, ready = {
            "Dataset": (dataset_hint, can_prepare),
            "Geometry": ("Finish preparation in Preprocessing first." if not current else
                         "Geometry adopted. Continue to tune reconstruction settings." if adopted else
                         "Estimate and adopt geometry, or continue with the working values.", current),
            "Trials": ("Finish preparation in Preprocessing first." if not current else
                       "Run variants on the selected rows to test the settings."
                       if w.reconstruction_comparison.tabs.currentWidget() is w.reconstruction_comparison.setup else
                       "Select a variant to use its settings in Run." if trials else
                       "Run variants in Setup to compare their results here.",
                       current),
            "Run": ("Open Jobs / Activity for saved slices. The volume opens after final verification."
                    if w._run_in_progress(w._real_run_dir) else
                    "A volume is ready to view." if volume else
                    "Finish preparation in Preprocessing first." if not current else
                    "Run a reconstruction to open it in Recon Viewer.", volume),
        }[active]
        self.status[active].setText(text)
        if active == "Run":
            last = next((job for job in reversed(w.jobs) if job.get("stage") not in ("prepare", "postprocess")
                         and job.get("record", {}).get("run_dir") == w._real_run_dir), None)
            if last and not w._run_in_progress(w._real_run_dir):
                error = last["record"].get("result_error")
                if last["status"].lower().startswith("cancel"):
                    text = ("Canceled · " + w._checkpoint_summary(last)
                            + "\nJobs / Activity → View saved slices or Resume selected job.")
                elif error or last["status"].lower() in {"failed", "launch_failed", "out_of_memory"}:
                    text = "Last reconstruction failed. " if not error else f"{error}\n"
                    text += ("Showing a previously saved volume. " if volume else "No volume opened. ")
                    text += "See Jobs / Activity for details."
            if geometry.get("rigid_alignment"):
                text = "3D rigid alignment enabled. " + text
            elif geometry.get("motion_shift_px"):
                text = "Cylinder motion correction enabled. " + text
            self.status[active].setText(text)
            chosen = next((trial for trial in trials if trial.get("promoted")), None)
            if chosen is not None:
                self.status[active].setText(f"Settings loaded from {chosen['name']}\n{text}")
        step = self.continue_buttons.get(active)
        if step is not None:
            step.setEnabled(ready and not busy)
            self._primary(step, ready and active != "Trials" and (active != "Geometry" or adopted))
        if active == "Geometry" and current:
            self.show_geometry_state()
