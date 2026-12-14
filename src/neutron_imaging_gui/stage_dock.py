"""Pinned action docks for radiography and tomography stages outside Prepare."""

from __future__ import annotations

from qtpy import QtCore, QtWidgets

from .workspace import button, label, stage_tab_title

NEXT = {"Dataset": "Prepare", "Geometry": "Trials", "Trials": "Run", "Run": "Results"}
RADIOGRAPHY_NEXT = {"Dataset": "Process", "Process": "Review", "Review": "Export"}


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
            "Geometry": [w.reconstruct_rows_button, w.estimate_button, w.adopt_button],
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
        w.export_image_button.setText("Export displayed image…")
        w.export_image_button.setProperty("primary", False)
        w.radiography_export_button.setText("Export all products…")
        w.radiography_export_button.setProperty("primary", True)
        w.image_save_workspace_button.hide()  # File → Save workspace.
        self.radiography_analysis = {
            stage: button("Analyze and export…", w._analyze_radiography)
            for stage in ("Review", "Export")
        }
        for action in self.radiography_analysis.values():
            action.setToolTip("Measure a profile or export the selected image or ROI.")
        w.radiography_export_button.setToolTip("Choose products and metadata for all sample groups.")
        w.export_image_button.setToolTip("Save the right image in scientific units.")
        panel = w.radiography_process
        for stage, widgets in {
            "Dataset": [],
            "Process": [panel.step_actions, panel.summary_actions, w.reduce_button],
            "Review": [self.radiography_analysis["Review"]],
            "Export": [self.radiography_analysis["Export"], w.radiography_export_button, w.export_image_button],
        }.items():
            page, note = self._page(widgets)
            if stage == "Process":
                page.layout().addWidget(panel.next_step, alignment=QtCore.Qt.AlignRight)
            target = RADIOGRAPHY_NEXT.get(stage)
            if target:
                step = button(f"Continue · {target} ▸",
                              lambda _=False, s=target: w.set_stage(s, "Radiography"))
                page.layout().addWidget(step, alignment=QtCore.Qt.AlignRight)
                step.setToolTip({
                    "Dataset": "Choose processing settings for these exposures.",
                    "Process": "Inspect the processed images.",
                    "Review": "Choose images and products to save.",
                }[stage])
                self.radiography_continue[stage] = step
            page.hide()
            w.inspector_dock_layout.addWidget(page)
            self.radiography_pages[stage] = page
            self.radiography_status[stage] = note
        for stage, widgets in actions.items():
            page, note = self._page(widgets)
            # One primary action per dock: the step that commits the stage.
            for widget in widgets[:-1] if stage == "Geometry" else ():
                widget.setProperty("primary", False)
            if stage in NEXT:
                target = NEXT[stage]
                destination = "Tuning" if target == "Trials" else stage_tab_title(target)
                step = button(f"Continue · {destination} ▸",
                              lambda _=False, s=target: w.set_stage(s, "Tomography"))
                step.setToolTip({
                    "Dataset": "Review references and preprocessing settings.",
                    "Geometry": "Compare reconstruction settings on selected rows.",
                    "Trials": "Open Run with its current reconstruction settings.",
                    "Run": "Inspect and filter the reconstructed volume.",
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

    def _sync_radiography(self, *, real, busy):
        w = self.window
        active = w.stage if w.stage in self.radiography_pages else None
        for stage, page in self.radiography_pages.items():
            page.setVisible(stage == active)
        if active is None:
            return
        w.inspector_dock.setVisible(True)
        step = self.radiography_continue.get(active)
        analysis = self.radiography_analysis.get(active)
        if analysis is not None:
            analysis.setVisible(real)
            analysis.setEnabled(real and not busy and w._live_result is not None)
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
        needs_white = normalizes and not w.session["sources"]["white"]
        needs_roi = (normalizes and w.dose_check.isChecked()
                     and (w._dose_roi_frame != "native" or not w.session["display"].get("roi")))
        text, ready = {
            "Dataset": ("Add sample images, and white (and optionally dark) fields for "
                        "transmission, then Continue." if not samples else
                        "Sources ready. Continue to processing.", samples),
            "Process": ("Add sample images first." if not samples else
                        "Add white fields to produce normalized transmission." if needs_white else
                        "Set an open-beam ROI first, or turn off dose correction." if needs_roi else
                        "Process the dataset to refresh Review with the chosen settings." if result else
                        "Process the dataset after comparing settings on a sample group.", result),
            "Review": ("Process the dataset first." if not result else
                       "Display settings change appearance only. Continue to export.", result),
            "Export": ("Process the dataset first." if not result else
                       "Export all products with metadata, or only the image on display.", False),
        }[active]
        self.radiography_status[active].setText(text)
        if step is not None:
            step.setEnabled(ready and not busy)
            self._primary(step, ready)
        if active == "Process":
            w.reduce_button.setEnabled(w.reduce_button.isEnabled() and not needs_roi)
            panel = w.radiography_process
            panel.sync_actions(ready=w.reduce_button.isEnabled(), busy=busy, real=True)
            self.sync_process_actions()
        if active == "Export":
            for widget in (w.radiography_export_button, w.export_image_button):
                widget.setEnabled(result and not busy)

    def sync_process_actions(self):
        w = self.window
        summary = w.radiography_process.selected_stage() == "summary"
        self.radiography_continue["Process"].setVisible(summary)
        self._primary(w.reduce_button, summary)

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
            w.inspector_dock.setVisible(w.stage == "Prepare")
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
        can_prepare = prepared or all(w.session["sources"][k] for k in ("projections", "white", "dark"))
        adopted = bool(geometry.get("adopted"))
        text, ready = {
            "Dataset": ("Add projections, white and dark fields, set binning, then Continue."
                        if not can_prepare else "Continue to review preparation.", can_prepare),
            "Geometry": ("Finish preparation in Preprocessing first." if not current else
                         "Geometry adopted. Continue to tune reconstruction settings." if adopted else
                         "Estimate and adopt geometry, or continue with the working values.", current),
            "Trials": ("Finish preparation in Preprocessing first." if not current else
                       "Run variants on the selected rows to test the settings."
                       if w.reconstruction_comparison.tabs.currentWidget() is w.reconstruction_comparison.setup else
                       "Select a variant to use its settings in Run." if trials else
                       "Run variants in Setup to compare their results here.",
                       current),
            "Run": ("Open Jobs / Activity for progress and saved slices."
                    if w._run_in_progress(w._real_run_dir) else
                    "A volume is ready to view." if volume else
                    "Finish preparation in Preprocessing first." if not current else
                    "Run a reconstruction to create a volume for Postprocessing.", volume),
        }[active]
        self.status[active].setText(text)
        if active == "Run":
            chosen = next((trial for trial in trials if trial.get("promoted")), None)
            if chosen is not None:
                self.status[active].setText(f"Settings loaded from {chosen['name']}\n{text}")
        step = self.continue_buttons.get(active)
        if step is not None:
            step.setEnabled(ready and not busy)
            self._primary(step, ready and active != "Trials" and (active != "Geometry" or adopted))
        if active == "Geometry":
            self._primary(w.adopt_button, not adopted)
