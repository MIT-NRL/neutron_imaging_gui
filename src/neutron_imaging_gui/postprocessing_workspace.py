"""Embedded tools for inspecting and processing reconstructed volumes."""

from __future__ import annotations

import numpy as np
from qtpy import QtCore, QtWidgets

from .volume_checkpoint import CROP_STAGE_PREFIX, POSTPROCESS_STAGE_PREFIX, SAVED_PREFIX, WORKING_PREFIX, is_volume_stage
from .volume_export import volume_world_origin
from .volume_postprocessing import POSTPROCESS_METHODS, VolumeFilterPanel, VolumeSliceComparison
from .workspace import button, label


POSTPROCESSED_VOLUME_TITLE = "Postprocessed volume"


def processing_history(metadata):
    history = metadata.get("volume_workflow", {}).get("history")
    if history is None:
        operation = metadata.get("volume_postprocessing", {})
        steps = dict(operation.get("steps") or {})
        crop = metadata.get("volume_crop")
        if crop:
            steps.setdefault("crop", crop["bounds"])
        method = operation.get("method")
        if method in POSTPROCESS_METHODS:
            steps.setdefault("rings" if method == "ring" else "filter", operation)
        history = [{"steps": steps}] if steps else []

    batches = []
    for entry in history:
        steps = entry["steps"]
        lines = []
        if "crop" in steps:
            ranges = ", ".join(f"{axis} {start}:{stop}" for axis, (start, stop) in zip("ZYX", steps["crop"]))
            lines.append(f"Crop (start:stop) · {ranges}")
        for key in ("filter", "rings"):
            if key in steps:
                operation = steps[key]
                method = operation["method"]
                parameters = ", ".join(
                    f"{name.replace('_', ' ')} = {value if value is not None else 'auto'}"
                    for name, value in operation.get("parameters", {}).items()
                )
                title = POSTPROCESS_METHODS.get(method, method)
                lines.append(f"{title} · {parameters}" if parameters else title)
        if lines:
            batches.append("\n".join(lines))
    return batches


def _reference_stages(handle):
    return [
        stage for stage in handle.store.list_stages()
        if is_volume_stage(stage["name"]) and stage["name"] != handle.reconstruction_stage
    ]


def _checkpoint_title(stage):
    name = stage["name"]
    if name.startswith(SAVED_PREFIX):
        return name.removeprefix(SAVED_PREFIX)
    if name.startswith(WORKING_PREFIX):
        return POSTPROCESSED_VOLUME_TITLE
    if name.startswith(CROP_STAGE_PREFIX):
        title = "Crop"
    elif name.startswith(POSTPROCESS_STAGE_PREFIX):
        method = stage["metadata"].get("volume_postprocessing", {}).get("method")
        title = POSTPROCESS_METHODS.get(method, "Filtered volume")
    else:
        title = "Reconstruction"
    return f"{title} · {name.rsplit('-', 1)[-1][:8]}"


def _read_comparison(target, reference_stage, reference, index):
    """Read only the shared axial field on a common physical voxel grid."""
    from .live_backend import open_dataset

    if not target.has_stage(reference_stage):
        raise ValueError("The reference checkpoint is no longer available.")
    if reference is None or reference.reconstruction_stage != reference_stage:
        reference = open_dataset(target.run_dir, reconstruction_stage=reference_stage)
    spacing = np.asarray(target.volume_spacing_mm)
    if (target.volume_metadata.get("units") != reference.volume_metadata.get("units")
            or not np.allclose(spacing, reference.volume_spacing_mm, rtol=1e-6, atol=0)):
        raise ValueError("Choose volumes with matching voxel spacing and intensity units.")
    shift = (np.asarray(volume_world_origin(target)) - volume_world_origin(reference)) / spacing
    offset = np.rint(shift).astype(int)
    if not np.allclose(shift, offset, atol=1e-4, rtol=0):
        raise ValueError("The volume origins do not fall on a common voxel grid.")
    start = np.maximum(0, -offset)
    stop = np.minimum(target.volume.shape, np.asarray(reference.volume.shape) - offset)
    if np.any(start >= stop):
        raise ValueError("The selected volumes have no overlapping voxels.")
    if not start[0] <= index < stop[0]:
        origin = target.volume_index_origin[0]
        raise ValueError(f"Choose an overlapping Z slice from {origin + start[0]} to {origin + stop[0] - 1}.")
    stride = max(1, (int(max(stop[1:] - start[1:])) + 1199) // 1200)
    target_y, target_x = (slice(int(lo), int(hi), stride) for lo, hi in zip(start[1:], stop[1:]))
    source_y, source_x = (
        slice(int(lo + delta), int(hi + delta), stride)
        for lo, hi, delta in zip(start[1:], stop[1:], offset[1:])
    )
    before = np.asarray(reference.volume[int(index + offset[0]), source_y, source_x])
    after = np.asarray(target.volume[index, target_y, target_x])
    if not target.has_stage(reference_stage):
        raise ValueError("The reference checkpoint is no longer available.")
    dtype = np.result_type(before.dtype, after.dtype, np.float32)
    return reference, before.astype(dtype, copy=False), after.astype(dtype, copy=False), stride


class _CompareSignals(QtCore.QObject):
    finished = QtCore.Signal(object, str)


class _CompareTask(QtCore.QRunnable):
    def __init__(self, read, *args):
        super().__init__()
        self.read = read
        self.args = args
        self.signals = _CompareSignals()

    def run(self):
        try:
            value = self.read(*self.args)
        except Exception as exc:
            self.signals.finished.emit(None, str(exc) or type(exc).__name__)
        else:
            self.signals.finished.emit(value, "")


class VolumeComparisonPanel(QtWidgets.QWidget):
    def __init__(self, handle, index, parent=None, *, pool=None):
        super().__init__(parent)
        self._pool = pool or QtCore.QThreadPool.globalInstance()
        self.handle = handle
        self._reference = None
        self._task = None
        self._active_request = None
        self._pending = None
        self._closed = False
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.controls = QtWidgets.QGroupBox("Comparison", self)
        form = QtWidgets.QFormLayout(self.controls)
        self.reference = QtWidgets.QComboBox()
        self.reference.setAccessibleName("Comparison reference volume")
        form.addRow("Before", self.reference)
        target = _checkpoint_title({"name": handle.reconstruction_stage, "metadata": handle.volume_metadata})
        form.addRow("After", label(target))
        navigation = QtWidgets.QHBoxLayout()
        self.z = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.z.setTracking(False)
        self.z.setAccessibleName("Comparison axial Z slice")
        self.z.setRange(0, handle.volume.shape[0] - 1)
        self.z.setValue(index)
        self.z_label = label("")
        navigation.addWidget(self.z_label)
        navigation.addWidget(self.z, 1)
        layout.addLayout(navigation)
        self.comparison = VolumeSliceComparison(handle.volume_spacing_mm, self)
        layout.addWidget(self.comparison, 1)
        self.status = label("Finding saved volumes…", muted=True)
        self.reference.currentIndexChanged.connect(self._queue)
        self.z.valueChanged.connect(self._queue)
        self._queue()
        self._start_task(_reference_stages, (handle,), self._references_ready)

    def _start_task(self, read, args, finished):
        self._task = _CompareTask(read, *args)
        self._task.signals.finished.connect(finished, QtCore.Qt.QueuedConnection)
        self._pool.start(self._task)

    @QtCore.Slot(object, str)
    def _references_ready(self, stages, error):
        self._task = None
        if self._closed:
            return
        if not stages:
            self.status.setText(error or "Save a second volume checkpoint to compare slices.")
            return
        metadata = self.handle.volume_metadata
        if self.handle.reconstruction_stage.startswith(CROP_STAGE_PREFIX):
            operation = metadata.get("volume_crop", {})
        else:
            operation = metadata.get("volume_postprocessing", {})
        source = operation.get("source_stage")
        with QtCore.QSignalBlocker(self.reference):
            for stage in stages:
                self.reference.addItem(_checkpoint_title(stage), stage["name"])
            self.reference.setCurrentIndex(max(0, self.reference.findData(source)))
        self._queue()

    def _queue(self, *_):
        self.z_label.setText(f"Axial Z {self.handle.volume_index_origin[0] + self.z.value():g}")
        stage = self.reference.currentData()
        if self._closed or stage is None:
            return
        if self._reference is not None and stage != self._reference.reconstruction_stage:
            self.comparison.clear()
        self._pending = (stage, self.z.value())
        self.status.setText("Loading aligned slices…")
        self._start_pending()

    def _start_pending(self):
        if self._pending is not None and self._task is None:
            self._active_request = self._pending
            self._pending = None
            stage, index = self._active_request
            args = self.handle, stage, self._reference, index
            self._start_task(_read_comparison, args, self._slices_ready)

    @QtCore.Slot(object, str)
    def _slices_ready(self, result, error):
        self._task = None
        if self._closed:
            return
        if result is not None:
            self._reference, before, after, stride = result
        if self._active_request == (self.reference.currentData(), self.z.value()):
            if result is None:
                self.comparison.clear()
                self.status.setText(error)
            else:
                units = {"inverse_mm": "mm⁻¹", "inverse_pixel": "pixel⁻¹"}.get(
                    self.handle.volume_metadata.get("units"), ""
                )
                self.comparison.show_slices(before, after, stride, units)
                text = "Comparison uses the overlapping part of the saved volumes."
                self.status.setText(text + (f" Showing every {stride} pixels." if stride > 1 else ""))
            self._pending = None
        self._start_pending()

    def stop(self):
        self._closed = True
        self._pending = None


class PostprocessingWorkspace(QtWidgets.QTabWidget):
    SECTIONS = {
        "overview": "Overview",
        "crop": "Crop",
        "filter": "Denoise",
        "rings": "Ring Removal",
        "view": "X/Y/Z slices",
        "compare": "Compare",
        "history": "History",
        "analyze": "Analyze",
        "export": "Export",
    }

    PROCESSING = ("overview", "crop", "filter", "rings")
    NEXT_STEP = {"crop": "filter", "filter": "rings", "rings": "analyze"}

    def __init__(self, window, viewer):
        super().__init__()
        self.window = window
        self.viewer = viewer
        self.handle = None
        self.section = "view"
        self._last_section = {"Postprocess": "overview", "Results": "view"}
        self._active = False
        self._busy = False
        self._pool = QtCore.QThreadPool(self)
        self._pool.setMaxThreadCount(3)
        self._panels = {}
        self._sidebars = {}
        self._pages = {"view": viewer}
        self._placeholders = {}
        for key, title in self.SECTIONS.items():
            if key == "view":
                self.addTab(viewer, title)
                continue
            page = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(page)
            layout.setContentsMargins(8, 8, 8, 8)
            self.addTab(page, title)
            self._pages[key] = page
            if key not in ("export", "history"):
                message = label("Open a completed reconstruction to use this tool.", muted=True)
                message.setAlignment(QtCore.Qt.AlignCenter)
                layout.addWidget(message, 1)
                self._placeholders[key] = message
        self.setCurrentWidget(viewer)
        self._build_export()
        self.history_text = QtWidgets.QPlainTextEdit()
        self.history_text.setReadOnly(True)
        self.history_text.setAccessibleName("Postprocessing history")
        self.history_text.setPlaceholderText("Open a reconstructed volume to see its postprocessing history.")
        self._pages["history"].layout().addWidget(self.history_text)
        self.currentChanged.connect(self._section_changed)
        self.viewer.viewChanged.connect(self._sync_export)
        self.tabBar().setStyleSheet("QTabBar::tab { padding: 5px 5px; }")
        self.tabBar().hide()

    def _build_export(self):
        layout = self._pages["export"].layout()
        self.export_summary = label("", muted=True)
        layout.addWidget(self.export_summary)
        self.window.export_volume_button.setText("Export axial slice…")
        self.export_stack = button("Export volume…", self.window.export_volume_stack)
        self.export_analysis = button("Analyze or export another plane or ROI", lambda: self.open_section("analyze"))
        self.export_stack.setProperty("primary", True)
        self.export_stack.setToolTip("Export the selected volume with voxel spacing and provenance.")
        self.window.export_volume_button.setToolTip("Save the axial slice at the viewer crosshair.")
        for action in (self.export_stack, self.window.export_volume_button, self.export_analysis):
            layout.addWidget(action, alignment=QtCore.Qt.AlignLeft)
        layout.addStretch()

    def _sync_export(self):
        if self.handle is not None:
            z = self.viewer.native_indices()[0] + self.handle.volume_index_origin[0]
            shape = " × ".join(map(str, self.handle.volume.shape))
            title = _checkpoint_title({"name": self.handle.reconstruction_stage, "metadata": self.handle.volume_metadata})
            self.export_summary.setText(f"{title} · {shape} voxels (Z × Y × X) · axial Z {z:g}")
        else:
            self.export_summary.setText("Synthetic volume" if self.window.session["demo"]
                                        else "Open a completed reconstruction to export.")
        ready = not self._busy and (self.handle is not None or self.window.session["demo"])
        self.window.export_volume_button.setEnabled(ready)
        self.export_stack.setEnabled(not self._busy and self.handle is not None)
        self.export_analysis.setEnabled(self.handle is not None)

    def sync(self, handle, *, active, busy):
        if handle is not self.handle:
            self.clear()
            self.handle = handle
            if handle is not None:
                batches = processing_history(handle.volume_metadata)
                history = "\n\n".join(f"Run {index}\n{batch}" for index, batch in enumerate(batches, 1))
                self.history_text.setPlainText(history or "No postprocessing recorded for this volume.")
        self._active = active
        self._busy = busy
        self.tabBar().setVisible(active)
        if active:
            stage = self.window.stage
            if self.stage_for(self.section) != stage:
                self.section = self._last_section[stage]
            self._last_section[stage] = self.section
        with QtCore.QSignalBlocker(self):
            for index, key in enumerate(self.SECTIONS):
                self.setTabVisible(index, self.stage_for(key) == (self.window.stage if active else "Results"))
            self.setCurrentWidget(self._pages[self.section if active else "view"])
        self._show_tool()
        for key, panel in self._panels.items():
            if key in ("filter", "rings"):
                panel.set_busy(busy)
                panel.skip_button.setEnabled(not busy)
            elif key in ("overview", "crop", "compare"):
                panel.setEnabled(not busy)
        self._sync_export()

    @classmethod
    def stage_for(cls, section):
        return "Postprocess" if section in cls.PROCESSING else "Results"

    def open_section(self, section, *, restore=False):
        if not isinstance(section, str) or section not in self.SECTIONS:
            section = "overview" if self.window.stage == "Postprocess" else "view"
        stage = self.stage_for(section)
        self._last_section[stage] = self.section = section
        if not self._active:
            return
        if stage != self.window.stage:
            self.window.set_stage(stage, "Tomography")
            return
        if restore:
            with QtCore.QSignalBlocker(self):
                self.setCurrentWidget(self._pages[section])
        else:
            self.setCurrentWidget(self._pages[section])
        self._show_tool()

    def _section_changed(self, index):
        if not self._active or index < 0:
            return
        self.section = tuple(self.SECTIONS)[index]
        self._last_section[self.window.stage] = self.section
        self._show_tool()
        self.window.mark_dirty()

    def _show_tool(self):
        self._ensure_current()
        self._sync_sidebar()

    def _ensure_current(self):
        if not self._active or self.handle is None:
            return
        key = self.section
        if key == "overview":
            from .postprocessing_overview import PostprocessingOverview

            if key not in self._panels:
                self._install_tool(key, PostprocessingOverview(self))
            overview = self._panels[key]
            overview.setEnabled(not self._busy)
            overview.refresh()
            return
        self._ensure_panel(key)

    def step_panel(self, key):
        self._ensure_panel(key)
        return self._panels[key]

    def _ensure_panel(self, key):
        if key in self._panels or key not in self._placeholders:
            return
        indices = self.viewer.native_indices()
        if key in ("filter", "rings"):
            methods = ("ring",) if key == "rings" else tuple(m for m in POSTPROCESS_METHODS if m != "ring")
            panel = VolumeFilterPanel(self.handle, indices[0], methods=methods, embedded=True, pool=self._pool,
                                      memory_budget=self.window.memory_spin.value,
                                      cpu_budget=self.window.cpu_spin.value)
            panel.set_busy(self._busy)
            panel.previewProgress.connect(self.window._show_preview_progress)
            panel.analyzeRequested.connect(lambda: self._open_analysis_preview(panel))
        elif key == "crop":
            from .volume_crop_dialog import VolumeCropEditor

            panel = VolumeCropEditor(self.handle, self.window.demo, indices, embedded=True)
            panel.setEnabled(not self._busy)
        elif key == "compare":
            panel = VolumeComparisonPanel(self.handle, indices[0], pool=self._pool)
            self._comparison_actions(panel)
            panel.setEnabled(not self._busy)
        else:
            panel = self._analysis(indices, self.viewer.levels.snapshot())
        if key in self.NEXT_STEP:
            panel.saveRequested.connect(lambda: self.window._process_volume_step(panel, key))
            target = self.NEXT_STEP[key]
            if key == "rings" and self.handle.reconstruction_stage.startswith((WORKING_PREFIX, SAVED_PREFIX)):
                target = "compare"
            panel.skip_button = button("Skip", lambda: self._skip_step(key, target),
                                       tip=f"Keep the current volume and open {self.SECTIONS[target]}.")
            panel.skip_button.setEnabled(not self._busy)
            panel.add_button = button("Add to plan", lambda: self._add_step(key),
                                      tip="Return to Overview without writing a volume.")
        self._install_tool(key, panel)

    def _skip_step(self, key, target):
        if "overview" in self._panels:
            self._panels["overview"].enabled_steps[key].setChecked(False)
        self.open_section(target)

    def _add_step(self, key):
        self.open_section("overview")
        self._panels["overview"].enabled_steps[key].setChecked(True)

    def save_as(self):
        from .working_volume import save_as

        handle = self.handle
        title, ok = QtWidgets.QInputDialog.getText(self, "Save postprocessed volume as", "Volume name")
        if not ok:
            return

        def saved(name):
            self.window._rebuild_tree()
            self.window.mark_dirty()
            self.refresh_checkpoints()
            self.window.live_status.setText(f"Saved volume · {name.removeprefix(SAVED_PREFIX)}")

        self.window._start_operation("Saving postprocessed volume…", lambda *_: save_as(handle, title), saved,
                                     cancellable=False, show_activity=False)

    def reprocess_entry(self, index, z=None):
        from neutron_imaging_tools.workflow_runner import _run_lock
        from .working_volume import current_identity, process_working, replay_groups, workflow

        handle = self.handle
        window = self.window
        plan = workflow(handle)
        history = plan["history"]
        steps = history[index]["steps"]
        section = "overview" if len(steps) > 1 else next(iter(steps))
        indices = list(self.viewer.native_indices())
        if z is not None:
            indices[0] = z
        for entry in history[index:]:
            if "crop" in entry["steps"]:
                indices = [i + lo for i, (lo, _) in zip(indices, entry["steps"]["crop"])]
        if window._run_in_progress(str(handle.run_dir)):
            window.live_status.setText("Wait for the active job before reprocessing.")
            return
        prefix = replay_groups(history[:index], window.cpu_spin.value(), window.memory_spin.value())

        def rebuild(progress, cancel):
            with _run_lock(handle.run_dir):
                original = window._backend().open_dataset(handle.run_dir, reconstruction_stage=plan["source_stage"])
                if not prefix:
                    return original
                try:
                    expected = (handle.volume_identity if handle.reconstruction_stage.startswith(WORKING_PREFIX)
                                else current_identity(handle))
                    name = process_working(original, prefix, progress, cancel, expected=expected)
                finally:
                    original.volume.store.close()
                return window._backend().open_dataset(handle.run_dir, reconstruction_stage=name)

        def opened(result):
            window._select_volume_checkpoint(result, indices=indices, section=section)
            panel = self._panels[section]
            if section == "overview":
                panel.restore_steps(steps)
            elif section == "crop":
                panel.set_bounds(steps["crop"])
            else:
                panel.restore_settings(steps[section])

        window._start_operation("Restoring input for reprocessing…", rebuild, opened, show_activity=False)

    def _comparison_actions(self, panel):
        handle = panel.handle
        if handle.reconstruction_stage.startswith((WORKING_PREFIX, SAVED_PREFIX)):
            from .working_volume import workflow

            history = workflow(handle)["history"]
            step = next(key for key in ("rings", "filter", "crop") if key in history[-1]["steps"])
            target = self.NEXT_STEP[step]
            panel.reprocess_button = button(
                "Reprocess", lambda: self.reprocess_entry(len(history) - 1, panel.z.value()),
                tip="Rebuild the previous input. Use Save as first to keep this version.",
            )
            panel.next_button = button(f"Continue to {self.SECTIONS[target]}", lambda: self.open_section(target),
                                       primary=True)
            return
        if handle.reconstruction_stage.startswith(CROP_STAGE_PREFIX):
            operation = handle.volume_metadata["volume_crop"]
            step = "crop"
        elif handle.reconstruction_stage.startswith(POSTPROCESS_STAGE_PREFIX):
            operation = handle.volume_metadata["volume_postprocessing"]
            if operation.get("method") not in POSTPROCESS_METHODS:
                return
            step = "rings" if operation["method"] == "ring" else "filter"
        else:
            return

        target = self.NEXT_STEP[step]
        title = "Postprocessing" if operation.get("steps") else self.SECTIONS[step]
        panel.reprocess_button = button(
            "Reprocess", lambda: self._reprocess(step, operation, panel.z.value()),
            tip=f"Reopen the original input and edit the saved {title} settings.",
        )
        panel.next_button = button(f"Continue to {self.SECTIONS[target]}", lambda: self.open_section(target),
                                   primary=True)

    def _reprocess(self, step, operation, z):
        window = self.window
        run_dir = self.handle.run_dir
        indices = (z, *self.viewer.native_indices()[1:])
        steps = operation.get("steps", {})
        bounds = operation.get("bounds") if step == "crop" else steps.get("crop")
        if bounds:
            indices = tuple(i + lo for i, (lo, _) in zip(indices, bounds))

        def opened(handle):
            window._select_volume_checkpoint(handle, indices=indices, section="overview" if steps else step)
            panel = self._panels[self.section]
            if steps:
                panel.restore_steps(steps)
            elif step == "crop":
                panel.set_bounds(operation["bounds"])
            else:
                panel.restore_settings(operation)

        window._start_operation(
            "Opening original volume for reprocessing…",
            lambda progress, cancel: window._backend().open_dataset(
                run_dir, reconstruction_stage=operation["source_stage"],
            ),
            opened, show_activity=False,
        )

    def _analysis(self, indices, display, preview=None):
        from .volume_analysis import VolumeAnalysisPanel

        return VolumeAnalysisPanel(
            self.handle, indices, display=display, preview=preview, pool=self._pool,
            crosshair=self.viewer.native_indices if preview is None else None,
        )

    def _open_analysis_preview(self, panel):
        if panel.preview_image is None:
            return
        analysis = self._analysis(
            (panel.slice_index, 0, 0), panel.analysis_display(),
            preview=(panel.preview_image, panel.settings()),
        )
        action = button("Analyze saved volume", self._reset_analysis)
        analysis.layout().insertWidget(0, action, alignment=QtCore.Qt.AlignLeft)
        self._install_tool("analyze", analysis)
        self.open_section("analyze")

    def _reset_analysis(self):
        self._remove_tool("analyze")
        self._show_tool()

    def _install_tool(self, key, panel):
        self._remove_tool(key)
        self._placeholders[key].hide()
        self._pages[key].layout().addWidget(panel, 1)
        self._panels[key] = panel
        if key in self.NEXT_STEP or key in ("overview", "compare"):
            self._install_sidebar(key, panel)

    def _install_sidebar(self, key, panel):
        w = self.window
        inspector, settings = w._inspector_page("Recon Viewer" if key == "compare" else "Postprocessing")
        settings.addWidget(panel.controls)
        settings.addStretch()
        dock = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(dock)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        status = panel.summary if key == "crop" else panel.status
        status.setProperty("muted", True)
        status.setAccessibleName("Step status")
        layout.addWidget(status)
        if key in self.NEXT_STEP:
            secondary = QtWidgets.QHBoxLayout()
            if key != "crop":
                secondary.addWidget(panel.analyze_button, 1)
            secondary.addWidget(panel.add_button, 1)
            layout.addLayout(secondary)
            actions = QtWidgets.QHBoxLayout()
            for action in (panel.preview_button, panel.save_button, panel.skip_button):
                actions.addWidget(action, 1)
            layout.addLayout(actions)
        elif key == "overview":
            layout.addWidget(panel.run_button)
            layout.addWidget(button("Skip to Recon Viewer", lambda: self.open_section("view")))
        elif hasattr(panel, "reprocess_button"):
            actions = QtWidgets.QHBoxLayout()
            actions.addWidget(panel.reprocess_button)
            actions.addWidget(panel.next_button, 1)
            layout.addLayout(actions)
        if self.handle.reconstruction_stage.startswith(WORKING_PREFIX):
            layout.addWidget(button("Save as…", self.save_as, tip="Keep this version when you postprocess it again."))
        resources = QtWidgets.QHBoxLayout()
        budget = label("", muted=True)
        resources.addWidget(budget, 1)
        resources.addWidget(button("Resources…", self._resources))
        layout.addLayout(resources)
        dock.hide()
        w.inspector_dock_layout.addWidget(dock)
        self._sidebars[key] = inspector, dock, budget

    def _resources(self):
        self.window.show_resource_budget()
        self._show_tool()

    def _sync_sidebar(self):
        w = self.window
        current = self.section if self._active else None
        for key, (inspector, dock, budget) in self._sidebars.items():
            dock.setVisible(key == current)
            if key == current:
                inspector.setEnabled(not self._busy)
                dock.setEnabled(not self._busy)
                budget.setText(f"{w.cpu_spin.value()} CPUs · {w.memory_spin.value()} GiB")
                if w.inspectors.currentWidget() is not inspector:
                    w.inspectors.setCurrentWidget(inspector)
                    w.inspector.verticalScrollBar().setValue(0)
        if self._active:
            w.inspector_dock.setVisible(self.has_sidebar)
            w.page_context.setVisible(self.has_sidebar)
            w.page_context.setText(
                "Process all updates the postprocessed volume. Add to plan queues settings for Overview."
                if current in self.NEXT_STEP else "Scientific workspace · operations run only when requested"
            )
        w.inspector_column.setVisible(w.inspector_action.isChecked() and (not self._active or self.has_sidebar))

    @property
    def has_sidebar(self):
        return self._active and self.section in self._sidebars

    def _remove_tool(self, key):
        panel = self._panels.pop(key, None)
        if key in self._sidebars:
            inspector, dock, _ = self._sidebars.pop(key)
            self.window.inspectors.removeWidget(inspector)
            self.window.inspector_dock_layout.removeWidget(dock)
            dock.hide()
            dock.deleteLater()
            inspector.deleteLater()
        if panel is not None:
            if key == "crop":
                panel.viewer.set_volume(None)
                panel.viewer._slice_pool.waitForDone()
            elif key != "overview":
                panel.stop()
            self._pages[key].layout().removeWidget(panel)
            panel.hide()
            panel.deleteLater()
        self._placeholders[key].show()

    def stop(self):
        self._active = False
        for key, panel in self._panels.items():
            if key == "crop":
                panel.viewer.set_volume(None)
            elif key != "overview":
                panel.stop()
        self._pool.clear()

    def shutdown_pools(self):
        yield self._pool
        if "crop" in self._panels:
            yield self._panels["crop"].viewer._slice_pool

    def clear(self):
        self._last_section = {"Postprocess": "overview", "Results": "view"}
        for key in tuple(self._panels):
            self._remove_tool(key)
        self.handle = None
        self.history_text.clear()

    def refresh_checkpoints(self):
        self._remove_tool("compare")
        self._show_tool()
