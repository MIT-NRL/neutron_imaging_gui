"""Embedded tools for inspecting and processing reconstructed volumes."""

from __future__ import annotations

import numpy as np
from qtpy import QtCore, QtWidgets

from .volume_checkpoint import CROP_STAGE_PREFIX, POSTPROCESS_STAGE_PREFIX, is_volume_stage
from .volume_export import volume_world_origin
from .volume_postprocessing import POSTPROCESS_METHODS, VolumeFilterPanel, VolumeSliceComparison
from .workspace import button, label


def _reference_stages(handle):
    return [
        stage for stage in handle.store.list_stages()
        if is_volume_stage(stage["name"]) and stage["name"] != handle.reconstruction_stage
    ]


def _checkpoint_title(stage):
    name = stage["name"]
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
    def __init__(self, handle, index, parent=None):
        super().__init__(parent)
        self.handle = handle
        self._reference = None
        self._task = None
        self._active_request = None
        self._pending = None
        self._closed = False
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        form = QtWidgets.QFormLayout()
        self.reference = QtWidgets.QComboBox()
        self.reference.setAccessibleName("Comparison reference volume")
        form.addRow("Before", self.reference)
        target = _checkpoint_title({"name": handle.reconstruction_stage, "metadata": handle.volume_metadata})
        form.addRow("After", label(target))
        layout.addLayout(form)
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
        layout.addWidget(self.status)
        self.reference.currentIndexChanged.connect(self._queue)
        self.z.valueChanged.connect(self._queue)
        self._queue()
        self._start_task(_reference_stages, (handle,), self._references_ready)

    def _start_task(self, read, args, finished):
        self._task = _CompareTask(read, *args)
        self._task.signals.finished.connect(finished, QtCore.Qt.QueuedConnection)
        QtCore.QThreadPool.globalInstance().start(self._task)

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
        "view": "View",
        "filter": "Denoise",
        "rings": "Ring Removal",
        "crop": "Crop",
        "compare": "Compare",
        "analyze": "Analyze",
        "export": "Export",
    }

    def __init__(self, window, viewer):
        super().__init__()
        self.window = window
        self.viewer = viewer
        self.handle = None
        self.section = "view"
        self._active = False
        self._busy = False
        self._panels = {}
        self._pages = {"view": viewer}
        self._placeholders = {}
        self.addTab(viewer, self.SECTIONS["view"])
        for key, title in tuple(self.SECTIONS.items())[1:]:
            page = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(page)
            layout.setContentsMargins(8, 8, 8, 8)
            self.addTab(page, title)
            self._pages[key] = page
            if key != "export":
                message = label("Open a completed reconstruction to use this tool.", muted=True)
                message.setAlignment(QtCore.Qt.AlignCenter)
                layout.addWidget(message, 1)
                self._placeholders[key] = message
        self._build_export()
        self.currentChanged.connect(self._section_changed)
        self.viewer.viewChanged.connect(self._sync_export)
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
            self.export_summary.setText(f"{self.handle.reconstruction_stage} · {shape} voxels (Z × Y × X) · axial Z {z:g}")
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
        self._active = active
        self._busy = busy
        self.tabBar().setVisible(active)
        with QtCore.QSignalBlocker(self):
            self.setCurrentWidget(self._pages[self.section if active else "view"])
        self._show_tool()
        for key, panel in self._panels.items():
            if key in ("filter", "rings"):
                panel.set_busy(busy)
            elif key == "crop":
                panel.setEnabled(not busy)
        self._sync_export()

    def open_section(self, section, *, restore=False):
        self.section = section if isinstance(section, str) and section in self.SECTIONS else "view"
        if self._active:
            if restore:
                with QtCore.QSignalBlocker(self):
                    self.setCurrentWidget(self._pages[self.section])
            else:
                self.setCurrentWidget(self._pages[self.section])
            self._show_tool()

    def _section_changed(self, index):
        if not self._active or index < 0:
            return
        self.section = tuple(self.SECTIONS)[index]
        self._show_tool()
        self.window.mark_dirty()

    def _show_tool(self):
        if not self._active or self.handle is None:
            return
        key = self.section
        if key in self._panels or key not in self._placeholders:
            return
        indices = self.viewer.native_indices()
        if key in ("filter", "rings"):
            methods = ("ring",) if key == "rings" else tuple(m for m in POSTPROCESS_METHODS if m != "ring")
            panel = VolumeFilterPanel(self.handle, indices[0], methods=methods,
                                      memory_budget=self.window.memory_spin.value)
            panel.set_busy(self._busy)
            panel.saveRequested.connect(lambda: self.window._save_volume_filter(panel))
            panel.analyzeRequested.connect(lambda: self._open_analysis_preview(panel))
        elif key == "crop":
            from .volume_crop_dialog import VolumeCropEditor

            panel = VolumeCropEditor(self.handle, self.window.demo, indices)
            panel.setEnabled(not self._busy)
            panel.saveRequested.connect(lambda: self.window._save_volume_crop(panel))
        elif key == "compare":
            panel = VolumeComparisonPanel(self.handle, indices[0])
        else:
            panel = self._analysis(indices, self.viewer.levels.snapshot())
        self._install_tool(key, panel)

    def _analysis(self, indices, display, preview=None):
        from .volume_analysis import VolumeAnalysisPanel

        return VolumeAnalysisPanel(
            self.handle, indices, display=display, preview=preview,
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

    def _remove_tool(self, key):
        panel = self._panels.pop(key, None)
        if panel is not None:
            if key == "crop":
                panel.viewer.set_volume(None)
                panel.viewer._slice_pool.waitForDone()
            else:
                panel.stop()
            self._pages[key].layout().removeWidget(panel)
            panel.hide()
            panel.deleteLater()
        self._placeholders[key].show()

    def clear(self):
        for key in tuple(self._panels):
            self._remove_tool(key)
        self.handle = None

    def refresh_checkpoints(self):
        self._remove_tool("compare")
        self._show_tool()
