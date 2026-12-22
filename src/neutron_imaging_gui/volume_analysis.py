"""Inspect reconstructed sections and export ROI analysis."""

from __future__ import annotations

from concurrent.futures import CancelledError
import json
from pathlib import Path
from threading import Event

import numpy as np
from qtpy import QtCore, QtWidgets
import tifffile

from .image_analysis import image_extent, roi_profile, write_profile_csv, write_profile_figure
from .oblique_slice import oblique_plane, read_oblique_slice
from .reconstruction_levels import ReconstructionLevelControls, ReconstructionLevels
from .volume_export import protect_volume_export, volume_world_origin
from .workspace_geometry import _orthogonal_plane
from .workspace_widgets import COLORS, ImageCanvas, plot_widget


_ORTHOGONAL_AXES = {"slice": (0, 2, 1), "coronal": (1, 2, 0), "sagittal": (2, 1, 0)}
_VIEW_LABELS = {"slice": "Axial (Z)", "coronal": "Coronal (Y)", "sagittal": "Sagittal (X)",
                "oblique": "Oblique"}


def project_volume_roi(volume, z_range, roi, method, *, cancel=None, progress=None):
    """Sum or average finite voxels along Z while reading only one ROI plane at a time."""
    start, stop = z_range
    x, y, width, height = roi
    nz, ny, nx = volume.shape
    if not (0 <= start < stop <= nz and 0 <= x < x + width <= nx and 0 <= y < y + height <= ny):
        raise ValueError("Choose a nonempty ROI and Z range inside the volume.")
    if method not in ("sum", "mean"):
        raise ValueError("Choose Sum or Mean projection.")
    total = np.zeros((height, width), dtype=np.float64)
    counts = np.zeros(total.shape, dtype=np.int64)
    for z in range(start, stop):
        if cancel is not None and cancel.is_set():
            raise CancelledError
        plane = np.asarray(volume[z, y:y + height, x:x + width])
        finite = np.isfinite(plane)
        np.add(total, plane, out=total, where=finite)
        counts += finite
        if progress is not None:
            progress((z - start + 1) / (stop - start))
    supported = counts > 0
    if method == "mean":
        np.divide(total, counts, out=total, where=supported)
    total[~supported] = np.nan
    return total


def _coordinates(handle, roi):
    """Return pixel-center X coordinates and pixel-edge Matplotlib image extents."""
    x, y, width, height = roi
    _, dy, dx = handle.volume_spacing_mm
    _, y0, x0 = volume_world_origin(handle)
    return x0 + (x + np.arange(width)) * dx, image_extent(roi, (x0, y0), (dx, dy))


class _AnalysisSignals(QtCore.QObject):
    progress = QtCore.Signal(int)
    finished = QtCore.Signal(object, str)


class _ProjectionTask(QtCore.QRunnable):
    def __init__(self, volume, request):
        super().__init__()
        self.volume = volume
        self.request = request
        self.cancel = Event()
        self.signals = _AnalysisSignals()
        self._last_percent = -1

    def _progress(self, fraction):
        percent = int(100 * fraction)
        if percent != self._last_percent:
            self._last_percent = percent
            self.signals.progress.emit(percent)

    def run(self):
        try:
            result = project_volume_roi(
                self.volume, *self.request, progress=self._progress, cancel=self.cancel,
            )
            if self.cancel.is_set():
                raise CancelledError
            self.signals.finished.emit(result, "")
        except CancelledError:
            self.signals.finished.emit(None, "Projection canceled.")
        except (OSError, ValueError, KeyError, RuntimeError, MemoryError) as exc:
            self.signals.finished.emit(None, str(exc))


class _SliceRead(QtCore.QRunnable):
    def __init__(self, volume, spacing, request):
        super().__init__()
        self.volume = volume
        self.spacing = spacing
        self.request = request
        self.cancel = Event()
        self.signals = _AnalysisSignals()

    def run(self):
        if self.cancel.is_set():
            self.signals.finished.emit(None, "")
            return
        try:
            mode, index = self.request
            if mode == "oblique":
                image = read_oblique_slice(self.volume, self.spacing, index, cancel=self.cancel)
            else:
                image = _orthogonal_plane(self.volume, _ORTHOGONAL_AXES[mode][0], index, self.cancel)
        except CancelledError:
            self.signals.finished.emit(None, "")
        except Exception as exc:
            self.signals.finished.emit(None, str(exc) or type(exc).__name__)
        else:
            self.signals.finished.emit(None if self.cancel.is_set() else image, "")


class _VolumeAnalysis:
    def _build_analysis(self, handle, indices, *, display, preview, async_slices, crosshair, pool=None):
        self._pool = pool or QtCore.QThreadPool.globalInstance()
        self.handle = handle
        self.volume = handle.volume if preview is None else preview[0][None, :, :]
        self.z_offset = 0 if preview is None else indices[0]
        self.preview_settings = None if preview is None else preview[1]
        self.units = {"inverse_mm": "mm⁻¹", "inverse_pixel": "pixel⁻¹"}.get(
            handle.volume_metadata.get("units"), "Intensity",
        )
        self._task = None
        self._projection_request = None
        self._closed = False
        self._async_slices = async_slices and preview is None
        self._slice_task = None
        self._displayed_request = None
        self._slice_request = None
        self._positions = list(indices)
        self._crosshair = crosshair
        layout = QtWidgets.QVBoxLayout(self)
        controls = QtWidgets.QHBoxLayout()
        layout.addLayout(controls)
        controls.addWidget(QtWidgets.QLabel("Slice view"))
        self.slice_view = QtWidgets.QComboBox()
        self.slice_view.setAccessibleName("Slice view")
        for view, label in _VIEW_LABELS.items():
            if preview is None or view == "slice":
                self.slice_view.addItem(label, view)
        controls.addWidget(self.slice_view)
        if crosshair is not None and preview is None:
            use_crosshair = QtWidgets.QPushButton("Use viewer crosshair")
            use_crosshair.clicked.connect(self._use_crosshair)
            controls.addWidget(use_crosshair)
        self.z = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.z.setRange(0, self.volume.shape[0] - 1)
        self.z.setValue(indices[0] - self.z_offset)
        self.z.setTracking(False)
        self.z.setAccessibleName("Axial slice")
        self.slice_label = QtWidgets.QLabel()
        controls.addWidget(self.slice_label)
        controls.addWidget(self.z, 1)
        if preview is not None:
            self.z.hide()
        self.oblique_controls = QtWidgets.QWidget()
        oblique_layout = QtWidgets.QHBoxLayout(self.oblique_controls)
        oblique_layout.setContentsMargins(0, 0, 0, 0)
        self.oblique_angles = []
        self.oblique_pivots = []
        for axis, dim in (("X", 2), ("Y", 1)):
            tilt = QtWidgets.QDoubleSpinBox()
            tilt.setRange(-90, 90)
            tilt.setDecimals(1)
            tilt.setSingleStep(1)
            tilt.setSuffix("°")
            tilt.setKeyboardTracking(False)
            tilt.setAccessibleName(f"Tilt about {axis}")
            tilt.setToolTip("Rotate the plane about the pivot in physical coordinates, X then Y.")
            oblique_layout.addWidget(QtWidgets.QLabel(f"Tilt about {axis}"))
            oblique_layout.addWidget(tilt)
            self.oblique_angles.append(tilt)
            pivot = QtWidgets.QSpinBox()
            pivot.setRange(0, self.volume.shape[dim] - 1)
            pivot.setValue(indices[dim])
            pivot.setKeyboardTracking(False)
            pivot.setAccessibleName(f"Pivot {axis}")
            pivot.setToolTip("Local voxel index of the rotation pivot.")
            oblique_layout.addWidget(QtWidgets.QLabel(f"Pivot {axis}"))
            oblique_layout.addWidget(pivot)
            self.oblique_pivots.append(pivot)
        oblique_layout.addStretch()
        layout.addWidget(self.oblique_controls)
        self.oblique_controls.hide()
        self._slice_timer = QtCore.QTimer(self)
        self._slice_timer.setSingleShot(True)
        self._slice_timer.setInterval(100)
        self._slice_timer.timeout.connect(self._refresh_slice_read)
        self.levels = ReconstructionLevels()
        self.levels.restore(display)
        layout.addWidget(ReconstructionLevelControls(self.levels, self._fit_views))

        settings = QtWidgets.QHBoxLayout()
        self.projection_controls = QtWidgets.QWidget()
        self.projection_controls.setLayout(settings)
        layout.addWidget(self.projection_controls)
        self.projection_controls.setVisible(preview is None)
        settings.addWidget(QtWidgets.QLabel("Z start"))
        self.start = QtWidgets.QSpinBox()
        self.start.setRange(0, self.volume.shape[0] - 1)
        self.start.setValue(self.z.value())
        settings.addWidget(self.start)
        settings.addWidget(QtWidgets.QLabel("Z stop (exclusive)"))
        self.z_stop = QtWidgets.QSpinBox()
        self.z_stop.setRange(1, self.volume.shape[0])
        self.z_stop.setValue(self.z.value() + 1)
        settings.addWidget(self.z_stop)
        self.method = QtWidgets.QComboBox()
        self.method.addItem("Mean across Z", "mean")
        self.method.addItem("Sum across Z", "sum")
        self.method.setToolTip("Mean and sum include only finite voxels at each pixel.")
        settings.addWidget(self.method)
        self.project = QtWidgets.QPushButton("Project ROI")
        settings.addWidget(self.project)
        self.progress = QtWidgets.QProgressBar()
        self.progress.hide()
        settings.addWidget(self.progress, 1)
        settings.addStretch()

        self.tabs = QtWidgets.QTabWidget()
        self.axial = ImageCanvas("Axial slice")
        self.projection = ImageCanvas("Z projection")
        _, dy, dx = handle.volume_spacing_mm
        for canvas in (self.axial, self.projection):
            canvas.view_box.setAspectLocked(True, ratio=dx / dy)
        self.tabs.addTab(self.axial, "Axial (Z)")
        if preview is None:
            self.tabs.addTab(self.projection, "Z projection")
        layout.addWidget(self.tabs, 1)
        from .analysis_panel import AnalysisPanel
        self.region_panel = AnalysisPanel((self.axial,self.projection))
        layout.addWidget(self.region_panel)
        self.axial.roi.addScaleHandle((0, 0), (1, 1))
        self.axial.roi.translateSnap = self.axial.roi.scaleSnap = True
        self.axial.roi.setToolTip("Drag or resize the rectangle to measure the selected region.")
        profile_controls = QtWidgets.QHBoxLayout()
        profile_controls.addWidget(QtWidgets.QLabel("Profile direction"))
        self.profile_axis = QtWidgets.QComboBox()
        self.profile_axis.addItems(["X", "Y"])
        profile_controls.addWidget(self.profile_axis)
        self.profile_statistic = QtWidgets.QComboBox()
        self.profile_statistic.setAccessibleName("ROI profile statistic")
        self.profile_statistic.addItem("Mean", "mean")
        self.profile_statistic.addItem("Sum", "sum")
        profile_controls.addWidget(self.profile_statistic)
        profile_controls.addStretch(1)
        self.export_roi_only = QtWidgets.QCheckBox("Export ROI only")
        self.export_roi_only.setToolTip("Crop the exported section to the ROI. Z projections already cover the ROI.")
        profile_controls.addWidget(self.export_roi_only)
        layout.addLayout(profile_controls)
        self.trace = plot_widget("ROI profile", "X (mm)", self.units)
        self.trace.setMaximumHeight(175)
        self.curve = self.trace.plot(pen=COLORS["teal"])
        layout.addWidget(self.trace)

        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.actions = QtWidgets.QDialogButtonBox()
        self.export_tiff = self.actions.addButton("Export TIFF…", QtWidgets.QDialogButtonBox.ActionRole)
        self.export_profile = self.actions.addButton(
            "Export profile CSV…", QtWidgets.QDialogButtonBox.ActionRole,
        )
        self.export_figure = self.actions.addButton("Export figure…", QtWidgets.QDialogButtonBox.ActionRole)
        layout.addWidget(self.actions)
        self.z.valueChanged.connect(self._show_slice)
        self.slice_view.currentIndexChanged.connect(self._view_changed)
        for control in (*self.oblique_angles, *self.oblique_pivots):
            control.valueChanged.connect(self._oblique_changed)
        self.levels.changed.connect(self._apply_display)
        self.profile_axis.currentTextChanged.connect(self._update_profile)
        self.profile_statistic.currentIndexChanged.connect(self._update_profile)
        self.tabs.currentChanged.connect(self._tab_changed)
        self.axial.roi.sigRegionChangeFinished.connect(self._settings_changed)
        self.start.valueChanged.connect(self._settings_changed)
        self.z_stop.valueChanged.connect(self._settings_changed)
        self.method.currentIndexChanged.connect(self._settings_changed)
        self.project.clicked.connect(self._start_or_cancel)
        self.export_tiff.clicked.connect(lambda: self._export("tiff"))
        self.export_profile.clicked.connect(lambda: self._export("csv"))
        self.export_figure.clicked.connect(lambda: self._export("figure"))
        self._show_slice(self.z.value())
        self._settings_changed()

    def _show_slice(self, index):
        if self._closed:
            return
        mode = self.slice_view.currentData()
        normal = 0 if mode == "oblique" else _ORTHOGONAL_AXES[mode][0]
        self._positions[normal] = index + self.z_offset
        value = oblique_plane(
            self.volume.shape, self.handle.volume_spacing_mm, self._positions,
            tuple(control.value() for control in self.oblique_angles),
        ) if mode == "oblique" else index
        request = self._slice_request = (mode, value)
        if mode == "slice" and not self._async_slices:
            self._display_slice(request, np.asarray(self.volume[index, :, :]))
            return
        if self._slice_task is not None and self._slice_task.request != request:
            self._slice_task.cancel.set()
        if request == self._displayed_request:
            self._set_slice_label(index)
        else:
            self._set_slice_label(index, " · Loading…")
            if mode == "oblique":
                self._slice_timer.start()
            else:
                self._slice_timer.stop()
                self._refresh_slice_read()
        self._update_project_button()
        self._update_profile()

    def _view_changed(self, *_):
        mode = self.slice_view.currentData()
        normal = 0 if mode == "oblique" else _ORTHOGONAL_AXES[mode][0]
        self.oblique_controls.setVisible(mode == "oblique")
        self.projection_controls.setVisible(self.preview_settings is None and mode == "slice")
        with QtCore.QSignalBlocker(self.z):
            self.z.setRange(0, self.volume.shape[normal] - 1)
            self.z.setValue(self._positions[normal] - self.z_offset)
        self._sync_oblique_pivots()
        self.z.setAccessibleName("Oblique pivot Z" if mode == "oblique" else _VIEW_LABELS[mode])
        self.tabs.setTabText(0, _VIEW_LABELS[mode])
        self._displayed_request = None
        self.tabs.setCurrentWidget(self.axial)
        if self.tabs.count() > 1:
            self.tabs.setTabEnabled(1, mode == "slice")
        self.axial.set_image(None)
        if self._task is not None:
            self._task.cancel.set()
        self._projection_request = None
        self.projection.set_image(None)
        self._show_slice(self.z.value())
        self._settings_changed()

    def _sync_oblique_pivots(self):
        for axis, control in zip((2, 1), self.oblique_pivots):
            with QtCore.QSignalBlocker(control):
                control.setValue(self._positions[axis])

    def _use_crosshair(self):
        self._positions = list(self._crosshair())
        self._view_changed()

    def _oblique_changed(self, *_):
        if self.slice_view.currentData() == "oblique":
            self._positions[2], self._positions[1] = (control.value() for control in self.oblique_pivots)
            self._show_slice(self.z.value())

    def _refresh_slice_read(self):
        if self._closed or self._slice_task is not None or self._slice_request == self._displayed_request:
            return
        self._slice_task = _SliceRead(self.volume, self.handle.volume_spacing_mm, self._slice_request)
        self._slice_task.signals.finished.connect(self._slice_finished, QtCore.Qt.QueuedConnection)
        self._pool.start(self._slice_task)

    def _slice_finished(self, image, error):
        request = self._slice_task.request
        canceled = self._slice_task.cancel.is_set()
        self._slice_task = None
        if self._closed:
            return
        if request != self._slice_request or canceled:
            if not self._slice_timer.isActive():
                self._refresh_slice_read()
        elif image is not None:
            self._display_slice(request, image)
        else:
            self._set_slice_label(self.z.value(), " · Slice read failed", error)

    def _set_slice_label(self, index, status="", error=""):
        mode = self.slice_view.currentData()
        normal = 0 if mode == "oblique" else _ORTHOGONAL_AXES[mode][0]
        label = "Pivot Z" if mode == "oblique" else _VIEW_LABELS[mode]
        self.slice_label.setText(
            f"{label} {index + self.z_offset}/{self.handle.volume.shape[normal] - 1}{status}",
        )
        self.slice_label.setToolTip(error)

    def _display_slice(self, request, image):
        mode, value = request
        _, spacing, _ = self._plane_axes(mode, value)
        self.axial.view_box.setAspectLocked(True, ratio=spacing[0] / spacing[1])
        if mode == "oblique":
            ax, ay = value.angles_xy
            title = (f"Oblique · X {ax:g}° · Y {ay:g}° · "
                     f"{spacing[0]:.4g} × {spacing[1]:.4g} mm sample spacing")
        else:
            normal = _ORTHOGONAL_AXES[mode][0]
            index = value + self.z_offset
            position = volume_world_origin(self.handle)[normal] + index * self.handle.volume_spacing_mm[normal]
            name = "Filtered preview" if self.preview_settings else _VIEW_LABELS[mode]
            title = f"{name} {index} · {position:.4g} mm"
        self._displayed_request = request
        self.axial.set_image(image, title)
        self.axial.set_roi_visible(True, "profile")
        self._set_slice_label(self.z.value())
        self._update_project_button()
        self._tab_changed()

    def _fit_views(self):
        for canvas in (self.axial, self.projection):
            canvas.fit()

    def _apply_display(self):
        for canvas in (self.axial, self.projection):
            self.levels.apply(canvas)

    def _tab_changed(self, *_):
        self.levels.set_images((self.tabs.currentWidget().image,))
        mode = "slice" if self.tabs.currentWidget() is self.projection else self.slice_view.currentData()
        request_mode, value = self._slice_request or ("slice", None)
        plane = self.tabs.currentWidget().image
        self.region_panel.set_pair((plane,) if plane is not None else None,
                                   context=f"Volume attenuation · {mode} · {self.z.value()}",
                                   space=f"volume-{mode}-{self.tabs.currentIndex()}")
        labels, _, _ = self._plane_axes(mode, value if mode == request_mode else None)
        with QtCore.QSignalBlocker(self.profile_axis):
            for index, label in enumerate(labels):
                self.profile_axis.setItemText(index, label)
        self._update_profile()

    def _request(self):
        return (self.start.value(), self.z_stop.value()), self.axial.roi_bounds(), self.method.currentData()

    def _update_project_button(self):
        if self._task is not None:
            enabled = not self._task.cancel.is_set()
        else:
            enabled = (self.slice_view.currentData() == "slice" and self._displayed_request == self._slice_request
                       and self._displayed_request is not None and self.start.value() < self.z_stop.value())
        self.project.setEnabled(enabled)

    def _settings_changed(self, *_):
        if self._projection_request is not None and self._projection_request != self._request():
            self.projection.set_image(None)
            self._projection_request = None
            self.tabs.setCurrentWidget(self.axial)
        self._update_project_button()
        if self._task is None:
            note = "Drag the ROI to measure a profile."
            if self.preview_settings is None:
                note += " Use Project ROI for the selected Z range."
            self.status.setText(note)
        self._tab_changed()

    def _start_or_cancel(self):
        if self._closed:
            return
        if self._task is not None:
            self._task.cancel.set()
            self.project.setEnabled(False)
            return
        if not self.project.isEnabled():
            return
        self._task = _ProjectionTask(self.volume, self._request())
        self._task.signals.progress.connect(self.progress.setValue)
        self._task.signals.finished.connect(self._projection_finished)
        self.progress.setValue(0)
        self.progress.show()
        self.project.setText("Cancel projection")
        self.status.setText("Reading the selected ROI across Z…")
        self._pool.start(self._task)

    def _projection_finished(self, result, error):
        request = self._task.request
        self._task = None
        if self._closed:
            return
        self.progress.hide()
        self.project.setText("Project ROI")
        self._settings_changed()
        if result is not None and request == self._request():
            self._projection_request = request
            self.projection.set_image(result, self._projection_title())
            self.tabs.setCurrentWidget(self.projection)
            self._tab_changed()
            self.status.setText(self._projection_title())
        else:
            self.status.setText(error or "The ROI or Z range changed. Project the current selection.")

    def _projection_title(self):
        (start, stop), _, method = self._projection_request
        return f"{method.capitalize()} projection across Z {start}–{stop - 1}"

    def _source(self):
        canvas = self.tabs.currentWidget()
        if canvas is self.projection:
            if self._projection_request is None:
                return None
            z_range, roi, method = self._projection_request
            return canvas, roi, z_range, method, self._projection_title(), canvas.image
        if self._displayed_request is None or self._displayed_request != self._slice_request:
            return None
        mode, value = self._displayed_request
        index = value.pivot_zyx[0] if mode == "oblique" else value + self.z_offset
        x, y, width, height = self.axial.roi_bounds()
        sample = self.axial.image[y:y + height, x:x + width]
        return canvas, (x, y, width, height), (index, index + 1), mode, canvas.title_label.text(), sample

    def _plane_axes(self, mode, value=None):
        if mode == "oblique":
            if value is not None:
                return ("U", "V"), value.spacing_uv, value.origin_uv
            return ("U", "V"), tuple(self.handle.volume_spacing_mm[:0:-1]), (0, 0)
        _, horizontal, vertical = _ORTHOGONAL_AXES.get(mode, _ORTHOGONAL_AXES["slice"])
        axes = (horizontal, vertical)
        origin = volume_world_origin(self.handle)
        return (tuple("ZYX"[axis] for axis in axes),
                tuple(self.handle.volume_spacing_mm[axis] for axis in axes),
                tuple(origin[axis] for axis in axes))

    def _selection_axes(self, selection):
        value = self._displayed_request[1] if selection[3] == "oblique" else None
        return self._plane_axes(selection[3], value)

    def _update_profile(self, *_):
        selection = self._source()
        self.export_tiff.setEnabled(selection is not None)
        self.export_profile.setEnabled(selection is not None)
        self.export_figure.setEnabled(selection is not None)
        self.export_roi_only.setEnabled(selection is not None and selection[0] is self.axial)
        if selection is None:
            self.curve.setData([], [])
            return
        coordinates, profile = self._trace_data(selection)
        axis = self.profile_axis.currentText()
        self.trace.setTitle(f"{self.profile_statistic.currentText()} ROI profile along {axis}")
        self.trace.setLabel("bottom", f"{axis} (mm)")
        self.curve.setData(coordinates, profile)

    def _trace_data(self, selection):
        _, (x, y, width, height), _, _, _, sample = selection
        _, spacing, origin = self._selection_axes(selection)
        idx = self.profile_axis.currentIndex()
        offset, count = ((x, width), (y, height))[idx]
        coordinates = origin[idx] + (offset + np.arange(count)) * spacing[idx]
        axis = "XY"[idx]
        return coordinates, roi_profile(sample, axis, self.profile_statistic.currentData())

    def _export_image(self, selection):
        canvas, roi, _, _, _, sample = selection
        full_slice = canvas is self.axial and not self.export_roi_only.isChecked()
        if not full_slice:
            return sample, roi
        image = canvas.image
        return image, (0, 0, image.shape[1], image.shape[0])

    def _export(self, kind):
        selection = self._source()
        if selection is None:
            return
        try:
            path = self._open_export(selection, kind)
            if path is None:
                return
        except (OSError, ValueError, TypeError, ImportError, RuntimeError) as exc:
            self.status.setText(f"Export failed. {exc}")
        else:
            self.status.setText(f"Saved {path.name}")

    def _open_export(self, selection, kind):
        from .export_dialogs import CurrentImageExportDialog
        from .image_analysis import ProfileFigureData

        image, written_roi = self._export_image(selection)
        labels, spacing, origin = self._selection_axes(selection)
        _, roi, _, method, title, sample = selection
        if kind == "csv":
            image, written_roi = sample, roi
        extent = image_extent(written_roi, origin, spacing)
        formats = {
            "figure": ("png_styled", "pdf_styled", "svg_styled"),
            "tiff": ("tiff",),
            "csv": ("profile_csv",),
        }[kind]
        profile = None
        if kind in ("figure", "csv"):
            coordinates, values = self._trace_data(selection)
            profile = ProfileFigureData(
                coordinates, values, self.profile_axis.currentText(), self.profile_statistic.currentData(),
                roi_extent=image_extent(roi, origin, spacing) if written_roi != roi else None,
            )
        dialog = CurrentImageExportDialog(
            image=image, image_name=f"volume-{method}", initial_directory=self.handle.run_dir,
            colormap=self.levels.colormap, viewer_levels=self.levels.limits, gamma=self.levels.gamma,
            image_extent=extent, coordinate_labels=tuple(f"{axis} (mm)" for axis in labels),
            intensity_label=self.units, profile=profile, initial_format=formats[0],
            allowed_formats=formats, companion_json=False, allow_crop=False,
            allow_metadata_options=False, parent=self,
        )
        try:
            if kind == "figure":
                dialog.title_edit.setText(title)
            if dialog.exec_() != QtWidgets.QDialog.Accepted:
                return None
            path = Path(dialog.options().path)
            if kind == "figure":
                protect_volume_export(path, self.handle)
                dialog.write_figure(path)
            elif kind == "csv":
                self._write_profile_export(path, selection)
            else:
                self._write_export(path, selection, figure=False)
            return path
        finally:
            dialog.deleteLater()

    def _write_export(self, path, selection, *, figure):
        protect_volume_export(path, self.handle)
        _, roi, _, method, title, _ = selection
        image, written_roi = self._export_image(selection)
        labels, spacing, origin = self._selection_axes(selection)
        extent = image_extent(written_roi, origin, spacing)
        if figure:
            coordinates, profile = self._trace_data(selection)
            write_profile_figure(path, image, extent, coordinates, profile, title=title, units=self.units,
                                 axis=self.profile_axis.currentText(), cmap=self.levels.colormap,
                                 levels=self.levels.limits, gamma=self.levels.gamma,
                                 statistic=self.profile_statistic.currentData(),
                                 roi_extent=image_extent(roi, origin, spacing) if written_roi != roi else None,
                                 coordinate_labels=tuple(f"{axis} (mm)" for axis in labels))
        else:
            dx, dy = spacing
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(path, image, photometric="minisblack",
                             resolution=(10 / dx, 10 / dy), resolutionunit="CENTIMETER", metadata={
                "schema": "neutron-imaging-gui/volume-analysis-v1", "axes": "YX",
                "source_run_dir": str(self.handle.run_dir),
                "source_stage": self.handle.reconstruction_stage, "operation": method,
                "roi_xywh": list(written_roi), "extent_mm": list(extent),
                "analysis_roi_xywh": list(roi), "slice_spacing_horizontal_vertical_mm": list(spacing),
                "slice_axes_horizontal_vertical": list(labels),
                "voxel_spacing_mm": list(self.handle.volume_spacing_mm),
                "volume_index_origin": list(self.handle.volume_index_origin),
                "volume_world_origin_mm": list(volume_world_origin(self.handle)), "units": self.units,
                "reconstruction_metadata": self.handle.volume_metadata,
                **self._section_metadata(selection, written_roi),
                **({"postprocessing_preview": self.preview_settings} if self.preview_settings else {}),
            })

    def _section_metadata(self, selection, rect):
        _, _, (start, stop), method, _, _ = selection
        x, y, width, height = rect
        spacing = np.asarray(self.handle.volume_spacing_mm)
        world = np.asarray(volume_world_origin(self.handle))
        origin = np.asarray(self.handle.volume_index_origin)
        if method == "oblique":
            plane = self._displayed_request[1]
            pivot_world = world + np.asarray(plane.pivot_zyx) * spacing
            u0, v0 = plane.origin_uv
            du, dv = plane.spacing_uv
            first = (pivot_world + np.asarray(plane.direction_u_zyx) * (u0 + x * du)
                     + np.asarray(plane.direction_v_zyx) * (v0 + y * dv))
            return {"section_plane": {
                "pivot_index_zyx": list(plane.pivot_zyx),
                "pivot_acquisition_index_zyx": (origin + plane.pivot_zyx).tolist(),
                "pivot_world_zyx_mm": pivot_world.tolist(),
                "first_pixel_world_zyx_mm": first.tolist(),
                "tilt_xy_deg": list(plane.angles_xy),
                "u_direction_zyx": list(plane.direction_u_zyx),
                "v_direction_zyx": list(plane.direction_v_zyx),
                "interpolation": "trilinear",
            }}
        if method in ("coronal", "sagittal"):
            normal, horizontal, vertical = _ORTHOGONAL_AXES[method]
            first_index = np.empty(3, dtype=int)
            first_index[[normal, horizontal, vertical]] = (start, x, y)
            return {"section_plane": {
                "normal_axis": "ZYX"[normal],
                "first_pixel_index_zyx": first_index.tolist(),
                "first_pixel_acquisition_index_zyx": (origin + first_index).tolist(),
                "first_pixel_world_zyx_mm": (world + first_index * spacing).tolist(),
            }}
        oz, oy, ox = map(int, origin)
        return {
            "z_start_stop": [start, stop], "roi_acquisition_xywh": [ox + x, oy + y, width, height],
            "z_acquisition_start_stop": [oz + start, oz + stop],
            "z_first_last_position_mm": [world[0] + start * spacing[0], world[0] + (stop - 1) * spacing[0]],
        }

    def _write_profile_export(self, path, selection):
        protect_volume_export(path, self.handle)
        _, roi, z_range, method, _, sample = selection
        x, y, width, height = roi
        oz, oy, ox = self.handle.volume_index_origin
        axis = self.profile_axis.currentText()
        direction = self.profile_axis.currentIndex()
        offset, count = ((x, width), (y, height))[direction]
        if method != "oblique":
            offset += self.handle.volume_index_origin["ZYX".index(axis)]
        indices = offset + np.arange(count)
        counts = np.count_nonzero(np.isfinite(sample), axis=direction)
        coordinates, profile = self._trace_data(selection)
        section = self._section_metadata(selection, roi).get("section_plane")
        write_profile_csv(path, coordinates, indices, profile, axis=axis, units=self.units,
                          statistic=self.profile_statistic.currentData(), counts=counts,
                          index_label="plane_index" if method == "oblique" else "acquisition_index", provenance={
                              "source_run_dir": str(self.handle.run_dir),
                              "source_stage": self.handle.reconstruction_stage,
                              "operation": method,
                              **({"section_plane": json.dumps(section, sort_keys=True)} if section else {
                                  "z_acquisition_start": oz + z_range[0],
                                  "z_acquisition_stop_exclusive": oz + z_range[1],
                                  "roi_acquisition_x": ox + x, "roi_acquisition_y": oy + y,
                              }),
                              "roi_width": width, "roi_height": height,
                              "filter": self.preview_settings["method"] if self.preview_settings else "",
                              "filter_parameters": json.dumps(self.preview_settings["parameters"], sort_keys=True)
                              if self.preview_settings else "",
                          })

    def _stop_tasks(self):
        self._closed = True
        self._slice_timer.stop()
        for task in (self._task, self._slice_task):
            if task is not None:
                task.cancel.set()


class VolumeAnalysisPanel(QtWidgets.QWidget, _VolumeAnalysis):
    """Embedded sections, ROI profiles, and Z projections for a source checkpoint."""

    def __init__(self, handle, indices=(0, 0, 0), parent=None, *, display=None, preview=None, crosshair=None, pool=None):
        super().__init__(parent)
        self._build_analysis(handle, indices, display=display, preview=preview, async_slices=True, crosshair=crosshair, pool=pool)
        self.layout().setContentsMargins(0, 0, 0, 0)

    def stop(self):
        """Cancel background work when the owning workspace discards this panel."""
        self._stop_tasks()


class VolumeAnalysisDialog(QtWidgets.QDialog, _VolumeAnalysis):
    """Modal entry point for reconstructed-volume and filter-preview analysis."""

    def __init__(self, handle, indices=(0, 0, 0), parent=None, *, display=None, preview=None):
        super().__init__(parent)
        self.setWindowTitle("Analyze reconstructed volume")
        self.resize(935, 720)
        self._build_analysis(handle, indices, display=display, preview=preview, async_slices=False, crosshair=None)
        self.stop = self.z_stop
        self.actions.addButton(QtWidgets.QDialogButtonBox.Close)
        self.actions.rejected.connect(self.reject)

    def done(self, result):
        self._stop_tasks()
        super().done(result)
