"""Bounded detector-row stripe comparisons using the production ring filters."""

from __future__ import annotations

import math
from concurrent.futures import CancelledError
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from qtpy import QtCore, QtWidgets
from scipy.ndimage import median_filter

from .comparison_display import ComparisonDisplay
from .workspace_model import GPU_VO_LABEL
from .workspace_widgets import ImageCanvas, plot_widget


@dataclass(frozen=True)
class Parameter:
    name: str
    label: str
    default: int | float | bool
    low: float = 0
    high: float = 100
    step: float = 1


_BM3D = (
    Parameter("sigma_random", "Noise sigma", 0.08, 0, 1, 0.01),
    Parameter("patch_size", "Patch size (px)", 8, 2, 64),
    Parameter("step_size", "Patch stride (px)", 4, 1, 64),
    Parameter("search_window", "Search width (px)", 24, 2, 256),
)

# These are the production backend defaults, including the GUI's BM3D sigma.
_VO = (
    Parameter("snr", "Detection threshold (SNR)", 3.0, 0.01, 100, 0.25),
    Parameter("la_size", "Large stripe window (px)", 61, 1, 4095, 2),
    Parameter("sm_size", "Small stripe window (px)", 21, 1, 4095, 2),
)

METHODS = {
    "None": ("none", ()),
    "Vo · combined": ("vo", _VO),
    GPU_VO_LABEL: ("vo_gpu", _VO),
    "Sorting": ("sorting", (Parameter("size", "Sorting window (px)", 21, 1, 4095, 2),)),
    "Fourier-wavelet": (
        "fourier_wavelet",
        (
            Parameter("level", "Wavelet levels", 5, 1, 15),
            Parameter("size", "Damping", 1.0, 0.01, 100, 0.25),
            Parameter("sort", "Sort first", False),
        ),
    ),
    "BM3D · streak": ("bm3d", _BM3D),
    "BM3D · multiscale": (
        "bm3d",
        _BM3D + (Parameter("filter_strength", "Filter strength", 1.0, 0.01, 10, 0.1),),
    ),
    "Fourier-SVD": (
        "fourier_svd",
        (
            Parameter("fft_alpha", "FFT weight", 1.0, 0, 100, 0.1),
            Parameter("notch_width", "Notch width (bins)", 2.0, 0.01, 100, 0.1),
        ),
    ),
}


def stripe_configuration(label, params):
    method = METHODS[label][0]
    settings = deepcopy(params) if method != "none" else {}
    if method == "bm3d":
        settings.update(mode="streak", multiscale=label == "BM3D · multiscale")
    elif method == "vo":
        settings.setdefault("ncore", 1)
    return {"ring_method": method, "ring_params": settings}


def _stripe_statistics(source, output):
    difference = np.subtract(output, source, dtype=np.float64)
    median_profile = np.median(output, axis=0)
    # A local column baseline supplies a stripe indicator. True fine specimen
    # structure can also contribute and should be checked in the difference.
    residual = median_profile - median_filter(median_profile, size=9, mode="reflect")
    return {
        "change_rms": float(np.sqrt(np.mean(difference**2))),
        "stripe_indicator": float(np.sqrt(np.mean(residual.astype(np.float64) ** 2))),
        "changed_percent": float(100 * np.mean(np.abs(difference) > 1e-6)),
        "nonpositive": int(np.count_nonzero(output <= 0)),
        "column_residual": residual,
    }


class _GeometryInput(dict):
    """Projection geometry and the on-demand row accessor share one shape."""


class _FilteredRows:
    def __init__(self, shape, get):
        self.shape = shape
        self.get = get

    def __getitem__(self, key):
        angles, rows, columns = key
        if not (angles == slice(None) and columns == slice(None) and rows.step in (None, 1)):
            raise ValueError("Reconstruction requested an unsupported projection region.")
        return self.get(*rows.indices(self.shape[1])[:2])


def _slice_model(recipe, shape, angles):
    from neutron_imaging_tools.workflow_runner import _leap_setup

    geometry = dict(recipe["geometry"])
    if geometry.get("correction") == "resample" and abs(geometry["roll_deg"]) > 1e-12:
        raise ValueError(
            "Stripe slice preview needs modeled roll. Choose Model in LEAP or preview the sinogram only."
        )
    if geometry["center"] is None:
        geometry["center"] = (shape[2] - 1) / 2
    geometry_input = _GeometryInput(
        projections=_FilteredRows(shape, None), angles_deg=np.asarray(angles, dtype=np.float64)
    )
    geometry_input.attrs = {"metadata": {"effective_geometry": geometry, "crop_offset": [0, 0]}}
    model = _leap_setup(recipe, None, geometry_input)[0]
    if model.number_of_gpus() < 1:
        raise ValueError("A locally visible LEAP GPU is needed for the FBP slice preview.")
    return model


def compare_stripes(
    request,
    read_rows,
    *,
    reconstruction_recipe=None,
    angles_deg=None,
    cpus=1,
    progress=None,
    cancel_event=None,
):
    """Read prepared transmission by row and compare two immutable settings."""
    from threadpoolctl import threadpool_limits

    from neutron_imaging_tools.advanced import _stack, _stripe_rows
    from neutron_imaging_tools.preparation_memory import preparation_working_bytes
    from neutron_imaging_tools.workflow_runner import _ordered_parallel

    shape = tuple(request["shape"])
    row = int(request["row"])
    if not 0 <= row < shape[1]:
        raise ValueError("Select a row within the prepared detector.")
    budget = request.get("memory_bytes")
    angle_count, _, width = shape
    independent_rows = {"sorting", "vo", "fourier_wavelet"}
    source_range = None
    source_rows = None

    def fixed_bytes(rows):
        required = angle_count * rows * width * 4 * 6
        if model is not None:
            padded = 1 + 2 * reconstruction_recipe["reconstruction"]["pad_each"]
            required += padded * width**2 * 4 * 3
        return required

    def workspace(method):
        return preparation_working_bytes(
            "striped", shape[1:], angle_count=angle_count, stripe_method=method,
        )

    def scratch_bytes(rows):
        return math.inf if budget is None else budget * 3 // 5 - fixed_bytes(rows)

    def read(start, stop):
        nonlocal source_range, source_rows
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("Stripe preview canceled")
        if source_range and source_range[0] <= start and stop <= source_range[1]:
            return source_rows[:, start - source_range[0] : stop - source_range[0], :]
        if scratch_bytes(stop - start) < 0:
            raise MemoryError(
                "The selected detector rows exceed the preview RAM budget. Increase binning or limit the preview to a sinogram."
            )
        source_rows = np.asarray(read_rows(start, stop), dtype=np.float32)
        if source_rows.shape != (angle_count, stop - start, width):
            raise ValueError(
                "Stripe preview input must include all angles and prepared detector columns."
            )
        source_range = (start, stop)
        return _stack(source_rows)

    model = None
    if request.get("reconstruct"):
        if reconstruction_recipe is None or angles_deg is None:
            raise ValueError(
                "A working reconstruction geometry is needed for the slice comparison."
            )
        from neutron_imaging_tools.reconstruction import reconstruct_leap_chunk

        model = _slice_model(reconstruction_recipe, shape, angles_deg)

    def compare_side(index, side, *, report_progress=True):
        label, settings = request[side]
        config = stripe_configuration(label, settings)
        method, params = config["ring_method"], config["ring_params"]
        filtered_range = None
        filtered_rows = None

        def correct(data):
            if method == "none":
                return data
            count = data.shape[1]
            per_row = workspace(method)
            available = scratch_bytes(count)
            if available < per_row:
                raise MemoryError(f"The stripe preview lacks working RAM for one row of {label}.")
            workers = min(cpus, count) if method in independent_rows else 1
            if budget is not None:
                workers = min(workers, available // per_row)
            output = data.copy()
            if workers <= 1:
                _stripe_rows(output, method, params, cancel_event=cancel_event)
            else:
                def correct_row(row):
                    _stripe_rows(output[:, row:row + 1], method, params, cancel_event=cancel_event)

                with threadpool_limits(limits=1):
                    if progress:
                        progress(index / 2, f"{label} · {workers} row workers")
                    for done, _ in enumerate(
                        _ordered_parallel(correct_row, range(count), workers, cancel_event), 1
                    ):
                        if progress:
                            progress((index + done / count) / 2, f"{label} · row {done}/{count}")
            return output

        def filtered(start, stop):
            nonlocal filtered_range, filtered_rows
            filtered_rows = correct(read(start, stop))
            filtered_range = (start, stop)
            return np.ascontiguousarray(-np.log(np.maximum(filtered_rows, 1e-6)))

        image = None
        if model is not None:
            pad = reconstruction_recipe["reconstruction"]["pad_each"]
            image = (
                reconstruct_leap_chunk(
                    model,
                    _FilteredRows(shape, filtered),
                    slice_start=row,
                    chunk_size=1,
                    pad_each=pad,
                )
                .recon_core[0]
                .copy()
            )
            if not np.isfinite(image).all():
                raise ValueError("LEAP returned nonfinite values for the FBP preview.")
        if filtered_range and filtered_range[0] <= row < filtered_range[1]:
            sino = filtered_rows[:, row - filtered_range[0], :].copy()
        else:
            sino = correct(read(row, row + 1))[:, 0, :].copy()
        if progress and report_progress:
            progress((index + 1) / 2, f"Compared {label}")
        return {
            "label": label,
            "sinogram": sino,
            "slice": image,
            "metrics": _stripe_statistics(read(row, row + 1)[:, 0, :], sino),
        }

    sides = ("baseline", "candidate")
    methods = [METHODS[request[side][0]][0] for side in sides]
    if (
        model is None and cpus > 1 and all(m in independent_rows for m in methods)
        and scratch_bytes(1) >= sum(map(workspace, methods))
    ):
        read(row, row + 1)
        with threadpool_limits(limits=1):
            if progress:
                progress(0, "Comparing A and B · 2 workers")
            outputs = list(_ordered_parallel(
                lambda item: compare_side(*item, report_progress=False),
                enumerate(sides), 2, cancel_event,
            ))
        if progress:
            progress(1, "Compared A and B")
    else:
        outputs = [compare_side(index, side) for index, side in enumerate(sides)]
    original = read(row, row + 1)[:, 0, :].copy()
    return {
        "request": request,
        "baseline": outputs[0],
        "candidate": outputs[1],
        "input": original,
        "input_metrics": _stripe_statistics(original, original),
    }


class StripeMethodControls(QtWidgets.QWidget):
    changed = QtCore.Signal()

    def __init__(self, default, parent=None):
        super().__init__(parent)
        self._settings = {}
        self._controls = {}
        self.invalid_parameters = []
        self.form = QtWidgets.QFormLayout(self)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.method = QtWidgets.QComboBox()
        self.method.addItems(list(METHODS))
        self.method.setCurrentText(default)
        self.form.addRow("Method", self.method)
        reset = QtWidgets.QPushButton("Reset parameters")
        reset.clicked.connect(self._reset)
        self.form.addRow(reset)
        self._fixed_rows = self.form.rowCount()
        self.method.currentTextChanged.connect(self._method_changed)
        self.displayed_method = default
        self._rebuild()

    def _method_changed(self, label):
        self._settings[self.displayed_method] = self.selection()[1]
        self.displayed_method = label
        self._rebuild()
        self.changed.emit()

    def _reset(self):
        self._settings.pop(self.displayed_method, None)
        self._rebuild()
        self.changed.emit()

    def _rebuild(self):
        while self.form.rowCount() > self._fixed_rows:
            self.form.removeRow(self._fixed_rows)
        self._controls.clear()
        self.invalid_parameters.clear()
        label = self.displayed_method
        saved = self._settings.get(label, {})
        for parameter in METHODS[label][1]:
            value = saved.get(parameter.name, parameter.default)
            if isinstance(parameter.default, bool):
                valid = isinstance(value, bool)
            else:
                valid = (
                    not isinstance(value, bool)
                    and isinstance(value, (int, float))
                    and abs(value) <= 2**31 - 1
                    and math.isfinite(value)
                    and (value > 0 if parameter.low > 0 else value >= 0)
                    and (not isinstance(parameter.default, int) or int(value) == value)
                )
            if not valid:
                self.invalid_parameters.append(parameter.label)
                value = parameter.default
            if isinstance(parameter.default, bool):
                spin = QtWidgets.QCheckBox()
                spin.setChecked(bool(value))
                spin.toggled.connect(self.changed)
            else:
                spin = (
                    QtWidgets.QSpinBox()
                    if isinstance(parameter.default, int)
                    else QtWidgets.QDoubleSpinBox()
                )
                if isinstance(spin, QtWidgets.QDoubleSpinBox):
                    spin.setDecimals(6)
                cast = int if isinstance(spin, QtWidgets.QSpinBox) else float
                # Preserve valid advanced values from an existing recipe.
                spin.setRange(cast(min(parameter.low, value)), cast(max(parameter.high, value)))
                spin.setSingleStep(cast(parameter.step))
                spin.setValue(cast(value))
                spin.valueChanged.connect(self.changed)
            self.form.addRow(parameter.label, spin)
            if label == "Sorting" and parameter.name == "size":
                spin.setToolTip("Wider windows can suppress stripes but may also remove real edges.")
                self.form.labelForField(spin).setToolTip(spin.toolTip())
            self._controls[parameter.name] = spin
        if self.invalid_parameters:
            note = QtWidgets.QLabel(
                "Invalid values replaced with defaults for preview. "
                + ", ".join(self.invalid_parameters)
            )
            note.setWordWrap(True)
            self.form.addRow(note)

    def selection(self):
        label = self.displayed_method
        values = deepcopy(self._settings.get(label, {}))
        for name, control in self._controls.items():
            values[name] = (
                control.isChecked() if isinstance(control, QtWidgets.QCheckBox) else control.value()
            )
        return label, stripe_configuration(label, values)["ring_params"]

    def set_selection(self, label, params):
        self.method.setCurrentText(label)
        self._settings[label] = deepcopy(params)
        self._rebuild()

    def set_capabilities(self, capabilities):
        for index, (method, _) in enumerate(METHODS.values()):
            record = capabilities.get(method, {})
            item = self.method.model().item(index)
            item.setEnabled(bool(record.get("available", True)))
            item.setToolTip(record.get("error") or "")


class StripePreviewPanel(QtWidgets.QWidget):
    resultsChanged = QtCore.Signal()
    runRequested = QtCore.Signal(dict)
    applyRequested = QtCore.Signal(str, dict)

    def __init__(self, parent=None, *, inspector_controls=False):
        super().__init__(parent)
        self._shape = None
        self._loading = {}
        self._result = None
        self.pending_edits = False
        self._busy = False
        self._slice_available = True
        self._projection_scale_y = 1
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        outer.addWidget(scroll)
        body = QtWidgets.QWidget()
        scroll.setWidget(body)
        layout = QtWidgets.QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        toolbar = QtWidgets.QHBoxLayout()
        toolbar.addWidget(QtWidgets.QLabel("Prepared detector row"))
        self.row = QtWidgets.QSpinBox()
        self.row.setAccessibleName("Prepared detector row")
        toolbar.addWidget(self.row)
        self.row_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.row_slider.setAccessibleName("Prepared detector row slider")
        toolbar.addWidget(self.row_slider, 2)
        self.row_readout = QtWidgets.QLabel()
        toolbar.addWidget(self.row_readout)
        self.edit_settings = QtWidgets.QToolButton()
        self.edit_settings.setText("Detector locator" if inspector_controls else "Preview settings")
        self.edit_settings.setCheckable(True)
        self.edit_settings.setChecked(not inspector_controls)
        self.edit_settings.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        toolbar.addWidget(self.edit_settings)
        layout.addLayout(toolbar)

        self.settings = QtWidgets.QWidget()
        self.edit_settings.toggled.connect(self._toggle_settings)
        settings = QtWidgets.QHBoxLayout(self.settings)
        settings.setContentsMargins(0, 0, 0, 0)
        self.projection = ImageCanvas("Click the projection to choose a detector row")
        self.projection.setMaximumHeight(198)
        settings.addWidget(self.projection, 1)
        self.baseline = StripeMethodControls("None")
        self.candidate = StripeMethodControls("Vo · combined")
        self.test_controls = QtWidgets.QGroupBox("Stripe preview", self)
        controls_layout = QtWidgets.QVBoxLayout(self.test_controls)
        tabs = QtWidgets.QTabWidget()
        tabs.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)
        if inspector_controls:
            self.test_controls.setSizePolicy(
                QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum
            )
        self.baseline.setContentsMargins(4, 4, 4, 4)
        self.candidate.setContentsMargins(4, 4, 4, 4)
        tabs.addTab(self.baseline, "A · Baseline")
        tabs.addTab(self.candidate, "B · Candidate")
        tabs.setCurrentWidget(self.candidate)
        controls_layout.addWidget(tabs)
        self.reconstruct = QtWidgets.QCheckBox("Also reconstruct FBP slice")
        self.reconstruct.setToolTip("Use the working center and modeled roll from Geometry.")
        controls_layout.addWidget(self.reconstruct)
        self.run_button = QtWidgets.QPushButton("Run preview")
        self.run_button.setProperty("primary", True)
        controls_layout.addWidget(self.run_button)
        review = QtWidgets.QHBoxLayout()
        self.use_buttons = []
        for side, label in (("baseline", "A"), ("candidate", "B")):
            button = QtWidgets.QPushButton(f"Use {label} settings")
            button.clicked.connect(lambda _checked=False, side=side: self._apply(side))
            review.addWidget(button)
            self.use_buttons.append(button)
        controls_layout.addLayout(review)
        if not inspector_controls:
            settings.addWidget(self.test_controls, 1)
        layout.addWidget(self.settings)
        self._toggle_settings(self.edit_settings.isChecked())

        view_options = QtWidgets.QHBoxLayout()
        self.view = QtWidgets.QComboBox()
        self.view.addItems(["Sinogram", "FBP slice"])
        view_options.addWidget(self.view)
        self.show_original = QtWidgets.QCheckBox("Show unfiltered input as A")
        view_options.addWidget(self.show_original)
        view_options.addStretch()
        layout.addLayout(view_options)
        self.display_controls = ComparisonDisplay(editable=True)
        layout.addWidget(self.display_controls)
        views = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        views.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Ignored)
        views.setMinimumHeight(150)
        self.images = [ImageCanvas(name) for name in ("A", "B", "B − A")]
        for canvas in self.images:
            views.addWidget(canvas)
        from .view_navigation import LinkedImageViews
        self.links = LinkedImageViews()
        for canvas in self.images:
            self.links.add(canvas)
        self._display_grid = None
        layout.addWidget(views, 1)
        from .analysis_panel import AnalysisPanel
        self.analysis = AnalysisPanel(self.images[:2])
        layout.addWidget(self.analysis)
        self.profile = plot_widget(
            "Column-median residual · 9-column baseline",
            "Prepared column",
            "Δ T",
        )
        self.profile.setMaximumHeight(106)
        self.profile.setMinimumHeight(82)
        self.profile.addLegend(offset=(5, 5))
        self.profile.setToolTip(
            "Narrow residuals can indicate stripes. Real specimen features can also contribute."
        )
        self.curves = [
            self.profile.plot(pen=color, name=label)
            for color, label in (("#e7b768", "A"), ("#69b6ff", "B"))
        ]
        layout.addWidget(self.profile)
        self.metrics = QtWidgets.QLabel()
        self.metrics.setWordWrap(True)
        layout.addWidget(self.metrics)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.row.valueChanged.connect(self._row_changed)
        self.row_slider.valueChanged.connect(self.row.setValue)
        self.reconstruct.toggled.connect(self._edited)
        self.baseline.changed.connect(self._edited)
        self.candidate.changed.connect(self._edited)
        self.run_button.clicked.connect(self._request)
        self.view.currentIndexChanged.connect(self._render)
        self.show_original.toggled.connect(self._render)
        self.projection.plot.scene().sigMouseClicked.connect(self._clicked)
        self.set_source(None)

    def _toggle_settings(self, visible):
        self.settings.setVisible(visible)
        self.edit_settings.setArrowType(QtCore.Qt.DownArrow if visible else QtCore.Qt.RightArrow)

    def set_source(
        self, shape, loading=None, projection=None, normalized_retained=True, projection_scale_y=1
    ):
        new_shape = tuple(shape) if shape is not None else None
        changed = new_shape != self._shape or (loading or {}) != self._loading
        self._loading = deepcopy(loading or {})
        self._shape = new_shape
        if projection is not None or changed:
            self._projection_scale_y = float(projection_scale_y)
            self.projection.set_image(projection)
        if changed:
            maximum = new_shape[1] - 1 if new_shape else 0
            row = new_shape[1] // 2 if new_shape else 0
            for control in (self.row, self.row_slider):
                with QtCore.QSignalBlocker(control):
                    control.setRange(0, maximum)
                    control.setValue(row)
        self._row_label()
        if changed or self._result is None:
            if new_shape is None:
                self.invalidate("Select a tomography acquisition to choose a detector row.")
            elif normalized_retained:
                self.invalidate(
                    "Choose two settings and run a preview from normalized transmission."
                )
            else:
                self.invalidate("Preview will read the selected TIFFs to reproduce normalization.")
        self.set_busy(self._busy)

    def set_projection(self, projection, scale_y=1):
        self._projection_scale_y = float(scale_y)
        self.projection.set_image(projection)
        self._row_label()
        self.edit_settings.setChecked(True)

    def set_recipe(self, method, params):
        self.candidate.set_selection(method, params)
        self._edited()

    def set_capabilities(self, capabilities):
        self.baseline.set_capabilities(capabilities)
        self.candidate.set_capabilities(capabilities)
        self.set_busy(self._busy)

    def set_slice_capability(self, available, reason=""):
        self._slice_available = bool(available)
        self.reconstruct.setToolTip(
            reason or "Use the working center and modeled roll from Geometry."
        )
        if not available:
            self.reconstruct.setChecked(False)
        self.set_busy(self._busy)

    def set_busy(self, busy):
        self._busy = bool(busy)
        for widget in (self.row, self.row_slider, self.baseline, self.candidate):
            widget.setEnabled(self._shape is not None and not busy)
        self.reconstruct.setEnabled(self._shape is not None and not busy and self._slice_available)
        choices = (self.baseline, self.candidate)
        ready = self._shape is not None and not busy
        self.run_button.setEnabled(
            ready
            and all(
                widget.method.model().item(widget.method.currentIndex()).isEnabled()
                for widget in choices
            )
        )
        for button in self.use_buttons:
            button.setEnabled(ready and self._result is not None and not self.pending_edits)

    def _edited(self):
        # Keep the displayed comparison, navigation and analysis intact until
        # a replacement preview succeeds. Only reviewed settings can be used.
        if not self.pending_edits:
            self.pending_edits = True
            if self._result is not None:
                row = self._result["request"]["row"]
                message = f"Settings changed. Showing the last preview for row {row}."
            else:
                message = "Settings changed."
            self.status.setText(message + " Run Preview to update.")
        self.set_busy(self._busy)

    def invalidate(self, message=None):
        self.pending_edits = False
        self._result = None
        self.status.setText(message or "Settings changed. Run a preview to compare these settings.")
        self.metrics.clear()
        self.resultsChanged.emit()
        self.set_busy(self._busy)
        self._render()

    def _row_label(self):
        if self._shape is None:
            self.row_readout.clear()
            self.projection.set_crosshair()
            return
        native_crop = self._loading.get("crop") or (0, 0, 0, 0)
        bin_y = self._loading.get("binning", (1, 1))[0]
        raw_row = native_crop[0] + self.row.value() * bin_y
        self.row_readout.setText(
            f"Native row {raw_row}"
            if bin_y == 1
            else f"Native rows {raw_row}–{raw_row + bin_y - 1}"
        )
        self.projection.set_crosshair(y=(self.row.value() + 0.5) / self._projection_scale_y)

    def _row_changed(self, value):
        with QtCore.QSignalBlocker(self.row_slider):
            self.row_slider.setValue(value)
        self._row_label()
        if not self.pending_edits:
            self._edited()

    def _clicked(self, event):
        if self._busy or self._shape is None or self.projection.image is None:
            return
        view = self.projection.view_box
        if event.button() != QtCore.Qt.LeftButton or not view.sceneBoundingRect().contains(
            event.scenePos()
        ):
            return
        position = view.mapSceneToView(event.scenePos())
        image_shape = self.projection.image.shape
        if 0 <= position.x() < image_shape[1] and 0 <= position.y() < image_shape[0]:
            self.row.setValue(math.floor(position.y() * self._projection_scale_y))

    def _request(self):
        self.runRequested.emit(
            {
                "shape": self._shape,
                "row": self.row.value(),
                "reconstruct": self.reconstruct.isChecked(),
                "baseline": self.baseline.selection(),
                "candidate": self.candidate.selection(),
            }
        )

    def _apply(self, side):
        if self._result is not None and not self.pending_edits:
            label, params = self._result["request"][side]
            self.applyRequested.emit(label, deepcopy(params))

    def show_result(self, result):
        self._result = result
        self.pending_edits = False
        self.edit_settings.setChecked(False)
        self.status.setText(
            f"Prepared row {result['request']['row']} · {result['input'].shape[0]} angles"
        )
        self.set_busy(self._busy)
        self._render()

    def _render(self, *_args):
        if self._result is None:
            self.show_original.setEnabled(False)
            self.display_controls.clear()
            self.analysis.set_pair()
            for curve in self.curves:
                curve.setData([], [])
            return
        a, b = self._result["baseline"], self._result["candidate"]
        sliced = self.view.currentText() == "FBP slice"
        if sliced and a["slice"] is None:
            self.view.setCurrentIndex(0)
            return
        field = "slice" if sliced else "sinogram"
        self.show_original.setEnabled(not sliced)
        if self.show_original.isChecked() and not sliced:
            a = {
                "label": "Unfiltered transmission",
                "sinogram": self._result["input"],
                "metrics": self._result["input_metrics"],
            }
        left, right = a[field], b[field]
        self.analysis.set_pair((left,right), context=f"{field} · {a['label']} vs {b['label']}", space=field)
        diff = np.subtract(right, left)
        units = "mm⁻¹" if sliced else "transmission"
        for canvas in self.images:
            canvas.view_box.setAspectLocked(sliced)
        self.images[1].show()
        if self._display_grid != (field, left.shape):
            self.links.reset()
            self._display_grid = field, left.shape
        with self.links.updating_images():
            self.display_controls.set_images(
                self.images, left, right, diff,
                titles=(f"A · {a['label']}", f"B · {b['label']}", "B − A"),
                comparable=True, units=units,
            )
        for curve, result in zip(self.curves, (a, b)):
            curve.setData(result["metrics"]["column_residual"])
        descriptions = []
        for side, result in zip(("A", "B"), (a, b)):
            m = result["metrics"]
            descriptions.append(
                f"{side} transmission change RMS {m['change_rms']:.4g} · "
                f"column residual RMS {m['stripe_indicator']:.4g} · "
                f"{m['changed_percent']:.3g}% changed · "
                f"{m['nonpositive']:,} nonpositive samples"
            )
        self.metrics.setText("\n".join(descriptions))
        self.resultsChanged.emit()
