"""Interactive, on-demand comparisons for the scientific tomography Prepare page."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

from .comparison_display import ComparisonDisplay
from .workspace import button, combo, decimal, form_group, integer, label
from .workspace_model import DENOISE_CODES, DENOISE_METHODS, GPU_BM3D_LABEL, GPU_VO_LABEL
from .workspace_widgets import ImageCanvas, plot_widget


def pg_pen(color):
    import pyqtgraph as pg

    return pg.mkPen(color, style=QtCore.Qt.DashLine)

SECTIONS = (
    ("References", "raw", "Reference merging and optional raw outlier replacement"),
    ("Normalize", "normalization", "Flat/dark correction of projection counts to transmission"),
    ("Dose", "dose", "Optional open-beam dose correction across projection angles"),
    ("Outliers", "normalized_outliers", "Optional outlier replacement in normalized transmission"),
    ("Stripes", "stripe", "Optional detector-row stripe removal"),
    ("Denoise", "denoise", "Optional projection denoising"),
    ("Summary", "result", "Review the complete preparation and submit it"),
)


# Each tab stops at a durable backend checkpoint. Raw projection filtering is
# applied while writing normalized projections, not while merging references.
_STEP_BOUNDARIES = {
    "raw": (
        "references",
        "Process references",
        "Merge all white and dark exposures and save the configured reference filtering and alignment.",
    ),
    "normalization": (
        "normalized",
        "Process all projections through normalization",
        "Save flat/dark-corrected transmission for all selected projections.",
    ),
    "dose": (
        "normalized",
        "Process dose for all projections",
        "Apply the selected open-beam ROI to each projection and save corrected transmission and dose measurements.",
    ),
    "normalized_outliers": (
        "filtered",
        "Process all projections through outliers",
        "Save outlier-filtered transmission when the filter is enabled.",
    ),
    "stripe": (
        "striped",
        "Process all rows through stripe removal",
        "Save one extra transmission stack. Use A settings or Use B settings applies a tested method before processing all rows.",
    ),
    "denoise": (
        "preprocessed",
        "Process through final preparation",
        "Save final transmission using the applied denoiser and all preceding settings.",
    ),
}


class StepMenu(QtWidgets.QMenu):
    """Keep checkable options open until the operator dismisses the menu."""

    def mouseReleaseEvent(self, event):
        action = self.actionAt(event.pos())
        if (
            event.button() == QtCore.Qt.LeftButton
            and action
            and action.isCheckable()
            and action.isEnabled()
        ):
            action.trigger()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        action = self.activeAction()
        if (
            event.key() in (QtCore.Qt.Key_Space, QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter)
            and action
            and action.isCheckable()
            and action.isEnabled()
        ):
            action.trigger()
            event.accept()
            return
        super().keyPressEvent(event)


class FrameComparison(QtWidgets.QWidget):
    def __init__(self, run):
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self)
        self.test_controls, form = form_group("Test settings")
        self.test_controls.setSizePolicy(
            QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum
        )
        self.role = QtWidgets.QComboBox()
        self.role_label = label("Test image")
        form.addRow(self.role_label, self.role)
        self.index_label = label("Projection index")
        self.index = integer(0, 0, 0)
        form.addRow(self.index_label, self.index)
        self.pixel_row = integer(-1, -1, 999999)
        self.pixel_col = integer(-1, -1, 999999)
        self.pixel_label = label("Trace pixel (x, y)")
        self.pixel_box = QtWidgets.QWidget()
        pixel_layout = QtWidgets.QHBoxLayout(self.pixel_box)
        pixel_layout.setContentsMargins(0, 0, 0, 0)
        for control, axis in ((self.pixel_col, "Column"), (self.pixel_row, "Row")):
            control.setAccessibleName(f"Merge trajectory {axis}")
            control.setSpecialValueText("Center")
            pixel_layout.addWidget(control)
        self.pixel_box.setToolTip(
            "Select a prepared detector pixel, or click a reference image and check again."
        )
        form.addRow(self.pixel_label, self.pixel_box)
        self.dose_row_label = label("Detector row")
        self.dose_row_box = QtWidgets.QWidget()
        row_layout = QtWidgets.QHBoxLayout(self.dose_row_box)
        row_layout.setContentsMargins(0, 0, 0, 0)
        self.dose_row = integer(-1, -1, 999999)
        self.dose_row.setSpecialValueText("ROI center")
        self.dose_row.setAccessibleName("Dose sinogram row")
        self.dose_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.dose_slider.setAccessibleName("Dose sinogram row slider")
        self.dose_slider.setRange(-1, -1)
        row_layout.addWidget(self.dose_slider, 1)
        row_layout.addWidget(self.dose_row)
        form.addRow(self.dose_row_label, self.dose_row_box)
        self.dose_slider.valueChanged.connect(self.dose_row.setValue)
        self.dose_row.valueChanged.connect(self._dose_row_changed)
        self.full_dose = QtWidgets.QCheckBox("Measure dose for every projection")
        self.full_dose.setToolTip(
            "Uses saved measurements when available. Otherwise reads the dose ROI for every selected projection."
        )
        form.addRow(self.full_dose)
        self.run = button("Check selected projection", run, primary=True)
        form.addRow(self.run)
        self.images = [ImageCanvas(title) for title in ("Before", "After", "After − before")]
        images = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        for canvas in self.images:
            images.addWidget(canvas)
        for canvas in self.images[1:]:
            canvas.view_box.setXLink(self.images[0].view_box)
            canvas.view_box.setYLink(self.images[0].view_box)
        self.display_controls = ComparisonDisplay()
        layout.addWidget(self.display_controls)
        from .analysis_panel import AnalysisPanel
        self.analysis = AnalysisPanel(self.images[:2])
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        split.addWidget(images)
        split.addWidget(self.analysis)
        split.setChildrenCollapsible(False)
        layout.addWidget(split, 2)
        self.profiles = plot_widget()
        self.profiles.addLegend(offset=(-8, 5))
        self.factors = plot_widget("Applied dose multiplier", "Projection index", "Multiplier")
        self.factors.setXLink(self.profiles)
        self.charts = charts = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        charts.addWidget(self.profiles)
        charts.addWidget(self.factors)
        charts.setMaximumHeight(170)
        layout.addWidget(charts, 1)
        self.verdict = label("")
        self.verdict.setWordWrap(True)
        self.verdict.setAccessibleName("Step check verdict")
        self.verdict.hide()
        layout.addWidget(self.verdict)
        self.metrics = label("", muted=True)
        self.metrics.setWordWrap(True)
        self.metrics.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(self.metrics)
        self.note = label("", muted=True)
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.section = None
        self.dose_enabled = False
        self.role.currentIndexChanged.connect(self._role_changed)
        self.index.valueChanged.connect(self.clear)
        self.full_dose.toggled.connect(self.update_check_scope)
        self.full_dose.toggled.connect(self.clear)
        for control in (self.pixel_col, self.pixel_row):
            control.valueChanged.connect(self._pixel_changed)
        for canvas in self.images[:2]:
            canvas.plot.scene().sigMouseClicked.connect(
                lambda event, c=canvas: self._pick_pixel(c, event)
            )
        self.clear()

    def set_detector_height(self, height=None):
        with QtCore.QSignalBlocker(self.dose_row), QtCore.QSignalBlocker(self.dose_slider):
            self.dose_row.setMaximum(height - 1 if height else 999999)
            self.dose_slider.setMaximum(height - 1 if height else -1)
            if height is None:
                self.dose_row.setValue(-1)
            self.dose_slider.setValue(self.dose_row.value())

    def _dose_row_changed(self, row):
        with QtCore.QSignalBlocker(self.dose_slider):
            self.dose_slider.setValue(row)
        self.clear()

    def _role_changed(self):
        role = self.role.currentData()
        projection = role == "projection"
        reference = self.section == "raw" and role in ("white", "dark")
        self.dose_row_label.setVisible(role == "sinogram")
        self.dose_row_box.setVisible(role == "sinogram")
        self.index.setEnabled(projection)
        self.index.setVisible(projection)
        self.index_label.setVisible(projection)
        self.pixel_label.setVisible(reference)
        self.pixel_box.setVisible(reference)
        self.update_check_scope()
        self.clear()

    def update_check_scope(self, *_):
        role = self.role.currentData()
        dose = self.section == "dose" and role == "projection" and self.dose_enabled
        self.full_dose.setVisible(dose)
        if role == "sinogram":
            title = "Check dose sinogram · all projections"
        elif dose and self.full_dose.isChecked():
            title = "Check projection and full dose trajectory"
        elif self.section == "raw" and role in ("white", "dark"):
            title = "Check reference merge"
        elif role == "white_alignment":
            title = "Check alignment"
        else:
            title = "Check selected projection"
        self.run.setText(title)

    def _pick_pixel(self, canvas, event):
        if (
            self.section != "raw"
            or self.role.currentData() not in ("white", "dark")
            or canvas.image is None
            or not self.pixel_box.isEnabled()
            or event.button() != QtCore.Qt.LeftButton
            or not canvas.view_box.sceneBoundingRect().contains(event.scenePos())
        ):
            return
        point = canvas.view_box.mapSceneToView(event.scenePos())
        if 0 <= point.y() < canvas.image.shape[0] and 0 <= point.x() < canvas.image.shape[1]:
            self.pixel_col.setValue(int(point.x()) * canvas.pixel_stride[1])
            self.pixel_row.setValue(int(point.y()) * canvas.pixel_stride[0])

    def _pixel_changed(self):
        if self.images[0].image is not None:
            self.profiles.clear()
            self.profiles.setTitle("Check the reference merge to update the exposure trace")
            for canvas in self.images:
                canvas.set_crosshair()

    def set_section(self, section):
        if section == self.section:
            return
        self.section = section
        with QtCore.QSignalBlocker(self.role):
            self.role.clear()
            if section == "dose":
                self.role.addItem("Sinogram · all projections", "sinogram")
                self.role.addItem("Single projection", "projection")
            elif section == "normalization":
                self.role.addItem("Projection", "projection")
                self.role.addItem("White-field alignment", "white_alignment")
            else:
                for title, key in (
                    ("Projection", "projection"),
                    ("Merged white", "white"),
                    ("Merged dark", "dark"),
                ):
                    self.role.addItem(title, key)
        self.role.setVisible(section in ("raw", "normalization", "dose"))
        self.role_label.setVisible(section in ("raw", "normalization", "dose"))
        self._role_changed()

    def clear(self, *_):
        self.display_controls.clear()
        self.analysis.set_pair()
        for canvas in self.images:
            canvas.pixel_blocks = None
            canvas.set_image(None)
        self.images[2].show()
        self.profiles.clear()
        self.charts.hide()
        self.factors.clear()
        self.factors.hide()
        self.metrics.clear()
        self.verdict.clear()
        self.verdict.hide()
        self.note.setText(
            "Choose a sample and test the current settings. Previews are held in memory."
        )

    # Fraction of pixels a selective outlier filter should touch. Above this a
    # filter is behaving like a smoother (threshold too low for the noise).
    SPARSE_LIMIT = 0.005
    SMOOTHING_LIMIT = 0.05

    def _is_outlier_step(self):
        return self.section in ("raw", "normalized_outliers") and self.role.currentData() in (
            "projection", "white", "dark")

    def _outlier_verdict(self, result):
        """Plain-language check that a filter replaces sparse pixels only."""
        changed, valid = result.get("changed_pixels"), result.get("valid_pixels")
        if not valid or changed is None:
            return None, None
        fraction = changed / valid
        text = f"{changed:,} of {valid:,} pixels replaced ({100 * fraction:.4f} %)."
        if changed == 0:
            return "info", text + " No outliers exceed the threshold; the filter has no effect."
        if fraction <= self.SPARSE_LIMIT:
            return "ok", "✓ Sparse outlier replacement. " + text
        if fraction <= self.SMOOTHING_LIMIT:
            return "warn", ("⚠ Many pixels replaced. " + text
                            + " Check that the change map shows isolated spots, not texture.")
        return "bad", ("✕ This is smoothing, not outlier removal. " + text
                       + " Raise the threshold (σ) or use a smaller kernel.")

    def _set_verdict(self, level, text):
        colors = {"ok": "#65d7c0", "info": "#a7b1c2", "warn": "#f4bd61", "bad": "#ff7b72"}
        self.verdict.setVisible(bool(text))
        self.verdict.setText(text or "")
        self.verdict.setStyleSheet(f"color: {colors.get(level, '#a7b1c2')}; font-weight: 600;")

    def show_result(self, result, caption):
        before, after = (np.asarray(result[key], dtype=np.float32) for key in ("before", "after"))
        comparable = result.get("comparable", True)
        stride = tuple(result.get("display_stride", (1, 1)))
        for canvas in self.images:
            canvas.pixel_stride = stride
            canvas.view_box.setAspectLocked(self.role.currentData() != "sinogram")
        counts = self.section == "raw" or self.role.currentData() == "white_alignment"
        units = "counts" if counts else "transmission"
        outliers = self._is_outlier_step() and comparable
        outlier_map = result.get("outlier_map") if outliers else None
        self.display_controls.set_images(
            self.images,
            before,
            after,
            after - before if comparable and outlier_map is None else None,
            titles=(result["before_label"], result["after_label"], result.get("difference_label", "After − before")),
            comparable=comparable,
            units=units,
            outlier_map=outlier_map,
        )
        self.analysis.set_pair(result.get("native_pair"), stride=stride,
                               origin=result.get("origin", (0,0)), binning=result.get("binning", (1,1)),
                               context=caption, space="tomography-"+str(self.role.currentData()))
        from .image_analysis import PixelBlocks
        blocks = None
        if outlier_map is not None and result.get("native_pair"):
            blocks = PixelBlocks(result["native_pair"], stride[0], result.get("origin", (0, 0)),
                                 result.get("binning", (1, 1)))
            if stride[0] > 1:
                self.images[2].title_label.setText(f"Replacement blocks · {stride[0]} × {stride[0]} · click to inspect")
        for canvas in self.images:
            canvas.pixel_blocks = blocks
        metrics = {k: v for k, v in result["metrics"].items()}
        self.metrics.setText(
            "    ·    ".join(
                f"{key}: {value:.5g}"
                if isinstance(value, (float, np.floating))
                else f"{key}: {value:,}" if isinstance(value, (int, np.integer)) and not isinstance(value, bool)
                else f"{key}: {value}"
                for key, value in metrics.items()
            )
        )
        self._set_verdict(*(self._outlier_verdict(result) if outliers else (None, None)))
        self.profiles.clear()
        self.factors.clear()
        trace = result.get("trace")
        merge = result.get("merge_trace")
        self.factors.setVisible(bool(trace))
        show_chart = True
        if merge:
            row, col = merge["pixel_yx"]
            for canvas in self.images:
                canvas.set_crosshair(x=col / stride[1] + 0.5, y=row / stride[0] + 0.5)
            self.profiles.setTitle(f"Merge trajectory at x {col}, y {row}")
            self.profiles.setLabel("bottom", "Exposure (1-based)")
            self.profiles.setLabel("left", "Detector counts")
            ix = np.asarray(merge["frame_index"])
            counts = np.asarray(merge["counts"], dtype=float)
            self.profiles.plot(ix, counts, connect="finite", symbol="o", symbolSize=5,
                               name="Individual exposures", pen="#8498b5")
            if merge["merged_count"] is not None:
                self.profiles.plot(ix, np.full(ix.size, merge["merged_count"]), name="Merged",
                                   pen="#57c9bc", symbol="+" if len(ix) == 1 else None)
            if merge["missing_count"] or merge["nonfinite_count"]:
                caption += f" · {merge['missing_count']} missing and {merge['nonfinite_count']} nonfinite exposures"
        elif trace:
            index = trace["projection_index"]
            caption += (
                " · Dose trajectory for all selected projections"
                if trace["full_acquisition"]
                else " · Dose measured for this projection"
            )
            self.profiles.setLabel("bottom", "Projection index")
            self.profiles.setLabel("left", "Median transmission")
            if "row_after_median" in trace:
                self.profiles.setTitle(f"ROI columns at detector row {result['detector_row']}")
                for key, name, color in (
                    ("row_before_median", "Before dose", "#8498b5"),
                    ("row_after_median", "After dose", "#57c9bc"),
                ):
                    self.profiles.plot(index, trace[key], name=name, pen=color)
            else:
                self.profiles.setTitle("Open-beam ROI before dose correction")
                self.profiles.plot(index, trace["roi_median"], name="ROI median",
                                   symbol="o", symbolSize=4, pen="#57c9bc")
            self.factors.plot(index, trace["dose_multiplier"], symbol="o", symbolSize=4, pen="#ffa24c")
            if self.role.currentData() != "sinogram":
                for plot in (self.profiles, self.factors):
                    plot.addLine(x=self.index.value(), pen="#dddddd")
        elif outliers:
            # Pixel counts and the change map answer "filter or smoother";
            # a row profile adds nothing, so give the images the space.
            show_chart = False
        elif self.section == "normalization" and not comparable:
            # Normalization: is open beam near 1 and is anything nonphysical?
            self._transmission_histogram(after, result)
        elif comparable:
            self.profiles.setTitle("Central detector row")
            self.profiles.setLabel("bottom", "Detector column")
            self.profiles.setLabel("left", "Detector counts" if counts else "Transmission")
            for array, title, color in zip(
                (before, after), result.get("profile_labels", ("Before", "After")), ("#8498b5", "#57c9bc"),
            ):
                self.profiles.plot(np.arange(array.shape[1]) * stride[1], array[len(array) // 2],
                                   name=title, pen=color)
        else:
            show_chart = False
        self.charts.setVisible(show_chart)
        self.profiles.setVisible(show_chart)
        if trace and self.factors.isVisible():
            width = max(1, self.charts.width() // 2)
            self.charts.setSizes([width, width])
        self.note.setText(caption)

    def _transmission_histogram(self, transmission, result):
        values = transmission[np.isfinite(transmission)]
        self.profiles.setTitle("Transmission histogram")
        self.profiles.setLabel("bottom", "Transmission")
        self.profiles.setLabel("left", "Pixels")
        if not values.size:
            return
        high = max(1.2, float(np.percentile(values, 99.9)))
        counts, edges = np.histogram(values, bins=200, range=(min(0.0, float(values.min())), high))
        self.profiles.plot(edges, counts, stepMode="center", fillLevel=0,
                           brush=(87, 201, 188, 70), pen="#57c9bc")
        self.profiles.addLine(x=1.0, pen=pg_pen("#f4bd61"))
        nonphysical = int(np.count_nonzero(values <= 0))
        above = float(np.count_nonzero(values > 1.05)) / values.size
        parts = [f"{nonphysical:,} nonpositive pixels" if nonphysical else "no nonpositive pixels",
                 f"{100 * above:.2f} % above 1.05"]
        level = "warn" if nonphysical or above > 0.05 else "ok"
        self._set_verdict(level, ("✓ " if level == "ok" else "⚠ ") + "Transmission: " + ", ".join(parts)
                          + ". Open beam should sit near 1 (dashed line).")


# title, parameter, numerical default, integer flag, auto sentinel
_DENOISE_FIELDS = {
    "Median": (("Window (px)", "size", 3, True, False),),
    "Bilateral": (
        ("Intensity sigma (transmission)", "sigma_color", 0.05, False, False),
        ("Spatial sigma (px)", "sigma_spatial", 1.0, False, False),
    ),
    "Non-local means": (
        ("Noise sigma (transmission)", "sigma", -0.00000001, False, True),
        ("Filter strength h", "h", -0.00000001, False, True),
        ("Patch width (px)", "patch_size", 5, True, False),
        ("Search distance (px)", "patch_distance", 6, True, False),
    ),
    "BM3D · generic": (
        ("Noise sigma (transmission)", "sigma", -0.00000001, False, True),
        ("Strength multiplier", "strength", 1.0, False, False),
        ("Patch width (px)", "patch_size", 8, True, False),
        ("Search window (px)", "search_window", 24, True, False),
    ),
    GPU_BM3D_LABEL: (
        ("Noise sigma (transmission)", "sigma", -0.00000001, False, True),
        ("Strength multiplier", "strength", 1.0, False, False),
        ("GPU chunk size", "chunk_size", 2048, True, False),
    ),
}


_REFERENCE_FIELDS = {
    "MAD adaptive": (
        ("Bright rejection (σ)", "bright_clip_sigma", 6.0, False, False),
        ("Dark rejection (σ)", "dark_clip_sigma", 6.0, False, False),
        ("Local window (px)", "local_window", 5, True, False),
    ),
    "MAD average": (
        ("Rejection threshold (σ)", "clip_sigma", 8.0, False, False),
        ("Local window (px)", "local_window", 5, True, False),
    ),
}


class MethodFields:
    """Write individual edits into the same parameter document used by job submission."""

    def __init__(self, form, methods, update):
        self.controls = []
        for method, fields in methods.items():
            for title, key, default, integral, auto in fields:
                control = (
                    integer(default, 1, 65536 if key == "chunk_size" else 4095)
                    if integral
                    else decimal(default, -1e-8 if auto else 1e-8, 1e6, decimals=8, step=0.005)
                )
                if key == "local_window":
                    control.setMinimum(3)
                    control.setSingleStep(2)
                if auto:
                    control.setSpecialValueText("Auto")
                form.addRow(title, control)
                self.controls.append((method, key, default, control, form.labelForField(control)))
                control.valueChanged.connect(
                    lambda value, k=key, a=auto: update(k, None if a and value < 0 else value)
                )

    def sync(self, method, params, scientific):
        for owner, key, default, control, caption in self.controls:
            active = scientific and owner == method
            control.setVisible(active)
            caption.setVisible(active)
            if active:
                value = params.get(key, default)
                auto = control.specialValueText() == "Auto"
                if auto and (value is None or value == "auto"):
                    value = control.minimum()
                numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
                representable = numeric and control.minimum() <= value <= control.maximum()
                if isinstance(control, QtWidgets.QSpinBox):
                    representable = representable and isinstance(value, int)
                # An expert array-valued median kernel or a malformed numeric
                # argument cannot be represented by a scalar spin box.
                control.setEnabled(bool(representable))
                control.setToolTip(
                    ("GPU groups per batch. Smaller values use less VRAM." if key == "chunk_size" else "")
                    if representable
                    else f"Expert JSON sets {key} to {value!r}. Edit the JSON value to use this control."
                )
                if representable:
                    with QtCore.QSignalBlocker(control):
                        control.setValue(value)


class DenoiseAlternatives:
    def __init__(self, frames, apply):
        self.frames = frames
        self.boxes, self.fields = [], []
        self.params = [{}, {}]
        self.follow_applied = True
        self.result = None
        self.controls = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(self.controls)
        layout.setContentsMargins(0, 0, 0, 0)
        tabs = QtWidgets.QTabWidget()
        layout.addWidget(tabs)
        for i, side in enumerate("AB"):
            page = QtWidgets.QWidget()
            form = QtWidgets.QFormLayout(page)
            box = combo(DENOISE_METHODS, "None" if i == 0 else "Bilateral")
            box.setAccessibleName(f"Denoising method {side}")
            form.addRow("Method", box)
            self.boxes.append(box)
            self.fields.append(MethodFields(form, _DENOISE_FIELDS,
                                            lambda key, value, index=i: self.edit(index, key, value)))
            box.currentTextChanged.connect(lambda _, index=i: self.edit(index))
            tabs.addTab(page, f"Candidate {side}")
        tabs.setCurrentIndex(1)
        self.view = combo(["A vs B", "Input vs A", "Input vs B"])
        self.view.setToolTip("Change the displayed comparison using the same computed previews.")
        frames.layout().insertWidget(0, self.view)
        self.view.currentIndexChanged.connect(self.render)
        actions = QtWidgets.QHBoxLayout()
        self.actions = QtWidgets.QWidget()
        self.actions.setLayout(actions)
        actions.setContentsMargins(0, 0, 0, 0)
        self.use = [button(f"Use {side} settings", lambda _=False, j=i: apply(*self.result[0][j]))
                    for i, side in enumerate("AB")]
        for control in self.use:
            actions.addWidget(control)
        frames.layout().insertWidget(1, self.actions)
        frames.index.valueChanged.connect(self.invalidate)

    def invalidate(self, *_):
        self.result = None
        self.view.setEnabled(False)
        for control in self.use:
            control.setEnabled(False)

    def reset(self):
        self.invalidate()
        self.follow_applied = True
        self.params = [{}, {}]
        for box, name in zip(self.boxes, ("None", "Bilateral")):
            with QtCore.QSignalBlocker(box):
                box.setCurrentText(name)
        self.view.setCurrentIndex(0)

    def edit(self, index, key=None, value=None):
        if index == 1:
            self.follow_applied = False
        if key is None:
            self.params[index] = {}
        elif value is None:
            self.params[index].pop(key, None)
        else:
            self.params[index][key] = value
        self.fields[index].sync(self.boxes[index].currentText(), self.params[index], True)

    def sync(self, *, active, busy, applied, params, status):
        self.controls.setVisible(active)
        self.controls.setEnabled(not busy)
        self.view.setVisible(active)
        self.view.setEnabled(active and self.result is not None and not busy)
        self.actions.setVisible(active)
        for control in self.use:
            control.setEnabled(active and self.result is not None and not busy)
        if not active:
            return
        if self.follow_applied:
            with QtCore.QSignalBlocker(self.boxes[1]):
                self.boxes[1].setCurrentText("Bilateral" if applied == "None" else applied)
            self.params[1] = deepcopy(params) if applied != "None" else {}
        for i, box in enumerate(self.boxes):
            with QtCore.QSignalBlocker(box):
                for j in range(box.count()):
                    available, reason = status(box.itemText(j))
                    item = box.model().item(j)
                    item.setEnabled(available)
                    item.setToolTip(reason)
            self.fields[i].sync(box.currentText(), self.params[i], True)

    def request(self):
        return [(box.currentText(), deepcopy(params)) for box, params in zip(self.boxes, self.params)]

    def show(self, request, outputs, context):
        self.result = (request, outputs, context)
        self.view.setEnabled(True)
        for control in self.use:
            control.setEnabled(True)
        self.render()

    def render(self, *_):
        if self.result is None or self.frames.section != "denoise":
            return
        request, outputs, context = self.result
        mode = self.view.currentIndex()
        left, right = ("AB", "IA", "IB")[mode]
        a, b = outputs
        images = {"I": a["before"], "A": a["after"], "B": b["after"]}
        titles = {"I": "Input transmission", "A": f"A · {request[0][0]}", "B": f"B · {request[1][0]}"}
        metrics = {}
        for side, output in zip("AB", outputs):
            metrics[f"{side} RMS from input"] = output["metrics"].get("RMS change", 0)
            metrics[f"{side} nonpositive"] = output["metrics"]["Nonpositive transmission samples"]
        notes = list(dict.fromkeys(output.get("note") for output in outputs if output.get("note")))
        if notes:
            context += " · " + " · ".join(notes)
        native = {}
        if a.get("native_pair") and b.get("native_pair"):
            planes = {"I":a["native_pair"][0],"A":a["native_pair"][1],"B":b["native_pair"][1]}
            native = dict(native_pair=(planes[left],planes[right]), origin=a.get("origin",(0,0)),
                          binning=a.get("binning",(1,1)))
        self.frames.show_result({
            **native,
            "before": images[left], "after": images[right],
            "before_label": titles[left], "after_label": titles[right],
            "difference_label": f"{right} − " + ("input" if left == "I" else left),
            "profile_labels": ("Input" if left == "I" else left, right),
            "display_stride": a["display_stride"], "metrics": metrics,
        }, context)
        configurations = dict(zip("AB", request))
        for canvas, side in zip(self.frames.images, (left, right)):
            method, params = configurations.get(side, (titles[side], {}))
            details = ", ".join(f"{key}={value}" for key, value in params.items())
            canvas.title_label.setToolTip(f"{method} · {details}" if details else method)


class PrepareReview:
    def __init__(self, window):
        from .stripe_preview import StripePreviewPanel

        self.window = w = window
        self.source_key = self.source = self.signature = self.layout_key = None
        self.storage_report = self.storage_dir = None
        self.recipe_selection = self.stripe_signature = None
        self._applying = False
        self.tabs = QtWidgets.QTabBar()
        self.tabs.setAccessibleName("Preparation stages")
        self.tabs.setExpanding(False)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setElideMode(QtCore.Qt.ElideRight)
        self.tabs.setStyleSheet("QTabBar::tab { padding: 5px 7px; }")
        self.tabs.setDrawBase(False)  # No stray rule running under "Optional steps".
        self.tab_index = {}
        for title, key, description in SECTIONS:
            index = self.tabs.addTab(title)
            self.tab_index[key] = index
            self.tabs.setTabData(index, key)
            self.tabs.setTabToolTip(index, description)
        self.options_bar = QtWidgets.QWidget()
        toolbar = QtWidgets.QHBoxLayout(self.options_bar)
        toolbar.setContentsMargins(0, 0, 0, 0)
        self.options = QtWidgets.QToolButton()
        self.options.setText("Optional steps")
        self.options.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        menu = StepMenu(self.options)
        menu.aboutToShow.connect(self._populate_options)
        self.options.setMenu(menu)
        toolbar.addStretch()
        page = w.preprocess_page.layout()
        self.result_page = QtWidgets.QWidget()
        result_layout = QtWidgets.QVBoxLayout(self.result_page)
        result_layout.setContentsMargins(0, 0, 0, 0)
        self.summary = QtWidgets.QTreeWidget()
        self.summary.setHeaderLabels(["Preparation step", "Full dataset"])
        self.summary.setRootIsDecorated(False)
        self.summary.setAlternatingRowColors(True)
        self.summary.header().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        self.summary.setAccessibleName("Full preparation summary")
        self.summary_heading = label("")
        self.summary_heading.setWordWrap(True)
        self.submission_note = label("", muted=True)
        self.submission_note.setWordWrap(True)
        self.submission_note.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.submission_note.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.show_images = QtWidgets.QCheckBox("Inspect prepared projections and sinograms")
        self.show_images.toggled.connect(lambda: w._apply_live_state() if w._live_ready else None)
        self.checkpoint_view = QtWidgets.QWidget()
        existing = QtWidgets.QVBoxLayout(self.checkpoint_view)
        existing.setContentsMargins(0, 0, 0, 0)
        while page.count():
            stretch = page.stretch(0)
            item = page.takeAt(0)
            if item.widget() is not None:
                existing.addWidget(item.widget(), stretch)
            elif item.layout() is not None:
                inner = item.layout()
                inner.setParent(None)
                existing.addLayout(inner, stretch)
            else:
                existing.addItem(item)
        self.actions = QtWidgets.QWidget()
        storage = QtWidgets.QVBoxLayout(self.actions)
        storage.setContentsMargins(0, 0, 0, 0)
        self.storage_note = label("", muted=True)
        self.storage_note.setWordWrap(True)
        storage.addWidget(self.storage_note)
        row = QtWidgets.QHBoxLayout()
        self.measure = button("Measure disk use", self.measure_storage)
        self.keep = button("Keep final & clear intermediates…", self.keep_final)
        self.next = button("Continue · Geometry ▸", lambda: w.set_stage("Geometry", "Tomography"))
        # Exporting the recipe belongs with the full-dataset review, not every step.
        self.next.setToolTip("Inspect prepared projections and adjust geometry.")
        self.export_recipe = button("Export recipe JSON…", w.save_scientific_recipe,
                                    tip="Save the processing settings and source paths.")
        for item in (self.measure, self.keep, self.export_recipe):
            row.addWidget(item)
        storage.addLayout(row)
        result_layout.addWidget(self.summary_heading)
        result_layout.addWidget(self.submission_note)
        result_layout.addWidget(self.summary, 1)
        result_layout.addWidget(self.actions)
        result_layout.addWidget(self.show_images)
        result_layout.addWidget(self.checkpoint_view, 1)
        self.frames = FrameComparison(self.run_frame)
        self.frames.analysis.window_owner = window
        self.denoise_comparison = DenoiseAlternatives(self.frames, self.apply_denoise)
        self.frames.test_controls.layout().addRow(self.denoise_comparison.controls)
        for box in self.denoise_comparison.boxes:
            box.currentTextChanged.connect(lambda _: w._apply_live_state() if w._live_ready else None)
        self.step_group, step_form = form_group("Process and save locally")
        self.step_note = label("", muted=True)
        self.step_note.setWordWrap(True)
        self.cache_raw = QtWidgets.QCheckBox("Save filtered projections for Normalize")
        self.cache_raw.setToolTip(
            "Adds one lossless detector-count stack. Clear to save only the references and filter projection counts when needed."
        )
        self.cache_raw.toggled.connect(self._cache_raw_changed)
        self.step_next = button("Continue", self.advance_step, tip="Open the next preprocessing step.")
        self.step_complete = False
        self.step_button = button("Process all && save", self.process_step, primary=True)
        self.step_button.setToolTip(
            "Save a lossless checkpoint for all selected projections."
        )
        step_form.addRow(self.cache_raw)
        self.memory_button = button("Resources…", w.show_resource_budget)
        self.memory_button.setToolTip("CPU and memory budget for checks and saved steps")
        step_form.addRow(self.step_note)
        # Stage actions live in a dock beneath the settings column so they are
        # always visible: check → accept & save → continue, left to right.
        self.dock = QtWidgets.QWidget()
        dock = QtWidgets.QVBoxLayout(self.dock)
        dock.setContentsMargins(0, 0, 0, 0)
        dock.setSpacing(5)
        self.dock_status = label("", muted=True)
        self.dock_status.setWordWrap(True)
        self.dock_status.setAccessibleName("Step status")
        self.check_button = button("Preview", self._check_current, symbol="play")
        self.check_button.setToolTip(
            "Preview the selected projection, reference or detector row in memory."
        )
        self.enable_button = button("Enable this step", self._enable_current, tip="Include this step in preprocessing.")
        # Dose needs an ROI before it can preview or save; offer it as the next action.
        self.dose_roi_button = button("Set open-beam ROI…", w._edit_dose_roi, primary=True)
        self.dose_roi_button.setToolTip("Draw the open-beam region before dose correction.")
        self.keep.setToolTip("Verify the final transmission and remove intermediate checkpoints.")
        self.measure.setToolTip("Measure actual checkpoint storage for this run.")
        self.options.setToolTip("Enable or hide optional preprocessing steps.")
        resources = QtWidgets.QHBoxLayout()
        resources.setContentsMargins(0, 0, 0, 0)
        self.resource_line = label("", muted=True)
        self.resource_line.setWordWrap(True)
        resources.addWidget(self.resource_line, 1)
        resources.addWidget(self.memory_button)
        actions = QtWidgets.QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.addWidget(self.check_button, 1)
        actions.addWidget(self.step_button, 1)
        dock.addWidget(self.dock_status)
        dock.addWidget(self.enable_button)
        dock.addWidget(self.dose_roi_button)
        self._dock_layout = dock
        self._dock_anchor = QtWidgets.QWidget()  # View toggle is inserted here.
        self._dock_anchor.hide()
        dock.addWidget(self._dock_anchor)
        dock.addLayout(actions)
        dock.addLayout(resources)
        actions.addWidget(self.step_next, 1)
        self.partial_path = None
        self.step_path = None
        self.step_state_key = None
        self.stripes = StripePreviewPanel(inspector_controls=True)
        self.stripes.analysis.window_owner = window
        self.stripe_page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(self.stripe_page)
        layout.setContentsMargins(0, 0, 0, 0)
        line = QtWidgets.QHBoxLayout()
        self.locate = button("Load detector view", self.load_locator)
        self.locate.setToolTip("Pick a detector row for the sinogram preview.")
        self.active_method = label("", muted=True)
        line.addWidget(self.locate)
        line.addWidget(self.active_method, 1)
        layout.addLayout(line)
        layout.addWidget(self.stripes, 1)
        from .stage_browser import SavedStageBrowser

        self.browser = SavedStageBrowser()
        self.browser.analysis.window_owner = window
        self.ram_result = None
        self.stack = QtWidgets.QStackedWidget()
        for widget in (self.frames, self.stripe_page, self.result_page, self.browser):
            self.stack.addWidget(widget)
        # Check (in-memory trial) ↔ Saved (browse the committed full stack).
        self.view_mode = QtWidgets.QWidget()
        modes = QtWidgets.QHBoxLayout(self.view_mode)
        modes.setContentsMargins(0, 0, 0, 0)
        modes.setSpacing(0)
        self.mode_buttons = {}
        for key, text, tip in (
            ("check", "Compare settings", "Before/after for one projection or detector row, in memory"),
            ("saved", "Browse saved", "Scroll through every projection of this step's saved result"),
        ):
            control = QtWidgets.QToolButton()
            control.setText(text)
            control.setToolTip(tip)
            control.setCheckable(True)
            control.setAutoExclusive(True)
            control.clicked.connect(lambda _c, k=key: self.set_view_mode(k))
            modes.addWidget(control)
            self.mode_buttons[key] = control
        self.mode_buttons["check"].setChecked(True)
        for control in self.mode_buttons.values():
            control.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self._dock_layout.insertWidget(self._dock_layout.indexOf(self._dock_anchor), self.view_mode)
        self.saved_stage = None  # (run_dir, stage) shown in "saved" mode.
        self.project_stage = None
        self._browser_restore = None
        self._last_section = None
        self._stripe_locator_requested = False
        self.tab_bar = QtWidgets.QWidget()
        bar = QtWidgets.QHBoxLayout(self.tab_bar)
        bar.setContentsMargins(0, 0, 0, 0)
        bar.addWidget(self.tabs, 1)
        toolbar.addWidget(self.options)
        page.addWidget(self.tab_bar)
        page.addWidget(self.stack, 1)
        self.footer = QtWidgets.QWidget()  # Retained for layout compatibility; empty.
        self.next.setProperty("primary", True)
        dock.addWidget(self.next, alignment=QtCore.Qt.AlignRight)
        w.inspector_dock_layout.addWidget(self.dock)

        self.denoise = MethodFields(
            w.denoise_combo.parentWidget().layout(),
            _DENOISE_FIELDS,
            lambda key, value: self._parameter_edited("denoise_params", key, value),
        )
        self.references = MethodFields(
            w.reference_merge_group.layout(),
            _REFERENCE_FIELDS,
            lambda key, value: self._parameter_edited("reference_params", key, value),
        )
        w.reference_combo.currentTextChanged.connect(
            lambda: self._switch_method("reference_params")
        )
        self.last_methods = {
            "ring": w.ring_combo.currentText(),
            "denoise_params": w.denoise_combo.currentText(),
        }
        w.ring_combo.currentTextChanged.connect(lambda: self._switch_method("ring"))
        w.denoise_combo.currentTextChanged.connect(lambda: self._switch_method("denoise_params"))
        self.stripes.runRequested.connect(self.run_stripes)
        self.stripes.applyRequested.connect(self.apply_stripe)
        self.tabs.currentChanged.connect(w._apply_live_state)
        w.prepare_target_combo.currentTextChanged.connect(self._submission_controls_changed)
        w.output_edit.textChanged.connect(self._submission_controls_changed)

    def _submission_controls_changed(self, *_args):
        w = self.window
        if (
            w._live_ready
            and not w._updating
            and not w.session["demo"]
            and w.mode == "Tomography"
            and w.stage == "Prepare"
            and self.tabs.currentIndex() == self.tab_index["result"]
        ):
            w._apply_live_state()

    def _parameters(self, section, values):
        w = self.window
        try:
            all_params = w._method_settings()
        except ValueError as exc:
            w.live_status.setText(str(exc))
            w.log(str(exc))
            return False
        all_params[section] = values
        w.method_parameters.setPlainText(json.dumps(all_params, indent=2))
        return True

    def _switch_method(self, section):
        w = self.window
        methods = {"ring": w.ring_combo, "denoise_params": w.denoise_combo}
        box = methods.get(section)
        previous = self.last_methods.get(section)
        if box is not None:
            self.last_methods[section] = box.currentText()
        if not w._live_ready or self._applying or w._updating or w.session["demo"]:
            return
        params = {}
        if box is not None and w.mode == "Tomography":
            try:
                old_params = w._method_settings().get(section, {})
            except ValueError as exc:
                w.live_status.setText(str(exc))
                return
            paused = w.session.setdefault("skipped_prepare_methods", {})
            if box.currentText() == "None" and previous and previous != "None":
                paused[section] = {"method": previous, "params": old_params}
            elif previous == "None" and paused.get(section, {}).get("method") == box.currentText():
                params = paused[section]["params"]
        self._parameters(section, params)

    def _parameter_edited(self, section, key, value):
        w = self.window
        try:
            params = w._method_settings().get(section, {}).copy()
        except ValueError as exc:
            w.live_status.setText(str(exc))
            w.log(str(exc))
            return
        if value is None:
            params.pop(key, None)
        else:
            params[key] = value
        self._parameters(section, params)

    def apply_stripe(self, method, params):
        w = self.window
        try:
            w._method_settings()
        except ValueError as exc:
            w.live_status.setText(str(exc))
            w.log(str(exc))
            return
        self._applying = True
        try:
            w.ring_combo.setCurrentText(method)
            self._parameters("ring", deepcopy(params))
        finally:
            self._applying = False
        w.live_status.setText(
            f"Preparation recipe now uses {method}. Export it from Summary or File → Export scientific recipe…"
        )

    def apply_denoise(self, method, params):
        w = self.window
        try:
            w._method_settings()
        except ValueError as exc:
            w.live_status.setText(str(exc))
            return
        self._applying = True
        try:
            w.denoise_combo.setCurrentText(method)
            self._parameters("denoise_params", deepcopy(params))
        finally:
            self._applying = False
        self.denoise_comparison.render()
        w.live_status.setText(f"Applied projection denoiser · {method}")

    def _populate_options(self):
        w = self.window
        menu = self.options.menu()
        menu.clear()
        for title, control in (
            ("Raw outliers", w.raw_filter_check),
            ("Align white field", w.white_alignment_check),
            ("Beam-dose correction", w.tomography_dose_check),
            ("Transmission outliers", w.normalized_filter_check),
        ):
            action = menu.addAction(title)
            action.setCheckable(True)
            action.setChecked(control.isChecked())
            action.toggled.connect(control.setChecked)
        for title, box in (
            ("Stripe removal", w.ring_combo),
            ("Projection denoising", w.denoise_combo),
        ):
            methods = StepMenu(title, menu)
            menu.addMenu(methods)
            group = QtGui.QActionGroup(methods)
            group.setExclusive(True)
            for index in range(box.count()):
                name = box.itemText(index)
                action = methods.addAction("Skip" if name == "None" else name)
                action.setCheckable(True)
                group.addAction(action)
                action.setChecked(index == box.currentIndex())
                action.setEnabled(box.model().item(index).isEnabled())
                action.triggered.connect(lambda _checked, b=box, i=index: b.setCurrentIndex(i))
        menu.addSeparator()
        action = menu.addAction("Hide skipped tabs")
        action.setCheckable(True)
        action.setChecked(bool(w.session["display"].get("hide_skipped_prepare_tabs")))
        action.toggled.connect(self._hide_skipped)
        menu.addSeparator()
        menu.addAction("Done").triggered.connect(menu.close)

    def _dose_roi_ready(self, options):
        w = self.window
        try:
            signature = w._roi_loading_signature(options)
        except (KeyError, TypeError, ValueError):
            return False
        return bool(w._dose_roi_frame == "processed" and w.session["display"].get("roi")
                    and w._dose_roi_loading == signature)

    def _hide_skipped(self, hidden):
        w = self.window
        w.session["display"]["hide_skipped_prepare_tabs"] = hidden
        w.mark_dirty()
        w._apply_live_state()

    def _included_steps(self):
        w = self.window
        return {
            "dose": w.tomography_dose_check.isChecked(),
            "normalized_outliers": w.normalized_filter_check.isChecked(),
            "stripe": w.ring_combo.currentText() != "None",
            "denoise": w.denoise_combo.currentText() != "None",
        }

    def _sync_tabs(self):
        w = self.window
        included = self._included_steps()
        hide = w.session["display"].get("hide_skipped_prepare_tabs", False)
        selected = self.tabs.currentIndex()
        with QtCore.QSignalBlocker(self.tabs):
            for index, (title, key, description) in enumerate(SECTIONS):
                skipped = not included.get(key, True)
                self.tabs.setTabText(index, f"{title} · off" if skipped else title)
                self.tabs.setTabToolTip(
                    index, description + (" (skipped in full preparation)" if skipped else "")
                )
                self.tabs.setTabVisible(
                    index, not (hide and skipped)
                )
            if not self.tabs.isTabVisible(selected):
                self.tabs.setCurrentIndex(self.tab_index["result"])
        return self.tabs.tabData(self.tabs.currentIndex())

    def _sync_summary(self, selected, loading, busy, params):
        w = self.window
        sources = w.session["sources"]
        ny, nx = loading.get("binning", (w.binning_y.value(), w.binning_x.value()))
        crop = loading.get("crop")
        area = (
            f"native crop Y {crop[0]}:{crop[1]}, X {crop[2]}:{crop[3]}" if crop else "full detector"
        )
        self.summary_heading.setText(
            f"{selected} of {len(sources['projections'])} projections · stride {w.projection_stride.value()} · "
            f"{ny} × {nx} binning · {area}"
        )

        def method_text(method, options):
            if method == "None":
                return "Skipped"
            arguments = ", ".join(f"{key}={value}" for key, value in options.items())
            return f"{method} · {arguments}" if arguments else method

        def outlier_text(stage):
            controls = getattr(w, f"{stage}_filter_controls")
            if not getattr(w, f"{stage}_filter_check").isChecked():
                return "Skipped"
            dif = (
                f"{controls['dif'].value():g}"
                if controls["threshold_kind"].currentText() == "Manual"
                else f"auto {controls['threshold'].value():g}σ"
            )
            return f"{controls['backend'].currentText()} · {controls['size'].value()} px · threshold {dif}"

        roi = w.session["display"].get("roi")
        rows = [
            (
                "Merge references",
                f"{len(sources['white'])} white, {len(sources['dark'])} dark · "
                + method_text(w.reference_combo.currentText(), params.get("reference_params", {})),
            ),
            ("Raw outliers", outlier_text("raw")),
            (
                "White-field alignment",
                "Enabled" if w.white_alignment_check.isChecked() else "Skipped",
            ),
            ("Normalize", "(projection − dark) / (white − dark)"),
            (
                "Open-beam dose",
                (f"ROI (x, y, width, height) = {roi}" if roi else "Select a dose ROI")
                if w.tomography_dose_check.isChecked()
                else "Skipped",
            ),
            ("Transmission outliers", outlier_text("normalized")),
            ("Stripe removal", method_text(w.ring_combo.currentText(), params.get("ring", {}))),
            (
                "Projection denoising",
                method_text(w.denoise_combo.currentText(), params.get("denoise_params", {})),
            ),
            ("Attenuation", "Save −log(transmission) for geometry previews and reconstruction"),
        ]
        self.summary.setUpdatesEnabled(False)
        try:
            self.summary.clear()
            for step, setting in rows:
                item = QtWidgets.QTreeWidgetItem([step, setting])
                item.setToolTip(1, setting)
                self.summary.addTopLevelItem(item)
        finally:
            self.summary.setUpdatesEnabled(True)
        if busy:
            for action in (self.measure, self.keep, self.next):
                action.setEnabled(False)
            self.submission_note.setText(w.live_status.text())
            return
        state = w.preparation_action_state()
        path = state.get("run_dir") or w.output_edit.text()
        note = state["message"]
        if path and str(path) in note:
            self.submission_note.setText(f"{w.prepare_target_combo.currentText()} · {note}")
        else:
            self.submission_note.setText(f"{note}\n{w.prepare_target_combo.currentText()} · {path}")
        current = state["state"] == "prepared"
        has_checkpoints = bool(state.get("run_dir") and (Path(path) / "checkpoints").is_dir())
        self.actions.setVisible(has_checkpoints)
        self.keep.setVisible(current)
        self._sync_storage(False, current, str(path) if has_checkpoints else None)
        self.show_images.setVisible(current)
        self.checkpoint_view.setVisible(current and self.show_images.isChecked())
        self.summary.setVisible(not (current and self.show_images.isChecked()))
        w.prepare_button.setText(state["label"])
        w.prepare_button.setEnabled(state["enabled"])
        w.prepare_button.setToolTip(state["message"])

    def select_result(self):
        self.project_stage = None
        self.tabs.setCurrentIndex(self.tab_index["result"])

    def open_saved_stage(self, run_dir, stage):
        section = {
            "references": "raw", "references_filtered": "raw", "raw_filtered": "raw",
            "references_aligned": "normalization", "flat_corrected": "normalization",
            "normalized": "dose" if self.window.tomography_dose_check.isChecked() else "normalization",
            "filtered": "normalized_outliers", "striped": "stripe",
        }.get(stage, "result")
        index = self.tab_index[section]
        if not self.tabs.isTabVisible(index):
            section = "result"
            index = self.tab_index[section]
        self.project_stage = (str(run_dir), stage)
        self._last_section = section
        with QtCore.QSignalBlocker(self.tabs):
            self.tabs.setCurrentIndex(index)
        self.mode_buttons["saved"].setChecked(True)
        self.window.set_stage("Prepare", "Tomography")
        self.window.mark_dirty()

    def reset(self):
        self.ram_result = None
        self.source = self.source_key = self.layout_key = self.signature = None
        self.storage_report = self.storage_dir = self.recipe_selection = self.stripe_signature = (
            None
        )
        with QtCore.QSignalBlocker(self.tabs):
            self.tabs.setCurrentIndex(0)
        self.partial_path = self.step_state_key = None
        self.saved_stage = self._last_section = None
        self.project_stage = None
        self._browser_restore = None
        self.browser.clear()
        self.mode_buttons["check"].setChecked(True)
        self.frames.clear()
        self.denoise_comparison.reset()
        self.stripes.set_source(None)
        self.window.session.pop("skipped_prepare_methods", None)
        with QtCore.QSignalBlocker(self.show_images):
            self.show_images.setChecked(False)

    def workspace_view(self):
        return {
            "partial_path": self.partial_path,
            "section": self.tabs.tabData(self.tabs.currentIndex()),
            "inspect": self.show_images.isChecked(),
            "saved": self.mode_buttons["saved"].isChecked(),
            "project_stage": self.project_stage,
            "view": self.browser.view.currentText(),
            "array": self.browser.array_choice.currentText(),
            "index": self.browser.index.value(),
        }

    def restore_workspace_view(self, state):
        if not isinstance(state, dict):
            return
        path = state.get("partial_path")
        if isinstance(path, str) and path:
            self.partial_path = path
        self.step_state_key = None
        section = state.get("section")
        with QtCore.QSignalBlocker(self.tabs), QtCore.QSignalBlocker(self.show_images):
            if isinstance(section, str) and section in self.tab_index:
                self.tabs.setCurrentIndex(self.tab_index[section])
            self.show_images.setChecked(state.get("inspect") is True)
        self._last_section = self.tabs.tabData(self.tabs.currentIndex())
        project_stage = state.get("project_stage")
        self.project_stage = (tuple(project_stage) if isinstance(project_stage, (list, tuple))
                              and len(project_stage) == 2 and all(isinstance(v, str) for v in project_stage)
                              else None)
        self.mode_buttons["saved" if state.get("saved") is True else "check"].setChecked(True)
        self._browser_restore = state if state.get("saved") is True else None
        self.window._apply_live_state()

    def _restore_browser_position(self):
        state = self._browser_restore
        self._browser_restore = None
        for box, key in ((self.browser.view, "view"), (self.browser.array_choice, "array")):
            value = state.get(key)
            if isinstance(value, str) and box.findText(value) >= 0:
                box.setCurrentText(value)
        index = state.get("index")
        if type(index) is int:
            self.browser.index.setValue(max(0, min(index, self.browser.index.maximum())))

    def sync(self, preparation_current=False):
        w = self.window
        real = w.mode == "Tomography" and not w.session["demo"]
        self.tab_bar.setVisible(real)
        self.tabs.setVisible(real)
        self.footer.setVisible(False)
        in_prepare = real and w.mode == "Tomography" and w.stage == "Prepare"
        w.inspector_dock.setVisible(in_prepare)
        self.options_bar.setVisible(in_prepare)
        self.actions.setVisible(real)
        section = self._sync_tabs() if real else "result"
        skipped_here = section in _STEP_BOUNDARIES and not self._included_steps().get(section, True)
        testing = not skipped_here or section == "denoise"
        self.step_next.setVisible(real and section != "result")
        self.next.setVisible(real and section == "result")
        # A step that is off shows only how to switch it on.
        self.frames.test_controls.setVisible(
            real and section not in ("stripe", "result") and testing)
        self.stripes.test_controls.setVisible(real and section == "stripe" and not skipped_here)
        self.step_group.setVisible(real and section in _STEP_BOUNDARIES and not skipped_here)
        self.enable_button.setVisible(real and skipped_here)
        self.check_button.setVisible(real and section in _STEP_BOUNDARIES and testing)
        self.step_button.setVisible(real and section in _STEP_BOUNDARIES and not skipped_here)
        self.frames.run.setVisible(False)  # The docked Preview button triggers these.
        self.stripes.run_button.setVisible(False)
        self.resource_line.setText(f"{w.cpu_spin.value()} CPUs · {w.memory_spin.value()} GiB")
        self.resource_line.setToolTip(w._resource_summary())
        self.summary_heading.setVisible(real)
        self.submission_note.setVisible(real)
        self.show_images.setVisible(real and preparation_current)
        inspect = preparation_current and self.show_images.isChecked()
        self.checkpoint_view.setVisible(not real or inspect)
        self.summary.setVisible(real and not inspect)
        try:
            settings = w._method_settings()
        except ValueError:
            settings = {}
        self.denoise_comparison.sync(
            active=real and section == "denoise", busy=w._live_task is not None,
            applied=w.denoise_combo.currentText(), params=settings.get("denoise_params", {}),
            status=w.local_denoiser_status,
        )
        self.references.sync(
            w.reference_combo.currentText(), settings.get("reference_params", {}), real
        )
        self.denoise.sync(w.denoise_combo.currentText(), settings.get("denoise_params", {}), real)
        if not real:
            self.stack.setCurrentWidget(self.result_page)
            if w.session["demo"]:
                w.ring_combo.parentWidget().setTitle("Ring removal")
                for widget in (w.strength_spin, w.multiscale_check):
                    widget.show()
                    caption = w.ring_combo.parentWidget().layout().labelForField(widget)
                    if caption:
                        caption.show()
                w.ring_combo.parentWidget().show()
                w.denoise_combo.parentWidget().show()
            return
        self.stack.setCurrentWidget(
            self.stripe_page
            if section == "stripe"
            else self.result_page
            if section == "result"
            else self.frames
        )
        self.frames.set_section(section)
        for widget, owner in (
            (w.raw_filter_group, "raw"),
            (w.reference_merge_group, "raw"),
            (w.white_alignment_group, "normalization"),
            (w.normalization_note, "normalization"),
            (w.dose_group, "dose"),
            (w.normalized_filter_group, "normalized_outliers"),
            (w.ring_combo.parentWidget(), "stripe"),
            (w.denoise_combo.parentWidget(), "denoise"),
            (w.preparation_action_group, "result"),
        ):
            widget.setVisible(section == owner)
        w.processing_flow_note.hide()
        # Candidate controls expose the real science parameters; the demo strength
        # slider and multiscale checkbox do not govern these operations.
        for widget in (w.strength_spin, w.multiscale_check):
            widget.hide()
            caption = w.ring_combo.parentWidget().layout().labelForField(widget)
            if caption:
                caption.hide()
        w.ring_combo.parentWidget().setTitle("Applied stripe method")
        w.denoise_combo.parentWidget().setTitle("Applied denoising method")
        self.frames.test_controls.setTitle("Denoising comparison" if section == "denoise" else "Test settings")
        self.check_button.setText("Compare A and B" if section == "denoise" else "Preview")
        self.active_method.setText(f"Applied to full preparation: {w.ring_combo.currentText()}")
        method = (w.ring_combo.currentText(), settings.get("ring", {}))
        if method != self.recipe_selection:
            self.recipe_selection = deepcopy(method)
            if not self._applying:
                self.stripes.set_recipe(*method)
        busy = w._live_task is not None
        self.tabs.setEnabled(not busy)
        self.options.setEnabled(not busy)
        self.frames.index.setEnabled(not busy and self.frames.role.currentData() == "projection")
        self.frames.role.setEnabled(not busy)
        try:
            options = w._loading_options()
        except ValueError:
            options = {}
        loading = {k: v for k, v in options.items() if k != "output_dir"}
        sources = w.session["sources"]
        stride = max(1, loading.get("projection_stride", 1))
        selected = (len(sources["projections"]) + stride - 1) // stride
        if loading.get("max_projections"):
            selected = min(selected, loading["max_projections"])
        handle = w._dataset
        self.frames.index.setMaximum(max(0, selected - 1))
        layout_key = (
            id(handle),
            json.dumps(loading, sort_keys=True),
            tuple((id(paths), len(paths)) for paths in sources.values()),
        )
        if self.layout_key != layout_key:
            self.layout_key = layout_key
            self.frames.set_detector_height()
            for control in (self.frames.pixel_col, self.frames.pixel_row):
                with QtCore.QSignalBlocker(control):
                    control.setMaximum(999999)
                    control.setValue(-1)
            self.stripes.set_source(None)
            self._stripe_locator_requested = False
            if (
                handle is not None
                and handle.recipe
                and (
                    list(handle.recipe["loading"]["binning"]) == list(loading.get("binning", []))
                    and handle.recipe["loading"]["crop"] == loading.get("crop")
                    and handle.shape[0] == selected
                )
            ):
                self.frames.set_detector_height(handle.shape[1])
                self.stripes.set_source(
                    handle.shape,
                    loading=handle.recipe["loading"],
                    projection=w._dataset_projection,
                    normalized_retained=not getattr(handle, "intermediates_cleared", False),
                )
        state = (
            layout_key,
            w.method_parameters.toPlainText(),
            json.dumps(
                {
                    **{
                        k: v
                        for k, v in w.session["pipeline"].items()
                        if k not in ("advanced_settings", "radiography_denoise",
                                     "raw_filter", "normalized_filter")
                    },
                    # Filter state comes from the controls. The session copy is
                    # only written when a recipe is built, which is not an edit.
                    **{f"{stage}_filter": w._filter_control_settings(stage)
                       for stage in ("raw", "normalized")},
                },
                sort_keys=True,
                default=str,
            ),
            repr(w.session["display"].get("roi")),
            w.center_spin.value(),
            w.roll_spin.value(),
            w.correction_combo.currentText(),
        )
        if state != self.signature:
            self.signature = state
            self.frames.clear()
            if not self._applying:
                self.denoise_comparison.invalidate()
        # A/B are independent drafts. Adopting a tested method should leave the
        # comparison visible. Only changes to its source or geometry invalidate it.
        pipeline = w.session["pipeline"]
        upstream = tuple(
            repr(pipeline.get(k))
            for k in (
                "reference_method",
                "raw_filter",
                "normalized_filter",
                "outliers",
                "dose",
                "white_alignment_enabled",
                "white_alignment_text",
            )
        )
        stripe_signature = (
            layout_key,
            upstream,
            repr(w.session["display"].get("roi")),
            repr({k: v for k, v in settings.items() if k not in ("ring", "denoise_params")}),
            w.center_spin.value(),
            w.roll_spin.value(),
            w.correction_combo.currentText(),
            w.padding_spin.value(),
            w.session["display"].get("pixel_size_mm"),
            w.session["display"].get("pixel_height_mm"),
        )
        if self.stripe_signature != stripe_signature:
            self.stripe_signature = stripe_signature
            self.stripes.invalidate()
        self.active_method.setToolTip(json.dumps(method[1], indent=2) or "Backend defaults")
        self.frames.dose_enabled = w.tomography_dose_check.isChecked()
        self.frames.update_check_scope()
        self.frames.full_dose.setEnabled(not busy)
        self.frames.pixel_box.setEnabled(not busy)
        self.frames.dose_row_box.setEnabled(not busy)
        with QtCore.QSignalBlocker(self.cache_raw):
            self.cache_raw.setChecked(w.session.get("cache_raw_projections", True))
        self.cache_raw.setVisible(section == "raw" and w.raw_filter_check.isChecked())
        self.cache_raw.setEnabled(not busy)
        if section in _STEP_BOUNDARIES:
            through, title, description = self._boundary(section)
            self.step_button.setText(title)
            skipped = not self._included_steps().get(section, True)
            needs_local_cuda = (
                section == "stripe"
                and w.ring_combo.currentText() == GPU_VO_LABEL
                and not w._capabilities.get("advanced", {}).get("vo_gpu", {}).get("available")
            ) or (
                section == "denoise" and w.denoise_combo.currentText() == GPU_BM3D_LABEL
                and not w.local_denoiser_status(GPU_BM3D_LABEL)[0]
            )
            self.step_button.setEnabled(
                not busy
                and bool(selected)
                and not skipped
                and not needs_local_cuda
                and all(sources[k] for k in ("white", "dark"))
            )
            if w.stage == "Prepare":
                self._step_status(section, skipped, description, through)
            destination = self._next_tab()
            ready = skipped or self.step_complete or preparation_current
            self.step_next.setText(f"Continue · {SECTIONS[destination][0]} ▸")
            self.step_next.setEnabled(not busy and ready)
            self.step_next.setProperty("primary", bool(ready and not skipped))
            self.step_button.setText("Reprocess && save" if self.step_complete else "Process all && save")
            self.step_button.setProperty("primary", not self.step_complete)
            for control in (self.step_next, self.step_button):
                control.style().unpolish(control)
                control.style().polish(control)
            if skipped:
                self.dock_status.setText(
                    f"{SECTIONS[self.tab_index[section]][0]} is off in this recipe. "
                    "Enable it to tune parameters, or continue."
                )
            elif self.step_complete:
                self.dock_status.setText(
                    "✓ Saved for all projections. Browse them, then Continue. "
                    "Previewing other settings does not change the saved result."
                )
            elif needs_local_cuda:
                self.dock_status.setText(
                    "This method needs local CUDA. To run on a cluster GPU, use Summary → Cluster."
                )
            else:
                self.dock_status.setText(
                    "Preview settings (repeat freely) → Process all & save → Continue"
                )
        else:
            self.dock_status.setText(
                "Review the full recipe, then prepare locally or submit to the cluster."
                if not preparation_current else "Preparation is current. Continue to geometry."
            )
        self._needs_roi = needs_roi = (section == "dose" and self.frames.dose_enabled
                                       and not self._dose_roi_ready(options))
        self.dose_roi_button.setVisible(real and needs_roi)
        self.dose_roi_button.setEnabled(not busy)
        if needs_roi:
            self.dock_status.setText(
                "Set an open-beam ROI first. Place it on normalized transmission and scrub "
                "every projection; Preview and Process all & save follow."
            )
            self.step_button.setEnabled(False)
        self.frames.run.setEnabled(
            not busy and bool(selected) and not needs_roi
            and (section != "dose" or self.frames.dose_enabled)
            and (section != "denoise" or all(
                w.local_denoiser_status(box.currentText())[0]
                for box in self.denoise_comparison.boxes
            ))
        )
        self.locate.setEnabled(not busy and bool(selected))
        self.stripes.set_busy(busy)
        leap = w._capabilities.get("backends", {}).get("leap", {})
        if not isinstance(leap, dict):
            leap = {}
        slice_ok = leap.get("available", False) and leap.get("local_available", False)
        modeled = (
            w.correction_combo.currentText() != "Resample projections" or w.roll_spin.value() == 0
        )
        self.stripes.set_slice_capability(
            bool(slice_ok and modeled),
            "A local LEAP GPU and modeled roll (or zero resampled roll) are required for an FBP comparison.",
        )
        self.check_button.setEnabled(
            self.stripes.run_button.isEnabled() if section == "stripe" else self.frames.run.isEnabled()
        )
        if section == "denoise" and self.frames.images[0].image is None:
            self.denoise_comparison.render()
        if section == "result" and w.stage == "Prepare":
            self._sync_summary(selected, loading, busy, settings)
        resources = w.processing_resources
        if resources.ram and section in _STEP_BOUNDARIES:
            key = self._ram_key(section)
            ready = self.ram_result is not None and self.ram_result[0] == key
            self.step_button.setText("Reprocess" if ready else "Process scope")
            self.step_next.setEnabled(not busy and (ready or skipped))
            self.dock_status.setText("RAM only · " + (self.ram_result[2] if ready else resources.scope.currentText()))
            self.mode_buttons["saved"].setEnabled(ready)
            self.mode_buttons["saved"].setText("Browse RAM")
            if ready and self.mode_buttons["saved"].isChecked():
                if self.browser.group is not self.ram_result[1]:
                    self.browser.open_group(self.ram_result[1], section, "RAM · "+self.ram_result[2])
                    self.saved_stage = None
                self.stack.setCurrentWidget(self.browser)
            elif not ready:
                self.mode_buttons["check"].setChecked(True)
        else:
            self._sync_saved_view(section, busy)
        if (
            w.stage == "Prepare" and section == "stripe" and not busy
            and self.stack.currentWidget() is not self.browser
            and self.stripes._shape is None and selected
            and all(sources[k] for k in ("white", "dark"))
        ):
            self._prime_stripes(loading)

    # The saved stage each tab starts from (what the previous step produced).
    _INPUT_STAGES = {
        "normalization": ("raw_filtered", "references_aligned", "references_filtered", "references"),
        "dose": ("flat_corrected", "normalized"),
        "normalized_outliers": ("normalized", "flat_corrected"),
        "stripe": ("filtered", "normalized", "flat_corrected"),
        "denoise": ("striped", "filtered", "normalized", "flat_corrected"),
    }

    def _input_stage_for(self, section):
        """Most recent saved upstream stage, shown before this step is previewed."""
        roots = [p for p in (self.partial_path, self.window._real_run_dir) if p]
        for root in roots:
            for stage in self._INPUT_STAGES.get(section, ()):
                if (Path(root) / "checkpoints" / stage / "complete.json").is_file():
                    return str(root), stage
        return None

    def _sync_saved_view(self, section, busy):
        changed = section != self._last_section
        if changed:
            self._last_section = section
            self.project_stage = None
        focused = self.project_stage
        own = None if busy else focused or self._saved_stage_for(section)
        upstream = None if busy or own else self._input_stage_for(section)
        saved = own or upstream
        has_steps = section in _STEP_BOUNDARIES
        skipped = has_steps and not self._included_steps().get(section, True)
        self.view_mode.setVisible(bool(focused) or (has_steps and (not skipped or section == "denoise")))
        self.mode_buttons["check"].setText("Recipe summary" if section == "result" else "Compare settings")
        self.mode_buttons["saved"].setEnabled(saved is not None)
        self.mode_buttons["saved"].setText("Browse saved" if own or not upstream else "Browse input")
        self.mode_buttons["saved"].setToolTip(
            "Scroll through every projection of this step's saved result" if own
            else "Scroll through the saved result of the previous step (this step's input)" if upstream
            else "Process all & save, then browse every saved projection here"
        )
        if busy:
            return
        # Entering a tab: show its own saved result, else the previous step's
        # result, rather than an empty comparison. A preview switches back.
        if changed:
            canvases = self.stripes.images if section == "stripe" else self.frames.images
            if section == "denoise" and not own:
                self.mode_buttons["check"].setChecked(True)
            elif saved is not None and canvases[0].image is None and (own or section != "stripe"):
                self.mode_buttons["saved"].setChecked(True)
        if saved is None and self.mode_buttons["saved"].isChecked():
            self.mode_buttons["check"].setChecked(True)
        # An off step passes its input through unchanged, so it always shows that
        # input instead of empty comparison panes or disabled stripe controls.
        browsing = saved is not None and (
            (skipped and section != "denoise" and not focused)
            or ((has_steps or focused) and self.mode_buttons["saved"].isChecked()))
        if browsing:
            if saved != self.saved_stage or self.browser.group is None:
                if not self.browser.set_stage(*saved):
                    self.mode_buttons["check"].setChecked(True)
                    browsing = False
                else:
                    self.saved_stage = saved
            if browsing:
                self.stack.setCurrentWidget(self.browser)
                if self._browser_restore is not None:
                    self._restore_browser_position()
                prefix = ("Project checkpoint" if focused else "Step off · passes through" if skipped else
                          "Saved result" if own else "Input from the previous step")
                self.browser.title.setText(f"{prefix} · {self.browser.title_text()}")
        if browsing:
            self.check_button.setEnabled(not busy and not getattr(self, "_needs_roi", False))

    def _sync_storage(self, busy, preparation_current, run_dir):
        self.measure_path = run_dir
        report = self.storage_report if self.storage_dir == run_dir else None
        self.measure.setEnabled(bool(run_dir) and not busy)
        self.keep.setEnabled(
            preparation_current and bool(report and report["clearable"]) and not busy
        )
        self.next.setEnabled(not busy and preparation_current)
        if report:

            def size(key):
                return self._size(report[key])

            self.storage_note.setText(
                f"{run_dir}\nOn disk {size('total_bytes')}  ·  checkpoints {size('checkpoint_bytes')}"
                f"  ·  reclaimable {size('reclaimable_bytes')}  ·  retained after clearing {size('retained_bytes')}"
            )
            self.storage_note.setToolTip(
                "\n".join(
                    f"{stage}: {self._size(amount)}" for stage, amount in report["stages"].items()
                )
            )
        else:
            self.storage_note.setText(
                f"Saved checkpoints · {run_dir}"
                if run_dir
                else "Processing a step saves its checkpoint for this recipe."
            )

    @staticmethod
    def _size(value):
        if value >= 1024**3:
            return f"{value / 1024**3:.2f} GiB"
        return f"{value / 1024**2:.2f} MiB"

    def measure_storage(self):
        from .preparation_storage import preparation_storage

        w = self.window
        path = getattr(self, "measure_path", None)
        if not path:
            return

        def done(report):
            self.storage_report, self.storage_dir = report, path
            w.live_status.setText("Measured checkpoint storage on disk.")

        w._start_operation(
            "Measuring run storage…",
            lambda _, cancel: preparation_storage(path, cancel_event=cancel),
            done,
        )

    def keep_final(self):
        from .preparation_storage import keep_final_preparation, preparation_storage

        w = self.window
        path = w._real_run_dir
        report = self.storage_report
        if not report or self.storage_dir != path or not report["clearable"]:
            return
        answer = QtWidgets.QMessageBox.question(
            w,
            "Keep final preparation and clear intermediates?",
            f"{path}\n\nClear approximately {self._size(report['reclaimable_bytes'])} of intermediate "
            "checkpoints from this branch? Prepared transmission, attenuation, recipes, trials and reconstructions "
            "are retained. Repeating earlier steps will require the source TIFFs.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Cancel,
        )
        if answer != QtWidgets.QMessageBox.Yes:
            return
        stage = getattr(w._dataset, "reconstruction_stage", None)

        def compact(progress, cancel):
            error = None
            try:
                updated = keep_final_preparation(path, progress=progress, cancel_event=cancel)
            except OSError as exc:
                # Clearing may have reached the final-only commit before a filesystem
                # error. Reopen from disk so the next attempt can resume safely.
                error = str(exc)
                updated = preparation_storage(path)
            return updated, w._backend().open_dataset(path, reconstruction_stage=stage), error

        def done(result):
            self.source = self.source_key = None
            self.storage_report, handle, error = result
            self.storage_dir = path
            w._open_dataset_handle(handle, preserve_geometry=True)
            if error is not None:
                w.live_status.setText(
                    f"Checkpoint cleanup interrupted. Review storage and retry: {error}"
                )
                return
            if w._preparation_is_current():
                w.set_stage("Geometry", "Tomography")
            w.live_status.setText(
                f"Final preparation retained · {self._size(result[0]['total_bytes'])} on disk."
            )

        w._start_operation(
            "Verifying the final preparation and clearing intermediates…",
            compact,
            done,
            cancellable=False,
        )

    def _cache_raw_changed(self, checked):
        self.window.session["cache_raw_projections"] = checked
        self.window.mark_dirty()
        self.window._apply_live_state()

    def _boundary(self, section):
        if (
            section == "raw"
            and self.window.raw_filter_check.isChecked()
            and self.cache_raw.isChecked()
        ):
            return (
                "raw_filtered",
                "Process references and filter all projections",
                "Save merged and filtered references plus one detector-count stack for reuse by Normalize.",
            )
        if section == "normalization" and self.window.tomography_dose_check.isChecked():
            return (
                "flat_corrected",
                "Process flat/dark normalization",
                "Save pre-dose transmission. Dose can reuse it when you change the open-beam ROI.",
            )
        return _STEP_BOUNDARIES[section]

    def _next_tab(self):
        """Next visible tab, including steps that are off.

        Visiting an off step lets you enable it, or confirm skipping it, on a
        screen that shows its input. Use "Hide skipped tabs" to bypass them.
        """
        return next(
            (i for i in range(self.tabs.currentIndex() + 1, len(SECTIONS))
             if self.tabs.isTabVisible(i)),
            self.tab_index["result"],
        )

    def _saved_stage_for(self, section):
        """(run_dir, stage) committed for this tab with the current settings."""
        if section not in _STEP_BOUNDARIES or not self.step_complete or not self.step_path:
            return None
        through = self._boundary(section)[0]
        candidates = {
            "references": ("references_aligned", "references_filtered", "references"),
            "raw_filtered": ("raw_filtered",),
            "flat_corrected": ("flat_corrected", "normalized"),
            "normalized": ("normalized",),
            "filtered": ("filtered",),
            "striped": ("striped",),
            "preprocessed": ("preprocessed",),
        }.get(through, (through,))
        root = Path(self.step_path) / "checkpoints"
        for stage in candidates:
            if (root / stage / "complete.json").is_file():
                return str(self.step_path), stage
        return None

    def set_view_mode(self, mode):
        self.mode_buttons[mode].setChecked(True)
        self.window._apply_live_state()

    def _check_current(self):
        if self.mode_buttons["saved"].isChecked():
            self.set_view_mode("check")
        section = self.tabs.tabData(self.tabs.currentIndex())
        target = self.stripes.run_button if section == "stripe" else self.frames.run
        if target.isEnabled():
            target.click()

    def _enable_current(self):
        w = self.window
        section = self.tabs.tabData(self.tabs.currentIndex())
        if section == "dose":
            w.tomography_dose_check.setChecked(True)
        elif section == "normalized_outliers":
            w.normalized_filter_check.setChecked(True)
        elif section in ("stripe", "denoise"):
            box = w.ring_combo if section == "stripe" else w.denoise_combo
            for index in range(box.count()):
                if box.itemText(index) != "None" and box.model().item(index).isEnabled():
                    box.setCurrentIndex(index)
                    break
        w._apply_live_state()

    def advance_step(self):
        if self.step_next.isEnabled():
            self.tabs.setCurrentIndex(self._next_tab())

    def _step_recipe(self, section):
        w = self.window
        try:
            return w._recipe(snapshot_only=True)
        except ValueError as exc:
            if section in ("raw", "normalization") and "open-beam ROI" in str(exc):
                return w._recipe(preview_section="raw", snapshot_only=True)
            raise

    def _step_status(self, section, skipped, description, through):
        from .preparation_runs import compatible_preparation_branch

        w = self.window
        key = (
            section,
            through,
            skipped,
            self.signature,
            w.output_edit.text(),
            w.memory_spin.value(),
            w._dose_roi_loading,
            w._dose_roi_frame,
        )
        if key == self.step_state_key:
            return
        self.step_state_key = key
        self.step_complete = False
        self.step_path = None
        if skipped:
            self.step_note.setText("Skipped in the applied recipe.")
            return
        try:
            recipe = self._step_recipe(section)
            required = [through]
            if section == "raw":
                if recipe["preparation"]["outliers"]["enabled"]:
                    required.append("references_filtered")
                if recipe["preparation"].get("white_alignment"):
                    required.append("references_aligned")
            path, saved = compatible_preparation_branch(
                recipe, required, (self.partial_path, w._real_run_dir)
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.step_note.setText(str(exc))
            return
        self.step_complete = all(
            stage in saved or (stage == "flat_corrected" and "normalized (pre-dose)" in saved)
            for stage in required
        )
        self.step_path = str(path) if self.step_complete else None
        if saved:
            description += " Compatible checkpoints on disk: " + ", ".join(sorted(saved)) + "."
        self.step_note.setText(
            description + "\n" + w._backend().local_memory_summary(w.memory_spin.value())
        )
        self.step_note.setToolTip(str(path))

    def _ram_key(self, section):
        resources = self.window.processing_resources
        request = resources.request()
        return section, self.signature, request if request[0] == "Selected projection" else request[:1]+request[2:]

    def process_step(self):
        from .prepare_stage_actions import process_prepare_stage

        w = self.window
        section = self.tabs.tabData(self.tabs.currentIndex())
        if w._live_task is not None or section not in _STEP_BOUNDARIES:
            return
        through, title, _ = self._boundary(section)
        try:
            recipe = self._step_recipe(section)
            resources = w.processing_resources
            resources.validate()
            if resources.ram:
                from .processing_resources import ram_stage
                key, request = self._ram_key(section), resources.request()
                recipe["execution"].update(w._backend().local_resources(w._resources(), process_cap=True))
                def show_ram(value):
                    if key != self._ram_key(section):
                        w.live_status.setText("Trial settings changed. Run the selected scope again.")
                        return
                    self.ram_result = key, *value
                    self.mode_buttons["saved"].setChecked(True)
                    w._apply_live_state()
                    w.live_status.setText("RAM trial complete · "+value[1])
                w._start_operation("Processing RAM trial…",
                    lambda progress,cancel: ram_stage(recipe, section, request, progress, cancel),
                    show_ram, show_activity=False)
                return
        except (ValueError, OSError, KeyError, TypeError) as exc:
            w.live_status.setText(str(exc))
            return
        loading_options = w._loading_options()
        jobs = deepcopy(w.jobs)
        self.source = self.source_key = None

        def work(progress, cancel):
            result = process_prepare_stage(
                recipe,
                through,
                progress=progress,
                cancel_event=cancel,
                jobs=jobs,
                is_terminal=w._job_terminal,
            )

            if through == "preprocessed":
                from .preparation_storage import preparation_storage

                path = result["run_dir"]
                return (
                    result,
                    w._backend().open_dataset(path),
                    preparation_storage(path, cancel_event=cancel),
                )
            return result, None, None

        def done(value):
            result, handle, report = value
            self.partial_path = str(result["run_dir"])
            self.project_stage = None
            self.step_state_key = None
            self.storage_dir = self.storage_report = None
            if handle is not None:
                w._attach_preparation(recipe, loading_options, self.partial_path, handle, report)
                w.mark_dirty()
            w.live_status.setText(
                f"Saved {result['completed_stage']} checkpoint · {self.partial_path} · "
                "browse the saved projections, then Continue."
            )
            if through != "preprocessed":
                self.mode_buttons["saved"].setChecked(True)
                w._apply_live_state()
                w._rebuild_tree()
                w.mark_dirty()

        w._start_operation(title + "…", work, done, show_activity=False)

    def _preview(self, title, operation, display, *, section=None):
        from .preparation_runs import compatible_preparation_branch
        from .prepare_preview_inputs import PreparePreviewInputs

        w = self.window
        try:
            recipe = w._recipe(preview_section=section)
            limits = w._backend().local_resources(w._resources(), process_cap=True)
            recipe["execution"].update(memory_gb=limits["memory_gb"], cpus=limits["cpus"])
        except (ValueError, TypeError, KeyError, MemoryError, OSError) as exc:
            w.live_status.setText(str(exc))
            w.log(str(exc))
            return
        parents = (
            "flat_corrected",
            "raw_filtered",
            "references_aligned",
            "references_filtered",
            "references",
        )
        if section in ("raw", "locator", "white_alignment"):
            priorities = parents[1:]
        elif section == "normalization_only":
            priorities = parents
        elif section == "denoise":
            priorities = ("striped", "filtered", "normalized", *parents)
        elif section == "stripe":
            priorities = ("filtered", "normalized", *parents)
        else:
            priorities = ("normalized", *parents)
        try:
            branch, saved = compatible_preparation_branch(
                recipe, priorities, (self.partial_path, w._real_run_dir)
            )
            path = str(branch) if saved else None
        except (ValueError, OSError) as exc:
            w.live_status.setText(str(exc))
            return
        upstream = {
            key: value
            for key, value in recipe["preparation"].items()
            if key not in ("ring", "ring_method", "denoise", "denoise_params")
        }
        key = (
            path,
            tuple(sorted(saved)),
            json.dumps(
                [recipe["input"], recipe["loading"], upstream, recipe["execution"]], sort_keys=True
            ),
        )
        current_source = self.source if key == self.source_key else None
        # Drop the previous calibration before a different recipe allocates its scratch arrays.
        if current_source is None:
            self.source = self.source_key = None
        signature = self.signature

        def work(progress, cancel):
            from neutron_imaging_tools.resources import resource_context

            source = None
            if current_source is not None:
                try:
                    source = current_source.with_methods(recipe)
                except ValueError:
                    pass  # Source files or calibration changed since the previous preview.
            with resource_context(recipe["execution"]):
                if source is None:
                    source = PreparePreviewInputs(
                        recipe,
                        run_dir=path,
                        progress=progress,
                        cancel_event=cancel,
                        process_cap=True,
                    )
                return source, operation(source, recipe, progress, cancel)

        def done(result):
            if signature != self.signature:
                w.live_status.setText(
                    "Preview settings changed during processing. Test the current settings again."
                )
                return
            self.source, value = result
            self.source_key = key
            display(self.source, recipe, value)
            w.live_status.setText(
                f"Preview complete · {w._backend().local_memory_summary(w.memory_spin.value())}"
            )

        w._start_operation(title, work, done, show_activity=False)

    def _prime_stripes(self, loading):
        """Enable the stripe test from TIFF headers, then fetch a row locator.

        The panel previously stayed disabled until a full preparation existed
        or "Load detector view" was pressed. The shape is cheap to compute;
        the default row is the detector centre, giving a full sinogram.
        """
        w = self.window
        try:
            recipe = w._recipe(preview_section="stripe", snapshot_only=True)
            shape = w._backend().prepared_shape(recipe)
        except (ValueError, OSError, KeyError, TypeError, IndexError):
            return
        self.stripes.set_source(shape, loading=recipe["loading"], normalized_retained=True)
        if not self._stripe_locator_requested:
            self._stripe_locator_requested = True
            QtCore.QTimer.singleShot(0, self.load_locator)

    def load_locator(self):
        def read(source, recipe, progress, cancel):
            frame = source.locator_projection(len(source.files) // 2, cancel_event=cancel)
            stride = max(1, (max(frame.shape) + 767) // 768)
            return frame[::stride, ::stride].copy(), stride

        def done(source, recipe, result):
            frame, stride = result
            self.stripes.set_source(
                source.shape,
                loading=recipe["loading"],
                projection=frame,
                projection_scale_y=stride,
                normalized_retained=bool(
                    self.window._dataset
                    and not getattr(self.window._dataset, "intermediates_cleared", False)
                ),
            )

            self.stripes.edit_settings.setChecked(True)

        self._preview("Reading the detector row locator…", read, done, section="locator")

    def run_frame(self):
        section, index = self.tabs.tabData(self.tabs.currentIndex()), self.frames.index.value()
        if section == "denoise":
            self.run_denoise(index)
            return
        role = (
            self.frames.role.currentData()
            if section in ("raw", "normalization", "dose")
            else "projection"
        )
        if role == "white_alignment":
            section = "white_alignment"
        pixel = self.frames.pixel_row.value(), self.frames.pixel_col.value()
        full_dose = self.frames.full_dose.isChecked() and self.frames.dose_enabled
        row = self.frames.dose_row.value()

        def compare(source, recipe, progress, cancel):
            options = {}
            if section == "raw" and role in ("white", "dark"):
                options["pixel_yx"] = tuple(
                    n // 2 if value < 0 else value for n, value in zip(source.frame_shape, pixel)
                )
            if section == "dose" and role == "sinogram":
                y0, y1, _, _ = recipe["preparation"]["dose_roi"]
                selected = (y0 + y1 - 1) // 2 if row < 0 else row
                return source.dose_sinogram(selected, progress=progress, cancel_event=cancel)
            if section == "dose":
                options["full_dose_trace"] = full_dose
            result = source.compare(
                {"dose": "normalization", "normalization": "normalization_only"}.get(
                    section, section
                ),
                index=index,
                role=role,
                progress=progress,
                cancel_event=cancel,
                **options,
            )

            if role == "projection":
                result["projection_angle"] = source.projection_angle(index)
            return result

        def done(source, recipe, result):
            context = (
                f"Projection {index} · {result['projection_angle']:.3f}°"
                if role == "projection"
                else f"Detector row {result['detector_row']} · columns × selected projections"
                if role == "sinogram"
                else "White-field alignment"
                if role == "white_alignment"
                else f"Merged {role} reference"
            )
            if result.get("note"):
                context += " · " + result["note"]
            for control, n in zip(
                (self.frames.pixel_row, self.frames.pixel_col), source.frame_shape
            ):
                control.setMaximum(n - 1)
            self.frames.set_detector_height(source.frame_shape[0])
            self.frames.show_result(result, context)

        self._preview(
            "Comparing preparation settings…",
            compare,
            done,
            section="normalization_only" if section == "normalization" else section,
        )

    def run_denoise(self, index):
        panel = self.denoise_comparison
        candidates = panel.request()
        methods = [(DENOISE_CODES[name], params) for name, params in candidates]

        def compare(source, _recipe, progress, cancel):
            return source.compare_denoisers(index, methods, progress=progress, cancel_event=cancel)

        def done(source, _recipe, result):
            outputs, note = result
            context = f"Projection {index} · {source.projection_angle(index):.3f}°"
            panel.show(candidates, outputs, " · ".join(filter(None, (context, note))))

        self._preview("Comparing denoisers on one projection…", compare, done, section="denoise")

    def run_stripes(self, request):
        from .stripe_preview import compare_stripes

        handle = self.window._dataset
        loaded = handle.recipe["loading"] if handle is not None and handle.recipe else None

        def compare(source, recipe, progress, cancel):
            if tuple(request["shape"]) != tuple(source.shape):
                raise ValueError("The detector dimensions changed. Load the detector view again.")
            geometry = recipe["geometry"]
            calibrated_grid = loaded is not None and all(
                loaded.get(k) == recipe["loading"].get(k) for k in ("binning", "crop")
            )
            if not calibrated_grid:
                geometry = {**geometry, "center": (source.shape[2] - 1) / 2, "roll_deg": 0.0}
            reconstruction = {**recipe, "geometry": geometry}
            result = compare_stripes(
                dict(request, memory_bytes=source._preview_available_bytes()),
                lambda start, stop: source.sinogram_rows(
                    start, stop, progress=progress, cancel_event=cancel
                ),
                reconstruction_recipe=reconstruction,
                angles_deg=source.angles_deg,
                cpus=source.ncore,
                progress=progress,
                cancel_event=cancel,
            )
            return result, geometry, calibrated_grid

        def show(source, recipe, value):
            result, geometry, calibrated_grid = value
            self.stripes.show_result(result)
            if request["reconstruct"]:
                basis = "working geometry" if calibrated_grid else "nominal detector midpoint"
                self.stripes.status.setText(
                    self.stripes.status.text()
                    + f" · {basis}: center {geometry['center']:.3f} px, roll {geometry['roll_deg']:+.4f}°"
                )

        self._preview("Comparing stripe settings across all selected angles…", compare, show)
