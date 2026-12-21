"""Interactive, on-demand comparisons for the scientific tomography Prepare page."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from qtpy import QtCore, QtWidgets

from .comparison_display import ComparisonDisplay
from .workspace import button, combo, decimal, form_group, integer, label
from .workspace_model import DENOISE_CODES, DENOISE_METHODS, GPU_BM3D_LABEL, GPU_VO_LABEL
from .workspace_widgets import ImageCanvas, plot_widget


def pg_pen(color):
    import pyqtgraph as pg

    return pg.mkPen(color, style=QtCore.Qt.DashLine)

SECTIONS = (
    ("Overview", "overview", "Choose settings and process all steps or start at Crop"),
    ("Crop", "crop", "Select a rectangle on the native detector before binning"),
    ("Merge", "merge", "Merge white fields and any dark fields across exposures"),
    ("Raw outliers", "raw", "Inspect replaced pixels or signed differences on merged references and projections before normalization"),
    ("Align", "alignment", "Optional white-field alignment before normalization"),
    ("Normalize", "normalization", "Flat/dark correction of projection counts to transmission"),
    ("Dose", "dose", "Optional open-beam dose correction across projection angles"),
    ("Transmission outliers", "normalized_outliers", "Optional outlier replacement in normalized transmission"),
    ("Stripes", "stripe", "Optional detector-row stripe removal"),
    ("Denoise", "denoise", "Optional projection denoising"),
    ("Attenuation", "attenuation", "Preview or calculate −log(transmission) for the full scan"),
    ("Review", "result", "Inspect prepared projections and sinograms"),
)


# Each tab stops at a durable backend checkpoint. Raw projection filtering is
# applied while writing normalized projections, not while merging references.
_STEP_BOUNDARIES = {
    "merge": ("references", "Merge references", "Combine white exposures and any dark exposures separately. Projection angles stay separate."),
    "raw": (
        "references_filtered",
        "Filter raw counts",
        "Filter merged references now. Projection outliers will be removed during normalization.",
    ),
    "alignment": (
        "references_aligned", "Align white field",
        "Save the white field registered to the selected projection. Dark counts stay unchanged.",
    ),
    "normalization": (
        "normalized",
        "Process all projections through normalization",
        "Save normalized transmission for all selected projections.",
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
        "Denoise transmission",
        "Save final transmission using the applied denoiser and all preceding settings.",
    ),
}


class FrameComparison(QtWidgets.QWidget):
    resultsChanged = QtCore.Signal()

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
        self.scrubber = QtWidgets.QWidget()
        scrub = QtWidgets.QHBoxLayout(self.scrubber)
        scrub.setContentsMargins(0, 0, 0, 0)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setAccessibleName("Tomography projection")
        self.position = label("")
        scrub.addWidget(self.position)
        scrub.addWidget(self.slider, 1)
        self.index_label = label("Projection index")
        self.index = integer(0, 0, 0)
        form.addRow(self.index_label, self.index)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self.index.setValue)
        self.index.valueChanged.connect(self.slider.setValue)
        self.index.valueChanged.connect(self._update_position)
        scrub.addWidget(button("‹ Previous", self.index.stepDown))
        scrub.addWidget(button("Next ›", self.index.stepUp))
        layout.addWidget(self.scrubber)
        self.history = []
        self.history_bar = QtWidgets.QWidget()
        history_row = QtWidgets.QHBoxLayout(self.history_bar)
        history_row.setContentsMargins(0, 0, 0, 0)
        self.comparison_mode = combo(["Input and current output", "Previous and current output"])
        self.comparison_mode.currentIndexChanged.connect(self._render_history)
        self.use_previous = button("Use previous settings")
        history_row.addWidget(self.comparison_mode)
        history_row.addWidget(self.use_previous)
        history_row.addStretch()
        layout.addWidget(self.history_bar)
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
        self.dose_boxes = []
        for canvas in self.images[:2]:
            box = QtWidgets.QGraphicsRectItem()
            box.setPen(pg_pen("#f4bd61"))
            box.setZValue(15)
            box.setAcceptedMouseButtons(QtCore.Qt.NoButton)
            canvas.view_box.addItem(box, ignoreBounds=True)
            box.hide()
            self.dose_boxes.append(box)
        images = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        for canvas in self.images:
            images.addWidget(canvas)
        from .view_navigation import LinkedImageViews
        self.links = LinkedImageViews()
        for canvas in self.images:
            self.links.add(canvas)
        self.display_controls = ComparisonDisplay(editable=True)
        layout.addWidget(self.display_controls)
        from .analysis_panel import AnalysisPanel
        self.analysis = AnalysisPanel(self.images[:2])
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        split.addWidget(images)
        split.addWidget(self.analysis)
        split.setChildrenCollapsible(False)
        self.comparison_split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.comparison_split.addWidget(split)
        layout.addWidget(self.comparison_split, 2)
        self.profiles = plot_widget()
        self.profiles.addLegend(offset=(-8, 5))
        self.factors = plot_widget("Applied dose multiplier", "Projection index", "Multiplier")
        self.factors.setXLink(self.profiles)
        self.charts = charts = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        charts.addWidget(self.profiles)
        charts.addWidget(self.factors)
        charts.setMaximumHeight(170)
        self.power_plot = plot_widget("Reactor power", "Projection index", "TIFF value")
        self.power_plot.addLegend(offset=(4, 4))
        self.power_plot.setXLink(self.profiles)
        charts.addWidget(self.power_plot)
        self.power_plot.hide()
        self.comparison_split.addWidget(charts)
        self.comparison_split.setChildrenCollapsible(False)
        self.verdict = label("")
        self.verdict.setWordWrap(True)
        self.verdict.setAccessibleName("Step check verdict")
        self.verdict.hide()
        self.metrics = label("", muted=True)
        self.metrics.setWordWrap(True)
        self.metrics.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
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

    def _update_position(self):
        self.position.setText(f"Projection {self.index.value()+1} / {self.index.maximum()+1}")

    def _role_changed(self):
        role = self.role.currentData()
        self.scrubber.setVisible(role == "projection")
        projection = role == "projection"
        reference = self.section == "merge" and role in ("white", "dark")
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
        elif self.section == "merge" and role in ("white", "dark"):
            title = "Check reference merge"
        elif role == "white_alignment":
            title = "Check alignment"
        else:
            title = "Check selected projection"
        self.run.setText(title)

    def _pick_pixel(self, canvas, event):
        if (
            self.section != "merge"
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

    def set_section(self, section, has_dark=True):
        if section == self.section and getattr(self, "_has_dark", None) == has_dark:
            return
        self.section = section
        self.history.clear()
        self._has_dark = has_dark
        self.links.reset()
        dose = section == "dose"
        self.comparison_split.setOrientation(QtCore.Qt.Horizontal if dose else QtCore.Qt.Vertical)
        self.charts.setOrientation(QtCore.Qt.Vertical if dose else QtCore.Qt.Horizontal)
        self.charts.setMaximumHeight(16777215 if dose else 170)
        self.comparison_split.setSizes([615, 360] if dose else [600, 170])
        for plot in (self.profiles, self.factors, self.power_plot):
            plot.getAxis("left").setWidth(104 if dose else None)
        with QtCore.QSignalBlocker(self.role):
            self.role.clear()
            if section == "dose":
                self.role.addItem("Single projection", "projection")
                self.role.addItem("Sinogram · all projections", "sinogram")
            elif section == "merge":
                self.role.addItem("White field", "white")
                if has_dark:
                    self.role.addItem("Dark field", "dark")
            else:
                self.role.addItem("Projection", "projection")
                if section == "raw":
                    self.role.addItem("Merged white", "white")
                    if has_dark:
                        self.role.addItem("Merged dark", "dark")
        self.role.setVisible(section in ("merge", "raw", "dose"))
        self.role_label.setVisible(section in ("merge", "raw", "dose"))
        self._role_changed()

    def clear(self, *_):
        for box in self.dose_boxes:
            box.hide()
        self.history_bar.hide()
        # Keep one output for a same-image comparison, not its input and diagnostics.
        if self.history:
            self.history[:] = [self.history[-1]]
        self.current_preview = None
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
        self.resultsChanged.emit()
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

    def remember_preview(self, key, settings, result, caption):
        if self.history and self.history[-1][0] != key:
            self.history.clear()
        self.history[:] = self.history[-1:]
        self.history.append((key, settings, result["after"], result["native_pair"][1]))
        self.current_preview = result, caption
        with QtCore.QSignalBlocker(self.comparison_mode):
            self.comparison_mode.setCurrentIndex(0)
        self.history_bar.setVisible(len(self.history) == 2)
        self._render_history()

    def _render_history(self, *_):
        if not self.current_preview:
            return
        result, caption = self.current_preview
        if self.comparison_mode.currentIndex() and len(self.history) == 2:
            _, _, previous, native = self.history[0]
            result = dict(result, before=previous, before_label="Previous output",
                          after_label="Current output", difference_label="Current − previous",
                          native_pair=(native, result["native_pair"][1]), outlier_map=None,
                          merge_trace=None, history=True)
            caption = "Previous and current outputs · " + caption
        self.show_result(result, caption)

    def show_result(self, result, caption):
        before, after = (np.asarray(result[key], dtype=np.float32) for key in ("before", "after"))
        comparable = result.get("comparable", True)
        stride = tuple(result.get("display_stride", (1, 1)))
        for canvas in self.images:
            canvas.pixel_stride = stride
            canvas.view_box.setAspectLocked(self.role.currentData() != "sinogram")
        counts = self.section in ("merge", "raw") or self.role.currentData() == "white_alignment"
        units = "counts" if counts else "transmission"
        outliers = self._is_outlier_step() and comparable and not result.get("history")
        outlier_map = result.get("outlier_map") if outliers else None
        self.images[1].show()
        with self.links.updating_images():
            self.display_controls.set_images(
                self.images, before, after,
                after - before if comparable and outlier_map is None else None,
                titles=(result["before_label"], result["after_label"], result.get("difference_label", "After − before")),
                comparable=comparable, units=units, outlier_map=outlier_map,
                outlier_stride=stride[0] if outlier_map is not None else 1,
            )
        self.analysis.set_pair(result.get("native_pair"), stride=stride,
                               origin=result.get("origin", (0,0)), binning=result.get("binning", (1,1)),
                               context=caption, space="tomography-"+str(self.role.currentData()))
        from .image_analysis import PixelBlocks
        blocks = None
        if outlier_map is not None and result.get("native_pair"):
            blocks = PixelBlocks(result["native_pair"], stride[0], result.get("origin", (0, 0)),
                                 result.get("binning", (1, 1)))
        for canvas in self.images:
            canvas.pixel_blocks = blocks
        metrics = {k: v for k, v in result["metrics"].items()}
        self.metrics.setText(
            "\n".join(
                f"{key}: {value:.5g}"
                if isinstance(value, (float, np.floating))
                else f"{key}: {value:,}" if isinstance(value, (int, np.integer)) and not isinstance(value, bool)
                else f"{key}: {value}"
                for key, value in metrics.items()
            )
        )
        self._set_verdict(*(self._outlier_verdict(result) if outliers else (None, None)))
        self.resultsChanged.emit()
        self.profiles.clear()
        self.profiles.enableAutoRange(axis="x")
        self.factors.clear()
        trace = result.get("trace")
        merge = result.get("merge_trace")
        self.factors.setVisible(bool(trace))
        self.power_plot.clear()
        self.power_plot.hide()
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
            index = np.asarray(trace["projection_index"]) + 1
            caption += (
                " · Dose trajectory for all selected projections"
                if trace["full_acquisition"]
                else " · Dose measured for this projection"
            )
            for plot in (self.profiles, self.factors, self.power_plot):
                plot.setLabel("bottom", "Projection")
                plot.getAxis("bottom").enableAutoSIPrefix(False)
            self.profiles.setXRange(.5, self.index.maximum()+1.5, padding=0)
            self.profiles.setLabel("left", "Median transmission")
            if "row_after_median" in trace:
                self.profiles.setTitle(f"ROI row {result['detector_row']}", size="10pt")
                for key, name, color in (
                    ("row_before_median", "Before dose", "#8498b5"),
                    ("row_after_median", "After dose", "#57c9bc"),
                ):
                    self.profiles.plot(index, trace[key], name=name, pen=color)
            else:
                self.profiles.setTitle("Open beam", size="10pt")
                medians = np.asarray(trace["roi_median"])
                self.profiles.plot(index, medians, name="Before", symbol="o", symbolSize=5, pen="#8498b5")
                self.profiles.plot(index, medians * trace["dose_multiplier"], name="After",
                                   symbol="+", symbolSize=7, pen="#57c9bc")
            power, failed = result.get("power", ({}, 0))
            self.power_plot.setVisible(bool(power))
            if power:
                self.power_plot.setTitle("Reactor power" if result["channel"] == "auto" else "TIFF channel", size="10pt")
                for i, (name, values) in enumerate(power.items()):
                    color = ("#57c9bc", "#f4bd61", "#b99cef")[i % 3]
                    self.power_plot.plot(index, values, name=name, connect="finite", pen=color,
                                         symbol="o", symbolSize=3, symbolBrush=color, symbolPen=None)
            else:
                caption += " · No matching power readings. Use Select power TIFF tag…"
            if failed:
                caption += f" · {failed} unreadable TIFF headers"
            self.factors.setTitle("Dose multiplier", size="10pt")
            self.factors.plot(index, trace["dose_multiplier"], symbol="o", symbolSize=4, pen="#ffa24c")
            if self.role.currentData() != "sinogram":
                for plot in (self.profiles, self.factors, self.power_plot):
                    plot.addLine(x=self.index.value()+1, pen="#dddddd")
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
            self.charts.setSizes([200, 160, 200])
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
        self.tabs.setElideMode(QtCore.Qt.ElideNone)
        self.tabs.setStyleSheet("QTabBar::tab { padding: 5px 5px; }")
        self.tabs.setDrawBase(False)
        self.tab_index = {}
        for title, key, description in SECTIONS:
            index = self.tabs.addTab(title)
            self.tab_index[key] = index
            self.tabs.setTabData(index, key)
            self.tabs.setTabToolTip(index, description)
        self.method_checks = {}
        for key, box, title in (("ring", w.ring_combo, "Enable stripe removal"),
                                ("denoise_params", w.denoise_combo, "Enable projection denoising")):
            check = QtWidgets.QCheckBox(title)
            box.parentWidget().layout().insertRow(0, check)
            check.toggled.connect(lambda on, k=key, b=box: self._toggle_method(k, b, on))
            self.method_checks[key] = check
        self._build_overview()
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
        self.show_images.setChecked(True)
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
        self.measure = button("Measure disk use", self.measure_storage)
        self.keep = button("Clear intermediate caches…", self.keep_final)
        self.cleanup_note = label("", muted=True)
        self.cleanup_note.setWordWrap(True)
        self.next = button("Continue to Geometry", self._continue_geometry)
        self.next.setToolTip("Inspect prepared projections and adjust geometry.")
        storage.addWidget(self.measure)
        storage.addWidget(self.cleanup_note)
        storage.addWidget(self.keep)
        result_layout.addWidget(self.summary_heading)
        result_layout.addWidget(self.submission_note)
        result_layout.addWidget(self.summary, 1)
        result_layout.addWidget(self.actions)
        result_layout.addWidget(self.show_images)
        result_layout.addWidget(self.checkpoint_view, 1)
        self.frames = FrameComparison(self.run_frame)
        self.frames.analysis.window_owner = window
        self.frames.use_previous.clicked.connect(self._restore_preview_settings)
        self.denoise_comparison = DenoiseAlternatives(self.frames, self.apply_denoise)
        self.frames.test_controls.layout().addRow(self.denoise_comparison.controls)
        for box in self.denoise_comparison.boxes:
            box.currentTextChanged.connect(lambda _: w._apply_live_state() if w._live_ready else None)
        self.step_group, step_form = form_group("Processing details")
        self.step_note = label("", muted=True)
        self.step_note.setWordWrap(True)
        self.cache_raw = QtWidgets.QCheckBox("Cache filtered projections for Normalize")
        self.cache_raw.setToolTip(
            "Adds one lossless detector-count stack. Clear to save only the references and filter projection counts when needed."
        )
        self.cache_raw.toggled.connect(self._cache_raw_changed)
        self.step_next = button("Continue", self.advance_step, tip="Open the next preprocessing step.")
        self.step_complete = False
        self.step_button = button("Process step", self.process_step, primary=True)
        self.step_button.setToolTip(
            "Save a lossless checkpoint for all selected projections."
        )
        w.tomography_storage.layout().addRow(self.cache_raw)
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
        # Dose needs an ROI before it can preview or save; offer it as the next action.
        self.dose_roi_button = button("Set open-beam ROI…", w._edit_dose_roi, primary=True)
        self.dose_roi_button.setToolTip("Draw the open-beam region before dose correction.")
        self.measure.setToolTip("Measure actual checkpoint storage for this run.")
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
        dock.addWidget(self.dose_roi_button)
        self._dock_layout = dock
        self._dock_anchor = QtWidgets.QWidget()  # View toggle is inserted here.
        self._dock_anchor.hide()
        dock.addWidget(self._dock_anchor)
        dock.addLayout(actions)
        dock.addLayout(resources)
        self.skip_space = QtWidgets.QWidget()
        actions.addWidget(self.skip_space, 1)
        actions.addWidget(self.step_next, 1)
        self.partial_path = None
        self.step_path = self.input_stage = None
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

        from .tomography_alignment import AlignmentView
        self.alignment = AlignmentView(w)
        self.dose_editor = None
        self.browser = SavedStageBrowser()
        self.browser.analysis.window_owner = window
        self.ram_result = self.ram_store = self.ram_recipe = None
        self.stack = QtWidgets.QStackedWidget()
        self.crop_view = ImageCanvas("Full detector · native pixels")
        self.crop_view.roi.addScaleHandle((0, 0), (1, 1))
        self.crop_view.roi.addScaleHandle((1, 0), (0, 1))
        self.crop_view.roi.addScaleHandle((0, 1), (1, 0))
        w.crop_bounds.bind(self.crop_view)
        self.stack.addWidget(self.crop_view)
        for widget in (self.frames, self.alignment, self.stripe_page, self.overview_page, self.result_page, self.browser):
            self.stack.addWidget(widget)
        self.results_group = QtWidgets.QGroupBox("Results")
        results = QtWidgets.QVBoxLayout(self.results_group)
        self.saved_alignment = QtWidgets.QLabel()
        self.result_fields = (self.alignment.note, self.saved_alignment, self.frames.verdict,
                              self.frames.metrics, self.stripes.metrics)
        for field in self.result_fields:
            field.setTextFormat(QtCore.Qt.PlainText)
            field.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            field.setWordWrap(True)
            results.addWidget(field)
        self.results_group.hide()
        self.frames.resultsChanged.connect(self._sync_results)
        self.stripes.resultsChanged.connect(self._sync_results)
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
        self._input_key = None
        self._processed_steps = set()
        self.input_timer = QtCore.QTimer(self.tabs)
        self.input_timer.setSingleShot(True)
        self.input_timer.setInterval(120)
        self.input_timer.timeout.connect(self._load_input)
        w.crop_frame.valueChanged.connect(self._schedule_input)
        for control in (self.frames.index, self.frames.dose_row):
            control.valueChanged.connect(self._schedule_input)
        self.frames.role.currentIndexChanged.connect(self._schedule_input)
        self.browser.index.valueChanged.connect(self._remember_projection)
        self.tab_bar = QtWidgets.QWidget()
        bar = QtWidgets.QHBoxLayout(self.tab_bar)
        bar.setContentsMargins(0, 0, 0, 0)
        bar.addWidget(self.tabs, 1)
        page.addWidget(self.tab_bar)
        page.addWidget(self.stack, 1)
        self.footer = QtWidgets.QWidget()  # Retained for layout compatibility; empty.
        self.next.setProperty("primary", True)
        self.output_path = QtWidgets.QLineEdit()
        self.output_path.setReadOnly(True)
        self.output_path.setAccessibleName("Cache output folder")
        dock.addWidget(self.output_path)
        dock.addWidget(w.final_folder_button)
        dock.addWidget(w.prepare_button)
        dock.addWidget(self.next)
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
        for control in (w.prepare_cpu_spin, w.prepare_memory_spin, w.prepare_gpu_spin):
            control.valueChanged.connect(self._submission_controls_changed)

    def _submission_controls_changed(self, *_args):
        w = self.window
        if (
            w._live_ready
            and not w._updating
            and not w.session["demo"]
            and w.mode == "Tomography"
            and w.stage == "Prepare"
            and self.tabs.tabData(self.tabs.currentIndex()) in ("overview", "attenuation", "result")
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
            f"Now using {method}. Save with File → Export processing settings…"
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

    def _toggle_method(self, key, box, enabled):
        if not enabled:
            box.setCurrentText("None")
            return
        # Restore the previous choice and its parameters via _switch_method.
        previous = self.window.session.get("skipped_prepare_methods", {}).get(key, {}).get("method")
        choices = [box.findText(previous)] if previous else []
        for index in choices + list(range(box.count())):
            if index >= 0 and box.itemText(index) != "None" and box.model().item(index).isEnabled():
                box.setCurrentIndex(index)
                return
        self.window.live_status.setText("No available method for this step.")
        self.window._apply_live_state()

    def _dose_roi_ready(self, options):
        w = self.window
        try:
            signature = w._roi_loading_signature(options)
        except (KeyError, TypeError, ValueError):
            return False
        return bool(w._dose_roi_frame == "processed" and w.session["display"].get("roi")
                    and w._dose_roi_loading == signature)

    def _included_steps(self):
        w = self.window
        return {
            "raw": w.raw_filter_check.isChecked(),
            "alignment": w.white_alignment_check.isChecked(),
            "dose": w.tomography_dose_check.isChecked(),
            "normalized_outliers": w.normalized_filter_check.isChecked(),
            "stripe": w.ring_combo.currentText() != "None",
            "denoise": w.denoise_combo.currentText() != "None",
        }

    def _sync_tabs(self):
        included = self._included_steps()
        with QtCore.QSignalBlocker(self.tabs):
            for index, (title, key, description) in enumerate(SECTIONS):
                skipped = not included.get(key, True)
                self.tabs.setTabText(index, title)
                self.tabs.setTabTextColor(index, QtCore.Qt.gray if skipped else self.tabs.palette().windowText().color())
                self.tabs.setTabToolTip(
                    index, description + (" (skipped in full preparation)" if skipped else "")
                )
        return self.tabs.tabData(self.tabs.currentIndex())

    def _build_overview(self):
        w = self.window
        self.overview_page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(self.overview_page)
        layout.setContentsMargins(0, 0, 0, 0)
        actions = QtWidgets.QHBoxLayout()
        self.scope = label("")
        self.scope.setWordWrap(True)
        actions.addWidget(self.scope, 1)
        self.load_settings = button("Import settings…", w.import_processing_settings,
                                    tip="Apply tomography settings to this scan and keep its files and output folder.")
        self.save_settings = button("Export settings…", w.export_processing_settings,
                                    tip="Save reusable tomography settings as JSON for another scan.")
        actions.addWidget(self.load_settings)
        actions.addWidget(self.save_settings)
        layout.addLayout(actions)
        tree = self.overview = QtWidgets.QTreeWidget()
        tree.setAccessibleName("Tomography processing overview")
        tree.setRootIsDecorated(False)
        tree.setAlternatingRowColors(True)
        tree.setHeaderLabels(["Step", "Method", "Current settings", ""])
        header = tree.header()
        header.setStretchLastSection(False)
        for column in (0, 1, 3):
            header.setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        # Keep the step editors as the single source of recipe settings.
        sources = {
            "merge": w.reference_combo, "raw": w.raw_filter_check,
            "alignment": w.white_alignment_check, "dose": w.tomography_dose_check,
            "normalized_outliers": w.normalized_filter_check,
            "stripe": w.ring_combo, "denoise": w.denoise_combo,
        }
        self.overview_controls = {}
        for title, key, description in SECTIONS[1:-1]:
            index = self.tab_index[key]
            item = QtWidgets.QTreeWidgetItem(tree, [title, "", "", ""])
            item.setData(0, QtCore.Qt.UserRole, index)
            item.setToolTip(0, description)
            source = sources.get(key)
            if source is not None:
                if isinstance(source, QtWidgets.QComboBox):
                    control = QtWidgets.QComboBox()
                    control.setModel(source.model())
                    control.currentIndexChanged.connect(source.setCurrentIndex)
                else:
                    control = QtWidgets.QCheckBox("Enable")
                    control.clicked.connect(source.setChecked)
                control.setAccessibleName(title)
                tree.setItemWidget(item, 1, control)
                self.overview_controls[key] = (control, source)
            edit = button("Open", lambda _, i=index: self.tabs.setCurrentIndex(i))
            edit.setAccessibleName(f"Open {title}")
            edit.setMinimumWidth(76)
            edit.setStyleSheet("QPushButton { margin: 2px 4px; padding: 2px 6px; }")
            tree.setItemWidget(item, 3, edit)
        tree.itemActivated.connect(
            lambda item, _: self.tabs.setCurrentIndex(item.data(0, QtCore.Qt.UserRole))
        )
        layout.addWidget(tree, 1)
        sampling = QtWidgets.QHBoxLayout()
        self.sampling_controls = {}
        for title, source in (("Bin Y", w.binning_y), ("Bin X", w.binning_x),
                              ("Stride", w.projection_stride), ("Limit", w.max_projections)):
            control = integer(source.value(), source.minimum(), source.maximum())
            control.setSpecialValueText(source.specialValueText())
            control.setAccessibleName(title)
            control.setKeyboardTracking(False)
            control.valueChanged.connect(source.setValue)
            sampling.addWidget(label(title))
            sampling.addWidget(control, 1)
            self.sampling_controls[source] = control
        layout.addLayout(sampling)
        self.ram_estimate = label("")
        self.ram_estimate.setWordWrap(True)
        self.ram_estimate.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.ram_estimate.setToolTip(
            "Estimated host RAM for a fresh disk-backed run. Includes 1 GiB for the process "
            "and 25% headroom. Actual use varies with worker count, codecs and libraries. "
            "Excludes GPU memory and disk space."
        )
        budget = QtWidgets.QHBoxLayout()
        budget.addWidget(self.ram_estimate, 1)
        self.use_ram = button("Use estimate", lambda: w.prepare_memory_spin.setValue(self.suggested_ram))
        budget.addWidget(self.use_ram)
        layout.addLayout(budget)
        self.use_disk = button("Use disk cache and full scan", self._use_disk,
                               tip="Switch Dataset storage and scope for a cluster job. Keep the selected stride and limit.")
        layout.addWidget(self.use_disk)
        self._native_key = None

    def _use_disk(self):
        resources = self.window.processing_resources
        resources.scope.setCurrentText("Full scan")
        resources.storage.setCurrentText("Disk cache")

    def _sync_ram_estimate(self, state, busy):
        from neutron_imaging_tools.workflow_runner import tiff_metadata
        from .processing_resources import preparation_ram_estimate

        w = self.window
        recipe = state["recipe"]
        resources = w.processing_resources
        cluster = w.prepare_target_combo.currentText() == "Cluster"
        self.use_disk.setVisible(cluster and (resources.ram or resources.scope.currentIndex() != 0)
                                 and state["state"] in ("ready", "blocked"))
        self.use_disk.setEnabled(not busy)
        self.use_ram.hide()
        self.ram_estimate.clear()
        if not recipe or state["state"] in ("saved", "prepared", "queued"):
            return
        try:
            first = recipe["input"]["projection_files"][0]
            key = (id(w.session["sources"]["projections"]), first)
            if key != self._native_key:
                self._native_shape = tiff_metadata(first)["shape"]
                self._native_key = key
            cpus = w.prepare_cpu_spin.value()
            estimate = preparation_ram_estimate(recipe, self._native_shape, cpus)
        except (ValueError, OSError, KeyError, IndexError, TypeError, RuntimeError) as exc:
            self.ram_estimate.setText(f"RAM estimate unavailable · {exc}")
            return
        n, h, width = estimate["shape"]
        self.suggested_ram = estimate["suggested_gib"]
        self.ram_estimate.setText(
            f"{n} × {h} × {width} · Estimated RAM with disk cache · {estimate['single_gib']} GiB "
            f"for one worker · {self.suggested_ram} GiB suggested at {cpus} CPUs ({estimate['peak']})"
        )
        self.use_ram.setText(f"Use {self.suggested_ram} GiB")
        self.use_ram.setVisible(cluster)
        self.use_ram.setEnabled(not busy and self.suggested_ram <= w.prepare_memory_spin.maximum())

    def _sync_overview(self, selected, loading, busy, params):
        w = self.window
        sources = w.session["sources"]
        ny, nx = loading.get("binning", (w.binning_y.value(), w.binning_x.value()))
        crop = loading.get("crop")
        area = (
            f"native crop Y {crop[0]}:{crop[1]}, X {crop[2]}:{crop[3]}" if crop else "full detector"
        )
        self.scope.setText(
            f"{selected} of {len(sources['projections'])} projections · stride {w.projection_stride.value()} · "
            f"{ny} × {nx} binning"
        )
        for source, control in self.sampling_controls.items():
            control.setEnabled(not busy)
            with QtCore.QSignalBlocker(control):
                control.setValue(source.value())
        self.load_settings.setEnabled(not busy)
        self.save_settings.setEnabled(not busy)
        for control, source in self.overview_controls.values():
            control.setEnabled(not busy)
            with QtCore.QSignalBlocker(control):
                if isinstance(control, QtWidgets.QComboBox):
                    control.setCurrentIndex(source.currentIndex())
                    control.setToolTip(source.currentText())
                else:
                    control.setChecked(source.isChecked())
        details = self._settings_rows(params, overview=True)
        details.update(crop=("Crop", area), attenuation=("Attenuation", "−log(transmission)"))
        for key, (_, setting) in details.items():
            item = self.overview.topLevelItem(self.tab_index[key] - 1)
            item.setText(2, setting)
            item.setToolTip(2, setting)

    def _settings_rows(self, params, *, overview=False):
        w = self.window
        sources = w.session["sources"]

        def method_text(method, options):
            if method == "None":
                return "Skipped"
            arguments = ", ".join(f"{key}={value}" for key, value in options.items())
            if overview:
                return arguments or "Default parameters"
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
        return {
            "merge": (
                "Merge references",
                f"{len(sources['white'])} white, {len(sources['dark'])} dark · "
                + method_text(w.reference_combo.currentText(), params.get("reference_params", {})),
            ),
            "raw": ("Raw outliers", outlier_text("raw")),
            "alignment": (
                "White-field alignment",
                "Enabled" if w.white_alignment_check.isChecked() else "Skipped",
            ),
            "normalization": ("Normalize", "(projection − dark) / (white − dark)" if sources["dark"]
             else "Preliminary · projection / white without dark correction"),
            "dose": (
                "Open-beam dose",
                (f"ROI (x, y, width, height) = {roi}" if roi else "Select a dose ROI")
                if w.tomography_dose_check.isChecked()
                else "Skipped",
            ),
            "normalized_outliers": ("Transmission outliers", outlier_text("normalized")),
            "stripe": ("Stripe removal", method_text(w.ring_combo.currentText(), params.get("ring", {}))),
            "denoise": (
                "Projection denoising",
                method_text(w.denoise_combo.currentText(), params.get("denoise_params", {})),
            ),
        }

    def _sync_summary(self, busy, params, current):
        w = self.window
        rows = self._settings_rows(params).values()
        self.summary.setUpdatesEnabled(False)
        try:
            self.summary.clear()
            for step, setting in rows:
                item = QtWidgets.QTreeWidgetItem([step, setting])
                item.setToolTip(1, setting)
                self.summary.addTopLevelItem(item)
        finally:
            self.summary.setUpdatesEnabled(True)
        path = w._real_run_dir if current else self.partial_path
        self.actions.setVisible(bool(path))
        self.keep.setVisible(current)
        self.cleanup_note.setVisible(current)
        self._sync_storage(busy, current, str(path) if path else None)
        self.next.show()
        self.next.setEnabled(not busy and current)
        self.show_images.setVisible(current)
        self.checkpoint_view.setVisible(current and self.show_images.isChecked())
        self.summary.setVisible(current and not self.show_images.isChecked())
        self.summary_heading.setText("Prepared projections and sinograms" if current else "No prepared scan for these settings")
        self.submission_note.setText(str(path) if current else "Complete Attenuation to review the full scan.")
        self.dock_status.setText("Inspect images or continue to Geometry." if current else "Return to Attenuation to finish processing.")
        if not current:
            self.next.hide()
            self.step_next.setText("Go to Attenuation")
            self.step_next.setMaximumWidth(16777215)
            self.step_next.setToolTip("Return to the final processing step.")
            self.step_next.setEnabled(not busy)
            self.step_next.show()

    def _sync_full_run(self, busy, *, overview):
        w = self.window
        state = w.preparation_action_state()
        if overview:
            self._sync_ram_estimate(state, busy)
        current = state["state"] == "prepared"
        path = str(state.get("run_dir") or w.output_edit.text())
        self.output_path.setText(path)
        self.output_path.setToolTip(path)
        self.output_path.show()
        w.final_folder_button.setVisible(state["state"] in ("ready","saved","blocked","prepared"))
        w.final_folder_button.setEnabled(not busy)
        w.preparation_action_group.setVisible(not current and state["state"] != "saved")
        self._overview_destination = "result" if current else "crop"
        self.step_next.setVisible(current or overview)
        self.step_next.setText("Review prepared scan")
        self.step_next.setMaximumWidth(16777215)
        self.step_next.setToolTip("Open prepared projections and sinograms.")
        self.step_next.setEnabled(current and not busy)
        if overview and not current:
            self.step_next.setText("Start at Crop ▸")
            self.step_next.setToolTip("Go through the processing steps individually.")
            self.step_next.setEnabled(not busy)
            self.step_next.setProperty("primary", False)
        ready = state["state"] == "ready"
        action = state["label"]
        message = state["message"]
        local = w.prepare_target_combo.currentText() == "Local"
        if overview and state["state"] in ("ready", "blocked"):
            action = "Process all steps" if local else "Submit all steps to cluster"
        if ready:
            if overview:
                message = "Run all enabled steps through attenuation, or start at Crop to go step by step."
            else:
                if local:
                    action = "Calculate attenuation and save"
                message = "Preview one projection or finish all selected views. Completed steps are reused."
            try:
                w.processing_resources.validate(production=True)
            except ValueError as exc:
                message = str(exc)
                ready = False
        w.prepare_button.setVisible(not current)
        w.prepare_button.setEnabled(not busy and state["enabled"] and (ready or state["state"] == "saved"))
        w.prepare_button.setText(action)
        w.prepare_button.setToolTip("Reuse completed steps and save transmission and −log(transmission)."
                                   if ready else message)
        self.dock_status.setText(
            w.live_status.text() if busy else
            "Attenuation is ready. Continue to Review." if current else message
        )

    def _continue_geometry(self):
        if self.window._preparation_is_current():
            self.window.set_stage("Geometry", "Tomography")

    def select_result(self):
        self.project_stage = None
        self.tabs.setCurrentIndex(self.tab_index["result"])

    def open_saved_stage(self, run_dir, stage):
        section = {
            "references": "merge", "references_filtered": "raw", "raw_filtered": "raw",
            "references_aligned": "alignment", "flat_corrected": "normalization",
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
        self.input_timer.stop()
        self._native_key = None
        self._input_key = None
        self._processed_steps.clear()
        self._close_dose()
        self.ram_result = self.ram_store = self.ram_recipe = None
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
        self.crop_view.set_image(None)
        self.frames.history.clear()
        self.alignment.clear()
        self.mode_buttons["check"].setChecked(True)
        self.frames.clear()
        self.denoise_comparison.reset()
        self.stripes.set_source(None)
        with QtCore.QSignalBlocker(self.show_images):
            self.show_images.setChecked(True)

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
            self.show_images.setChecked(True)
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
        if not in_prepare:
            w.tomography_crop_group.hide()
        w.inspector_dock.setVisible(in_prepare)
        for key, box in (("ring", w.ring_combo), ("denoise_params", w.denoise_combo)):
            check = self.method_checks[key]
            active = box.currentText() != "None"
            with QtCore.QSignalBlocker(check):
                check.setChecked(active)
            check.setVisible(real)
            check.setEnabled(w._live_task is None)
            box.setEnabled(not real or (active and w._live_task is None))
        self.results_group.hide()
        self.actions.setVisible(real)
        section = self._sync_tabs() if real else "result"
        if (not in_prepare or section != "crop") and self.crop_view.image is not None:
            self.crop_view.set_image(None)
        if not in_prepare:
            self.input_timer.stop()
            self._input_key = None
        elif section != self._last_section:
            self._last_section = section
            self.project_stage = None
            self.browser.play.setChecked(False)
            self.mode_buttons["saved" if preparation_current else "check"].setChecked(True)
            self._input_key = None
            if section == "stripe":
                self.stripes.invalidate()
            elif section == "denoise":
                self.denoise_comparison.invalidate()
        skipped_here = section in _STEP_BOUNDARIES and not self._included_steps().get(section, True)
        if not in_prepare or section != "dose" or skipped_here:
            self._close_dose()
        testing = not skipped_here
        self.skip_space.setVisible(real and skipped_here)
        self.step_next.setVisible(real and section != "result")
        self.next.hide()
        if not in_prepare or section not in ("overview", "attenuation"):
            for control in (self.output_path, w.final_folder_button, w.prepare_button):
                control.hide()
        # A step that is off shows only how to switch it on.
        self.frames.test_controls.setVisible(
            real and section not in ("overview", "crop", "alignment", "stripe", "result") and testing)
        self.stripes.test_controls.setVisible(real and section == "stripe" and not skipped_here)
        self.step_group.setVisible(real and section in _STEP_BOUNDARIES and not skipped_here)
        self.step_group.setTitle("Processing details")
        self.check_button.setVisible(real and (section in _STEP_BOUNDARIES or section == "attenuation") and testing)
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
            self.overview_page
            if section == "overview"
            else self.crop_view
            if section == "crop"
            else self.alignment
            if section == "alignment"
            else self.stripe_page
            if section == "stripe"
            else self.result_page
            if section == "result"
            else self.frames
        )
        self.frames.set_section(section, bool(w.session["sources"]["dark"]))
        for widget, owner in (
            (w.raw_filter_group, "raw"),
            (w.tomography_crop_group, "crop"),
            (w.reference_merge_group, "merge"),
            (w.white_alignment_group, "alignment"),
            (w.normalization_note, "normalization"),
            (w.dose_group, "dose"),
            (w.normalized_filter_group, "normalized_outliers"),
            (w.ring_combo.parentWidget(), "stripe"),
            (w.denoise_combo.parentWidget(), "denoise"),
            (w.preparation_action_group, "attenuation"),
        ):
            widget.setVisible(section == owner and (owner != "crop" or in_prepare))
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
        self.check_button.setToolTip(
            "Compare A and B in memory without changing saved results."
            if section in ("denoise", "stripe") else
            "Preview this step in memory without changing saved results."
        )
        self.active_method.setText(f"Applied to full preparation: {w.ring_combo.currentText()}")
        method = (w.ring_combo.currentText(), settings.get("ring", {}))
        if method != self.recipe_selection:
            self.recipe_selection = deepcopy(method)
            if not self._applying:
                self.stripes.set_recipe(*method)
        busy = w._live_task is not None
        self.tabs.setEnabled(not busy)
        self.frames.index.setEnabled(not busy and self.frames.role.currentData() == "projection")
        self.frames.scrubber.setEnabled(not busy)
        self.frames.role.setEnabled(not busy)
        self.frames.history_bar.setEnabled(not busy)
        try:
            options = w._loading_options()
        except ValueError:
            options = {}
        loading = {k: v for k, v in options.items() if k != "output_dir"}
        sources = w.session["sources"]
        w.crop_frame.setMaximum(max(0, len(sources["projections"]) - 1))
        w.crop_slider.setMaximum(w.crop_frame.maximum())
        browsing_crop = in_prepare and section == "crop" and bool(sources["projections"])
        for control in (w.crop_frame, w.crop_slider):
            control.setEnabled(browsing_crop and (not busy or self.crop_view.image is not None))
        editable = browsing_crop and not busy and self.crop_view.image is not None
        w.crop_bounds.setEnabled(editable)
        w.apply_tomo_crop.setEnabled(editable)
        w.reset_tomo_crop.setEnabled(editable or (not busy and bool(loading.get("crop"))))
        dark_index = self.frames.role.findData("dark")
        if dark_index >= 0:
            self.frames.role.model().item(dark_index).setEnabled(bool(sources["dark"]))
            if not sources["dark"] and self.frames.role.currentIndex() == dark_index:
                self.frames.role.setCurrentIndex(0)
        stride = max(1, loading.get("projection_stride", 1))
        selected = (len(sources["projections"]) + stride - 1) // stride
        if loading.get("max_projections"):
            selected = min(selected, loading["max_projections"])
        if browsing_crop:
            w.crop_bounds.set_sampling(w.binning_x.value(), w.binning_y.value(), selected)
        handle = w._dataset
        self.frames.index.setMaximum(max(0, selected - 1))
        self.frames.slider.setMaximum(self.frames.index.maximum())
        self.frames._update_position()
        w.white_alignment_group.setEnabled(not busy)
        w.alignment_projection.setMaximum(max(0, selected - 1) if selected else 999999)
        layout_key = (
            id(handle),
            json.dumps(loading, sort_keys=True),
            tuple((id(paths), len(paths)) for paths in sources.values()),
        )
        if self.layout_key != layout_key:
            self.layout_key = layout_key
            self.crop_view.set_image(None, title="Full detector · native pixels")
            w.crop_bounds.setEnabled(False)
            w.crop_bounds.size_note.clear()
            w.apply_tomo_crop.setEnabled(False)
            self._processed_steps.clear()
            self.frames.set_detector_height()
            for control in (self.frames.pixel_col, self.frames.pixel_row):
                with QtCore.QSignalBlocker(control):
                    control.setMaximum(999999)
                    control.setValue(-1)
            self.stripes.set_source(None)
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
                        if k not in ("advanced_settings", "radiography_denoise", "dose_channel",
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
            self.alignment.clear()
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
        self.cache_raw.setVisible(not w.processing_resources.ram)
        self.cache_raw.setEnabled(not busy)
        if section in _STEP_BOUNDARIES:
            through, _, description = self._boundary(section)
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
                and bool(sources["white"])
            )
            if w.stage == "Prepare":
                self._step_status(section, skipped, description, through)
            destination = self._next_tab()
            ready = skipped or self.step_complete or preparation_current
            self.step_next.setText("Skip" if skipped else "Continue")
            self.step_next.setMaximumWidth(130 if skipped else 16777215)
            self.step_next.setToolTip(f"{self.step_next.text()} to {SECTIONS[destination][0]}")
            self.step_next.setEnabled(not busy and ready)
            self.step_next.setProperty("primary", bool(ready))
            if self.step_complete:
                self._processed_steps.add(section)
            self.step_button.setText("Reprocess" if section in self._processed_steps else "Process step")
            self.step_button.setToolTip(description)
            self.step_button.setProperty("primary", not self.step_complete)
            for control in (self.step_next, self.step_button):
                control.style().unpolish(control)
                control.style().polish(control)
            if skipped:
                self.dock_status.setText(
                    f"{SECTIONS[self.tab_index[section]][0]} is off in this recipe. "
                    "Use the checkbox to enable it, or select Skip."
                )
            elif self.step_complete:
                self.dock_status.setText(
                    "✓ Saved for all projections. Browse them, then Continue. "
                    "Previewing other settings does not change the saved result."
                )
            elif needs_local_cuda:
                self.dock_status.setText(
                    "This method needs local CUDA. To run on a cluster GPU, choose Cluster in Attenuation."
                )
            else:
                self.dock_status.setText(
                    "Preview tests one selection. Process step saves a checkpoint and enables Continue."
                )
        elif section == "crop":
            self.step_next.setText("Continue")
            self.step_next.setMaximumWidth(16777215)
            self.step_next.setEnabled(not busy and bool(selected))
            self.step_next.setToolTip("Continue to Merge")
            self.dock_status.setText(
                "Apply crop to projections and references before binning, merging and filtering. Continue uses the applied area."
            )
        if section == "alignment" and not skipped:
            controls = w.white_alignment_group
            minimum = 2 if controls.tilt.isChecked() else 1
            missing = controls.method.currentData() != "grid" and len(controls.points) < minimum
            if missing:
                self.dock_status.setText(f"Click {minimum} distinct spot(s) on the white field or choose Automatic grid.")
                self.step_button.setEnabled(False)
        self._needs_roi = needs_roi = (section == "dose" and self.frames.dose_enabled
                                       and not self._dose_roi_ready(options))
        self.dose_roi_button.setVisible(real and needs_roi)
        self.dose_roi_button.setEnabled(not busy)
        if needs_roi:
            self.dock_status.setText(
                "Set an open-beam ROI first. Place it on normalized transmission and scrub "
                "every projection. Then preview or process all projections."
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
        if section == "alignment" and not skipped and missing:
            self.check_button.setEnabled(False)
        if section == "denoise" and self.frames.images[0].image is None:
            self.denoise_comparison.render()
        if section == "overview" and in_prepare:
            self._sync_overview(selected, loading, busy, settings)
        if section in ("overview", "attenuation") and in_prepare:
            self._sync_full_run(busy, overview=section == "overview")
        if section == "result" and in_prepare:
            self._sync_summary(busy, settings, preparation_current)
        resources = w.processing_resources
        if resources.ram and section in _STEP_BOUNDARIES:
            key = self._ram_key(section)
            full = resources.scope.currentText() == "Full scan"
            ready = self.ram_result is not None and self.ram_result[0] == key
            if full and not ready and not skipped and self._ram_matches(section):
                from .processing_resources import ram_view
                stage = self._boundary(section)[0]
                group = ram_view(self.ram_store, self.ram_recipe, stage)
                self.ram_result = key, group, f"{stage} · full scan"
                ready = True
            self.step_button.setText("Reprocess" if ready else ("Process step" if full else "Process scope"))
            self.step_button.setToolTip("Process the selected scope in RAM without saving a checkpoint.")
            self.step_next.setEnabled(not busy and (ready or skipped or (full and preparation_current)))
            self.step_next.setProperty("primary", ready or skipped)
            self.step_button.setProperty("primary", not ready)
            if not skipped and not needs_roi and not (section == "alignment" and missing):
                if ready:
                    self.dock_status.setText("Ready in RAM · " + self.ram_result[2])
                elif full:
                    self.dock_status.setText("Process step runs missing earlier steps with the current settings.")
                else:
                    self.dock_status.setText("RAM trial · " + resources.scope.currentText())
            self.view_mode.setVisible(not skipped)
            self.mode_buttons["check"].setText("Compare settings")
            self.mode_buttons["saved"].setEnabled(ready)
            self.mode_buttons["saved"].setText("Browse RAM")
            if skipped and (upstream := self._previous_ram_group(section)) is not None:
                if self.browser.group is not upstream:
                    self.browser.open_group(upstream, section, "RAM input")
                    self.saved_stage = None
                self.browser.title.setText("Step off · passes through the previous RAM result")
                self.stack.setCurrentWidget(self.browser)
            elif ready and self.mode_buttons["saved"].isChecked():
                if self.browser.group is not self.ram_result[1]:
                    self.browser.open_group(self.ram_result[1], section, "RAM · "+self.ram_result[2])
                    self.saved_stage = None
                self.stack.setCurrentWidget(self.browser)
            elif not ready:
                self.mode_buttons["check"].setChecked(True)
        else:
            self._sync_saved_view(section, busy)
        if (
            w.stage == "Prepare" and section == "stripe" and not busy and not skipped
            and self.stack.currentWidget() is not self.browser
            and self.stripes._shape is None and selected
            and bool(sources["white"])
        ):
            self._prime_stripes()
            self.check_button.setEnabled(self.stripes.run_button.isEnabled())
        if self.dose_editor is not None:
            if self._editor_key != self.signature:
                self._close_dose()
            else:
                self.stack.setCurrentWidget(self.dose_editor)
                self.frames.test_controls.hide()
                self.step_group.hide()
                self.view_mode.hide()
                self.dose_roi_button.hide()
                w.draw_dose_roi_button.setEnabled(False)
                for button in (self.step_button, self.step_next, self.check_button):
                    button.hide()
                self.dock_status.setText("Check the rectangle across projections, then select Use this ROI.")
                return
        self._sync_results()
        if in_prepare and not busy:
            self._schedule_input()

    def _sync_results(self):
        from .tomography_alignment import alignment_text

        w = self.window
        page = self.stack.currentWidget()
        fields = []
        title = "Preview results"
        if w.stage == "Prepare" and w.mode == "Tomography" and not w.session["demo"]:
            if page is self.alignment and w.white_alignment_check.isChecked():
                fields = [self.alignment.note]
                title = "Alignment results"
            elif page is self.frames:
                fields = [self.frames.verdict, self.frames.metrics]
            elif page is self.stripe_page:
                fields = [self.stripes.metrics]
            elif page is self.browser and self.browser.stage in ("references_aligned", "alignment"):
                group = self.browser.group
                ram = isinstance(group, dict)
                metadata = group if ram else group.attrs.get("metadata", {})
                self.saved_alignment.setText(alignment_text(metadata.get("white_alignment_result")))
                fields = [self.saved_alignment]
                title = "RAM alignment" if ram else "Saved alignment"
        for field in self.result_fields:
            field.setVisible(field in fields and bool(field.text()))
        self.results_group.setTitle(title)
        self.results_group.setVisible(any(field.text() for field in fields))

    # The saved stage each tab starts from (what the previous step produced).
    _INPUT_STAGES = {
        "raw": ("references",),
        "alignment": ("references_filtered", "references"),
        "normalization": ("raw_filtered", "references_aligned", "references_filtered", "references"),
        "dose": ("flat_corrected", "normalized"),
        "normalized_outliers": ("normalized", "flat_corrected"),
        "stripe": ("filtered", "normalized", "flat_corrected"),
        "denoise": ("striped", "filtered", "normalized", "flat_corrected"),
    }

    def _input_stage_for(self, section):
        """Most recent saved upstream stage, shown before this step is previewed."""
        return self.input_stage if section in self._INPUT_STAGES else None

    def _sync_saved_view(self, section, busy):
        focused = self.project_stage
        own = None if busy else focused or self._saved_stage_for(section)
        upstream = None if busy or own else self._input_stage_for(section)
        saved = own or upstream
        has_steps = section in _STEP_BOUNDARIES
        skipped = has_steps and not self._included_steps().get(section, True)
        self.view_mode.setVisible(bool(focused) or (has_steps and not skipped))
        self.mode_buttons["check"].setText("Recipe summary" if section == "result" else "Compare settings")
        self.mode_buttons["saved"].setEnabled(saved is not None)
        self.mode_buttons["saved"].setText("Browse saved" if own or not upstream else "Browse input")
        self.mode_buttons["saved"].setToolTip(
            "Scroll through every projection of this step's saved result" if own
            else "Scroll through the saved result of the previous step (this step's input)" if upstream
            else "Process this step to save and browse the results"
        )
        if busy:
            return
        if saved is None and self.mode_buttons["saved"].isChecked():
            self.mode_buttons["check"].setChecked(True)
        # An off step passes its input through unchanged, so it always shows that
        # input instead of empty comparison panes or disabled stripe controls.
        browsing = saved is not None and (
            (skipped and not focused)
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
        scan = report.get("scan") if report else None
        self.measure.setEnabled(bool(run_dir) and not busy)
        self.keep.setEnabled(
            preparation_current and bool(scan and scan["clearable"]) and not busy
        )
        if not preparation_current:
            cleanup = ""
        elif not scan:
            cleanup = "Measure disk use to check which intermediate caches can be cleared."
        elif scan["clearable"]:
            cleanup = (
                f"Intermediate caches across {len(scan['branches'])} preparation folders: "
                f"{self._size(scan['intermediate_bytes'])}. "
                f"Estimated disk space to free: {self._size(scan['reclaimable_bytes'])}. "
                "Keeps final prepared projections and attenuation."
            )
        elif report["cleared"]:
            cleanup = "Intermediate caches cleared. Final prepared projections and attenuation are available."
        else:
            cleanup = "No intermediate caches available to clear."
        self.cleanup_note.setText(cleanup)
        self.keep.setToolTip(cleanup)
        if report:

            def size(key):
                return self._size(report[key])

            usage = f"{run_dir}\nOn disk {size('total_bytes')} · checkpoints {size('checkpoint_bytes')}"
            if scan:
                usage += f"\nCurrent variant retained after clearing {size('retained_bytes')}"
            self.storage_note.setText(usage)
            self.storage_note.setToolTip(
                "\n".join(
                    f"{stage}: {self._size(amount)}" for stage, amount in report["stages"].items()
                )
            )
        else:
            self.storage_note.setToolTip("")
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

    def measure_storage(self, *, path=None):
        from .preparation_storage import scan_preparation_storage

        w = self.window
        path = path or getattr(self, "measure_path", None)
        if not path:
            return

        def done(report):
            self.storage_report, self.storage_dir = report, path
            w._rebuild_tree()
            w.live_status.setText("Measured checkpoint storage on disk.")

        w._start_operation(
            "Measuring run storage…",
            lambda _, cancel: scan_preparation_storage(path, cancel_event=cancel),
            done,
        )

    def keep_final(self):
        from .preparation_storage import keep_final_scan, scan_preparation_storage

        w = self.window
        path = w._real_run_dir
        report = self.storage_report
        scan = report.get("scan") if report else None
        if self.storage_dir != path or not scan or not scan["clearable"]:
            return
        answer = QtWidgets.QMessageBox.question(
            w,
            "Clear intermediate caches?",
            f"Delete intermediate preprocessing checkpoints across {len(scan['branches'])} "
            f"preparation folders for this scan?\n\n{path}\n\n"
            f"Intermediate cache data to remove: {self._size(scan['intermediate_bytes'])}.\n"
            f"Estimated disk space to free: {self._size(scan['reclaimable_bytes'])}.\n\n"
            "Shared checkpoint files are counted once. Files linked elsewhere remain stored.\n\n"
            "Each completed final preparation is verified before cleanup. Prepared transmission, attenuation, "
            "source TIFFs, recipes, trials and reconstructions are retained. Previewing or repeating "
            "earlier processing steps may require reading the source TIFFs again.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Cancel,
        )
        if answer != QtWidgets.QMessageBox.Yes:
            return
        stage = getattr(w._dataset, "reconstruction_stage", None)

        def compact(progress, cancel):
            error = None
            try:
                updated = keep_final_scan(path, progress=progress, cancel_event=cancel)
            except OSError as exc:
                # Clearing may have reached the final-only commit before a filesystem
                # error. Reopen from disk so the next attempt can resume safely.
                error = str(exc)
                updated = scan_preparation_storage(path)
            return updated, w._backend().open_dataset(path, reconstruction_stage=stage), error

        def done(result):
            self.source = self.source_key = None
            self.saved_stage = self.project_stage = None
            self.browser.clear()
            self.step_state_key = None
            self.storage_report, handle, error = result
            self.storage_dir = path
            w._open_dataset_handle(handle, preserve_geometry=True)
            if error is not None:
                w.live_status.setText(
                    f"Checkpoint cleanup interrupted. Review storage and retry: {error}"
                )
                return
            w.live_status.setText(
                f"Intermediate caches cleared · final preparation retained · "
                f"{self._size(result[0]['total_bytes'])} on disk."
            )

        w._start_operation(
            "Verifying final preparation and clearing intermediate caches…",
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
            and (self.window.processing_resources.ram or self.cache_raw.isChecked())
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
        return min(self.tabs.currentIndex() + 1, self.tab_index["result"])

    def _saved_stage_for(self, section):
        """(run_dir, stage) committed for this tab with the current settings."""
        if section not in _STEP_BOUNDARIES or not self.step_complete or not self.step_path:
            return None
        through = self._boundary(section)[0]
        candidates = {
            "references": ("references",),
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

    def _remember_projection(self, position):
        browser = self.browser
        if (self.stack.currentWidget() is not browser or browser.group is None
                or "projections" not in browser.group or browser.view.currentText() != "Projection"):
            return
        indices = browser.group.get("indices") if self.window.processing_resources.ram else None
        self.frames.index.setValue(position if indices is None else int(indices[position]))

    def _ram_matches(self, section):
        from .preparation_runs import matches_stage

        if self.ram_store is None or self.window.processing_resources.scope.currentText() != "Full scan":
            return False
        boundary = self._boundary(section)[0]
        try:
            return (boundary in self.ram_store.stages
                    and matches_stage(self.ram_recipe, self._step_recipe(section), boundary))
        except (ValueError, OSError, TypeError, KeyError):
            return False

    def _previous_ram_group(self, section):
        if not self.window.processing_resources.ram or self.ram_result is None:
            return None
        key, group, _ = self.ram_result
        included = self._included_steps()
        previous = next((name for _, name, _ in reversed(SECTIONS[:self.tab_index[section]])
                         if included.get(name, True)), None)
        if previous not in _STEP_BOUNDARIES:
            return None
        if self._ram_matches(previous):
            from .processing_resources import ram_view
            stage = self._boundary(previous)[0]
            if key[0] == previous and key[2][0] == "Full scan" and "projections" in group:
                return group
            return ram_view(self.ram_store, self.ram_recipe, stage)
        if (previous and key[0] == previous and "projections" in group
                and key == self._ram_key(previous)):
            return group
        return None

    def _input_selection(self):
        section = self.tabs.tabData(self.tabs.currentIndex())
        if section == "crop":
            return section, self.window.crop_frame.value(), "projection", -1
        role = self.frames.role.currentData() if section in ("merge", "raw", "normalization", "dose") else "projection"
        if section == "alignment":
            return section, self.window.alignment_projection.value(), "white", -1
        if section == "stripe":
            return section, self.frames.index.value(), "sinogram", self.stripes.row.value()
        return section, self.frames.index.value(), role, self.frames.dose_row.value()

    def _schedule_input(self, *_):
        w = self.window
        section = self.tabs.tabData(self.tabs.currentIndex())
        if (w.stage != "Prepare" or w.mode != "Tomography" or w.session["demo"]
                or (section not in _STEP_BOUNDARIES and section not in ("crop", "attenuation"))
                or not w.session["sources"]["projections"]
                or self.mode_buttons["saved"].isChecked() or self.stack.currentWidget() is self.browser
                or not self._included_steps().get(section, True)):
            self.input_timer.stop()
            self._input_key = None
            return
        # A stripe input spans every angle. Prime the initial view once, then
        # leave row selection and A/B edits local until explicit Preview.
        if section == "stripe" and (
            self.stripes.pending_edits or self.stripes.images[0].image is not None
        ):
            self.input_timer.stop()
            return
        key = self.signature, self._input_selection(), self.partial_path, w.processing_resources.ram
        if key != self._input_key and w._live_task is None:
            self._input_key = key
            if section == "crop":
                w.apply_tomo_crop.setEnabled(False)
            self.input_timer.start()

    def _load_input(self):
        w = self.window
        if (w._closing or w._live_task is not None or w.stage != "Prepare"
                or self.stack.currentWidget() is self.browser or not self._input_key):
            return
        section, index, role, row = self._input_selection()
        key = self._input_key
        if section == "stripe" and (
            self.stripes.pending_edits or self.stripes.row_slider.isSliderDown()
        ):
            return
        if section == "crop":
            self._load_crop(index, key)
            return
        if section == "dose" and self._needs_roi:
            self.edit_dose()
            return
        if section == "alignment":
            self._alignment_view(False)
            return
        panel = self.stripes if section == "stripe" else self.frames
        if panel.images[0].image is not None and panel.images[1].image is not None:
            return
        status = self.stripes.status if section == "stripe" else self.frames.note
        status.setText("Before shows the input to this step. Preview compares the current settings.")
        need_locator = section == "stripe" and self.stripes.projection.image is None
        # Full-scan checkpoints use the same source validation as disk previews.
        ram = (self._previous_ram_group(section)
               if w.processing_resources.scope.currentText() != "Full scan" else None)

        def read(source, recipe, progress, cancel):
            image, label, sinogram, note = source.step_input(
                section, index, role, row, progress, cancel, ram=ram,
            )
            stride = max(1, (max(image.shape) + 1535) // 1536) if source.downsample else 1
            plane = image[::stride, ::stride].copy() if stride > 1 else image
            locator = None
            if need_locator:
                frame = source.locator_projection(index, cancel_event=cancel) if sinogram else image
                scale = max(1, (max(frame.shape) + 767) // 768)
                locator = frame[::scale, ::scale].copy(), scale
            return image, plane, stride, label, sinogram, note, locator

        def show(source, recipe, value):
            if key != self._input_key or self._input_selection() != key[1]:
                return
            image, plane, stride, label, sinogram, note, locator = value
            self.frames.set_detector_height(source.frame_shape[0])
            if locator is not None:
                self.stripes.set_projection(*locator)
            for canvas in panel.images:
                canvas.pixel_stride = (stride, stride)
                canvas.view_box.setAspectLocked(not sinogram)
            units = "counts" if section in ("merge", "raw", "normalization") else "transmission"
            if panel is self.frames:
                with panel.links.updating_images():
                    panel.display_controls.set_input(panel.images, plane, f"Before · {label}", units)
            else:
                panel.display_controls.set_input(panel.images, plane, f"Before · {label}", units)
            panel.analysis.set_pair(
                (image,), stride=(stride, stride), context=label,
                origin=(0, 0) if sinogram else (source.crop[0], source.crop[2]),
                binning=(1, source.binning[1]) if sinogram else source.binning,
                space="sinogram" if sinogram else "tomography-" + str(role),
            )
            if section == "dose":
                self._show_dose_boxes(recipe)
            status.setText(note or f"{label} · Preview to compare, or process this step.")

        preview = "normalization_only" if section == "normalization" or (
            section == "dose" and self._needs_roi) else section
        self._preview("Loading preparation input…", read, show, section=preview, input_only=True)

    def apply_crop(self):
        x, y, width, height = self.crop_view.roi_bounds()
        if width and height:
            if width < 2 * self.window.binning_x.value() or height < 2 * self.window.binning_y.value():
                self.dock_status.setText("Enlarge the crop to keep at least 2 × 2 pixels after binning.")
                return
            full = (height, width) == self.crop_view.image.shape
            self.window._set_detector_crop(None if full else [y, y + height, x, x + width])
            self.window.processing_resources.update_estimate()

    def reset_crop(self):
        if self.crop_view.image is not None:
            height, width = self.crop_view.image.shape
            self.window.crop_bounds.set_rectangle(0, width, 0, height)
        self.window._set_detector_crop(None)
        self.window.processing_resources.update_estimate()

    def _load_crop(self, index, key):
        w = self.window
        try:
            options = w._loading_options()
            crop = options["crop"]
            options.update(crop=None, binning=[1, 1], projection_stride=1,
                           max_projections=None, angle_source="manual")
            session = deepcopy(w.session)
            session["pipeline"].update(dose=False, white_alignment_enabled=False)
            recipe = w._backend().make_recipe(session, options)
        except (ValueError, TypeError, KeyError) as exc:
            w.live_status.setText(str(exc))
            return

        def show(preview):
            if key != self._input_key or self._input_selection() != key[1]:
                return
            canvas = self.crop_view
            restore = canvas.image is None or canvas.image.shape != preview["image"].shape
            canvas.set_image(preview["image"], title=f"Full detector · source projection {index} · native pixels")
            canvas.set_roi_visible(True)
            if restore:
                height, width = canvas.image.shape
                y0, y1, x0, x1 = crop or (0, height, 0, width)
                w.crop_bounds.set_rectangle(x0, x1, y0, y1)
            w.crop_bounds.setEnabled(True)
            w.apply_tomo_crop.setEnabled(True)
            w.live_status.setText("Native detector ready")

        w._start_operation("Loading native detector…",
                           lambda _p, _c: w._backend().preview_for_roi(recipe, index=index),
                           show, show_activity=False)

    def _show_dose_boxes(self, recipe):
        if self.frames.role.currentData() != "projection":
            return
        roi = recipe["preparation"].get("dose_roi")
        if roi:
            y0, y1, x0, x1 = roi
            for canvas, box in zip(self.frames.images, self.frames.dose_boxes):
                sy, sx = canvas.pixel_stride
                box.setRect(x0/sx, y0/sy, (x1-x0)/sx, (y1-y0)/sy)
                box.setVisible(canvas.image is not None)

    def refresh_power(self, channel):
        if self.dose_editor is not None:
            self.dose_editor.read_channels(self.window, self.source.files, channel)
        elif self.frames.section == "dose":
            self.frames.power_plot.clear()
            self.frames.power_plot.hide()
            self.frames.note.setText("Power tag changed. Preview to update the plot.")

    def _close_dose(self):
        if self.dose_editor is not None:
            editor, self.dose_editor = self.dose_editor, None
            editor.stop()
            editor.buttons.hide()
            editor.buttons.setParent(editor)
            self.stack.removeWidget(editor)
            editor.deleteLater()

    def edit_dose(self):
        from .dose_roi_dialog import DoseRoiEditor
        from .live_workspace import _Task

        w = self.window
        if self.dose_editor is not None or w._live_task is not None:
            return
        self.mode_buttons["check"].setChecked(True)
        index = self.frames.index.value()
        signature = w._roi_loading_signature(w._loading_options())
        current = w.session["display"].get("roi") if self._dose_roi_ready(w._loading_options()) else None
        self._input_key = self.signature, self._input_selection(), self.partial_path, w.processing_resources.ram

        def read(source, recipe, progress, cancel):
            return source.pre_dose_projection(index, progress, cancel)

        def show(source, recipe, preview):
            if w.stage != "Prepare" or self.tabs.currentIndex() != self.tab_index["dose"]:
                return
            editor = self.dose_editor = DoseRoiEditor(preview, current)
            self._editor_key = self.signature
            self.stack.addWidget(editor)
            self._dock_layout.addWidget(editor.buttons)
            editor.buttons.show()
            editor.read_channels(w, source.files, w.session["pipeline"].get("dose_channel", "auto"))

            def request(i):
                if editor.closed or editor._frame_task is not None:
                    return
                task = editor._frame_task = _Task(
                    lambda progress, cancel: source.pre_dose_projection(i, progress, cancel))
                editor.status.setText(f"Loading projection {i+1}…")
                editor.apply.setEnabled(False)
                task.signals.finished.connect(finished)
                w._load_pool.start(task)

            def finished(result, error):
                if editor.closed:
                    return
                editor._frame_task = None
                if error is not None:
                    editor.status.setText(str(error))
                    return
                latest = editor.frames.value()
                if result["index"] == latest or editor.frames.isSliderDown():
                    editor.show_projection(result)
                if latest != result["index"]:
                    request(latest)

            def finish(accept):
                if editor.closed:
                    return
                if accept:
                    roi = editor.roi()
                    w.session["display"]["roi"] = roi
                    w._dose_roi_frame = "processed"
                    w._dose_roi_loading = signature
                    self.frames.role.setCurrentIndex(self.frames.role.findData("projection"))
                    self.frames.index.setValue(editor._current["index"])
                    self.source = self.source_key = None
                    w.mark_dirty()
                    w.live_status.setText("Open-beam ROI set. Preview to compare dose correction.")
                self._close_dose()
                w._apply_live_state()

            editor.projectionRequested.connect(request)
            editor.accepted.connect(lambda: finish(True))
            editor.rejected.connect(lambda: finish(False))

        self._preview("Loading open-beam transmission…", read, show,
                      section="normalization_only", input_only=True)

    def _alignment_view(self, preview):
        index = self.window.alignment_projection.value()
        def read(source, recipe, progress, cancel):
            return source.alignment_view(index, preview, progress, cancel)

        def show(source, recipe, data):
            if self.tabs.currentIndex() == self.tab_index["alignment"]:
                self.alignment.show_pair(data, source.binning, index)

        self._preview("Checking alignment…" if preview else "Loading registration pair…",
                      read, show, section="white_alignment" if preview else "raw",
                      input_only=not preview)

    def _check_current(self):
        if self.mode_buttons["saved"].isChecked():
            self.set_view_mode("check")
        section = self.tabs.tabData(self.tabs.currentIndex())
        if section == "alignment":
            self._alignment_view(True)
            return
        target = self.stripes.run_button if section == "stripe" else self.frames.run
        if target.isEnabled():
            target.click()

    def advance_step(self):
        if self.step_next.isEnabled():
            if self.tabs.currentIndex() == self.tab_index["overview"]:
                self.tabs.setCurrentIndex(self.tab_index[self._overview_destination])
                return
            review = self.tabs.currentIndex() == self.tab_index["result"]
            self.tabs.setCurrentIndex(self.tab_index["attenuation"] if review else self._next_tab())

    def _step_recipe(self, section):
        w = self.window
        if section in ("merge", "raw") and w.white_alignment_check.isChecked():
            return w._recipe(preview_section="raw", snapshot_only=True)
        try:
            return w._recipe(snapshot_only=True)
        except ValueError as exc:
            if section in ("merge", "raw", "alignment", "normalization") and "open-beam ROI" in str(exc):
                return w._recipe(preview_section="normalization_only", snapshot_only=True)
            raise

    def _step_status(self, section, skipped, description, through):
        from .preparation_runs import compatible_preparation_branch

        w = self.window
        key = (
            section,
            through,
            skipped,
            self.signature,
            w.processing_resources.ram,
            id(self.ram_store),
            w.output_edit.text(),
            w.memory_spin.value(),
            w._dose_roi_loading,
            w._dose_roi_frame,
        )
        if key == self.step_state_key:
            return
        self.step_state_key = key
        self.step_complete = False
        self.step_path = self.input_stage = None
        try:
            recipe = self._step_recipe(section)
            required = [through]
            if through == "raw_filtered":
                required.append("references_filtered")
            upstream = self._INPUT_STAGES.get(section, ())
            path, saved = compatible_preparation_branch(
                recipe, [*required, *upstream], (self.partial_path, w._real_run_dir)
            )
            self.input_stage = next(((str(path), name) for name in upstream if name in saved), None)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.step_note.setText(str(exc))
            return
        if skipped:
            self.step_note.setText("Skipped in the applied recipe.")
            return
        if w.processing_resources.ram:
            self.step_note.setText(
                "Full-scan results stay in memory until you save from Attenuation. "
                "Use Disk cache to resume unfinished steps after reopening the project."
                if w.processing_resources.scope.currentText() == "Full scan" else
                "Subset trials stay in memory. Choose Full scan to continue to Geometry."
            )
            self.step_note.setToolTip("")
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
        self.input_timer.stop()
        from .prepare_stage_actions import process_prepare_stage

        w = self.window
        section = self.tabs.tabData(self.tabs.currentIndex())
        if w._live_task is not None or section not in _STEP_BOUNDARIES:
            return
        through, title, _ = self._boundary(section)
        # The merge and filter boundaries publish distinct checkpoints.
        through = {"merge": "merged"}.get(section, through)
        if through == "references_filtered":
            through = "references"
        try:
            recipe = self._step_recipe(section)
            resources = w.processing_resources
            resources.validate()
            if resources.ram:
                from .processing_resources import full_ram_stage, ram_stage
                previous = self.ram_store
                key, request = self._ram_key(section), resources.request()
                recipe["execution"].update(w._backend().local_resources(w._resources(), process_cap=True))
                def show_ram(value):
                    if key != self._ram_key(section):
                        w.live_status.setText("Trial settings changed. Run the selected scope again.")
                        return
                    self.source = self.source_key = None
                    self.ram_result = key, *value[:2]
                    if len(value) == 3:
                        self.ram_store = value[2]
                        self.ram_recipe = recipe
                    self.mode_buttons["saved"].setChecked(True)
                    w._apply_live_state()
                    w.live_status.setText("RAM processing complete · "+value[1])
                def process_ram(progress, cancel):
                    if request[0] == "Full scan":
                        return full_ram_stage(recipe, through, previous, progress, cancel)
                    return ram_stage(recipe, section, request, progress, cancel)

                w._start_operation("Processing in RAM…", process_ram,
                    show_ram, show_activity=False)
                return
        except (ValueError, OSError, KeyError, TypeError) as exc:
            w.live_status.setText(str(exc))
            return
        jobs = deepcopy(w.jobs)
        self.source = self.source_key = None

        def work(progress, cancel):
            return process_prepare_stage(
                recipe,
                "transmission" if through == "preprocessed" else through,
                progress=progress,
                cancel_event=cancel,
                jobs=jobs,
                is_terminal=w._job_terminal,
            )

        def done(result):
            self.partial_path = str(result["run_dir"])
            self.project_stage = None
            self.step_state_key = None
            self.storage_dir = self.storage_report = None
            w.live_status.setText(
                f"Saved {result['completed_stage']} checkpoint · {self.partial_path} · "
                "browse the saved projections, then Continue."
            )
            self.mode_buttons["saved"].setChecked(True)
            w._apply_live_state()
            w._rebuild_tree()
            w.mark_dirty()

        w._start_operation(title + "…", work, done, show_activity=False)

    def _preview(self, title, operation, display, *, section=None, input_only=False):
        from .preparation_runs import compatible_preparation_branch, matches_stage
        from .prepare_preview_inputs import PreparePreviewInputs

        w = self.window
        try:
            self.input_timer.stop()
            recipe = w._recipe(preview_section=section, snapshot_only=input_only)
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
        if section in ("merge", "raw", "locator", "white_alignment"):
            priorities = parents[1:]
        elif section == "normalization_only":
            priorities = parents
        elif section == "denoise":
            priorities = ("striped", "filtered", "normalized", *parents)
        elif section == "attenuation":
            priorities = ("preprocessed", "striped", "filtered", "normalized", *parents)
        elif section == "stripe":
            priorities = ("filtered", "normalized", *parents)
        else:
            priorities = ("normalized", *parents)
        try:
            branch, saved = compatible_preparation_branch(
                recipe, priorities, (self.partial_path, w._real_run_dir)
            )
            path = str(branch) if saved else None
            ram_checkpoint = None
            if w.processing_resources.ram and self.ram_store is not None:
                # Prefer the latest compatible input, breaking ties in favor of RAM.
                cached = {name for name in self.ram_store.stages
                          if matches_stage(self.ram_recipe, recipe, name)}
                if cached and tuple(k in cached for k in priorities) >= tuple(k in saved for k in priorities):
                    ram_checkpoint = self.ram_store, self.ram_recipe
                    path, saved = None, cached
        except (ValueError, OSError) as exc:
            w.live_status.setText(str(exc))
            return
        upstream = {
            key: value
            for key, value in recipe["preparation"].items()
            if key not in ("ring", "ring_method", "denoise", "denoise_params")
        }
        downsample = w.downsample_tomography.isChecked()
        key = (
            path,
            downsample,
            tuple(sorted(saved)),
            id(ram_checkpoint[0]) if ram_checkpoint else None,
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
                        ram_checkpoint=ram_checkpoint,
                        downsample=downsample,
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
            w.live_status.setText("Input ready" if input_only else
                f"Preview complete · {w._backend().local_memory_summary(w.memory_spin.value())}")

        w._start_operation(title, work, done, show_activity=False)

    def _prime_stripes(self):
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

    def _restore_preview_settings(self):
        w = self.window
        if w._live_task or len(self.frames.history) != 2:
            return
        _, settings, _, _ = self.frames.history[0]
        if self.frames.section == "merge":
            method, params = settings
            w.reference_combo.setCurrentText(method)
            self._parameters("reference_params", params)
        else:
            stage = "raw" if self.frames.section == "raw" else "normalized"
            controls = getattr(w, f"{stage}_filter_controls")
            for key, value in settings.items():
                control = controls[key]
                with QtCore.QSignalBlocker(control):
                    if isinstance(control, QtWidgets.QComboBox):
                        control.setCurrentText(value)
                    elif isinstance(control, QtWidgets.QCheckBox):
                        control.setChecked(value)
                    else:
                        control.setValue(value)
            w._filter_controls_changed()
        w._apply_live_state()
        w.live_status.setText("Previous settings restored. Preview to check the result.")

    def run_frame(self):
        section, index = self.tabs.tabData(self.tabs.currentIndex()), self.frames.index.value()
        if section == "denoise":
            self.run_denoise(index)
            return
        role = (
            self.frames.role.currentData()
            if section in ("merge", "raw", "normalization", "dose")
            else "projection"
        )
        if role == "white_alignment":
            section = "white_alignment"
        pixel = self.frames.pixel_row.value(), self.frames.pixel_col.value()
        full_dose = self.frames.full_dose.isChecked() and self.frames.dose_enabled
        row = self.frames.dose_row.value()

        channel = self.window.session["pipeline"].get("dose_channel", "auto")

        def compare(source, recipe, progress, cancel):
            options = {}
            if section == "merge" and role in ("white", "dark"):
                options["pixel_yx"] = tuple(
                    n // 2 if value < 0 else value for n, value in zip(source.frame_shape, pixel)
                )
            if section == "dose" and role == "sinogram":
                y0, y1, _, _ = recipe["preparation"]["dose_roi"]
                selected = (y0 + y1 - 1) // 2 if row < 0 else row
                result = source.dose_sinogram(selected, progress=progress, cancel_event=cancel)
            else:
                if section == "dose":
                    options["full_dose_trace"] = full_dose
                result = source.compare(
                    {"dose": "normalization", "normalization": "normalization_only"}.get(section, section),
                    index=index, role=role, progress=progress, cancel_event=cancel, **options,
                )
            if section == "dose" and result.get("trace"):
                from .dose_trend import projection_power

                paths = [source.files[i] for i in result["trace"]["projection_index"]]
                result["power"] = projection_power(paths, channel, cancel)
                result["channel"] = channel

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
            if section in ("merge", "raw", "normalized_outliers"):
                w = self.window
                if section == "merge":
                    settings = w.reference_combo.currentText(), deepcopy(w._method_settings().get("reference_params", {}))
                else:
                    stage = "raw" if section == "raw" else "normalized"
                    controls = getattr(w, f"{stage}_filter_controls")
                    settings = {k: (v.currentText() if isinstance(v, QtWidgets.QComboBox)
                                    else v.isChecked() if isinstance(v, QtWidgets.QCheckBox) else v.value())
                                for k, v in controls.items()}
                key = (section, role, index, source.crop, source.binning, source._fingerprint,
                       result["display_stride"])
                self.frames.remember_preview(key, settings, result, context)
            else:
                self.frames.show_result(result, context)
                if section == "dose":
                    self._show_dose_boxes(recipe)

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

        self._preview("Comparing stripe settings across all selected angles…", compare, show, section="stripe")
