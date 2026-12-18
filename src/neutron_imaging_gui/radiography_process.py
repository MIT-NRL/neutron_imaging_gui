"""Step-by-step radiography processing and saved reduction comparisons."""

from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from qtpy import QtCore, QtWidgets

from .comparison_display import ComparisonDisplay
from .processing import group_repeated_files
from .radiography_dose import DoseEditor
from .reconstruction_levels import ReconstructionLevelControls, ReconstructionLevels
from .view_navigation import LinkedImageViews
from .workspace_widgets import ImageCanvas


# Keep the saved "summary" key so existing workspaces reopen on the same tab.
_STEPS = {
    "summary": "Overview",
    "crop": "Crop",
    "merge": "Merge",
    "raw_filter": "Raw outliers",
    "alignment": "Align",
    "normalize": "Normalize",
    "dose": "Dose",
    "normalized_filter": "Transmission outliers",
    "denoise": "Denoise",
    "attenuation": "Attenuation",
}
_REFERENCE_STEPS = {"crop", "merge", "raw_filter"}
_ADVANCED_STEPS = {"merge", "raw_filter", "normalized_filter", "denoise", "summary"}
_TRANSMISSION_STEPS = {"alignment", "dose", "normalized_filter", "denoise", "attenuation"}
_PREVIEW_BUDGET = 64 * 1024**2


PRODUCTS = {
    "Final transmission": ("dimensionless", ("denoised_transmission", "transmission")),
    "Transmission before denoising": ("dimensionless", ("transmission",)),
    "Attenuation": ("dimensionless", ("attenuation",)),
    "Merged detector counts": ("counts", ("combined",)),
}


def read_variant_image(record, product):
    """Open one bounded-resolution image from a committed one-group reduction."""
    from neutron_imaging_tools.workflow import StageStore

    if "replay" in record:
        from .processing import replay_reduction

        result = replay_reduction(record["replay"])
        if len(result.products) != 1:
            raise ValueError("Expected one sample group for this variant.")
        sample = next(iter(result.products.values()))
        array = next((getattr(sample, key) for key in PRODUCTS[product][1]
                      if getattr(sample, key) is not None), None)
        if array is None:
            return None
        step = max(1, (max(array.shape) + 1199) // 1200)
        crop = result.config.crop
        origin = (crop[0], crop[2]) if crop else (0, 0)
        return (array[::step, ::step].copy(), (array.shape, origin, step),
                result.source_manifest["inputs"]["samples"])

    source = Path(record["checkpoint"])
    if not source.is_dir():
        raise ValueError(f"Variant {record['number']:02d} checkpoint is missing.")
    store = StageStore(source.parent)
    metadata = store.manifest(source.name)["metadata"]
    products = metadata.get("products", [])
    if metadata.get("schema") != "neutron-imaging-gui/reduction-v2" or len(products) != 1:
        raise ValueError("Expected a completed one-group radiography variant.")
    group = store.open_stage(source.name)
    _, quantities = PRODUCTS[product]
    prefix = products[0]["prefix"]
    key = next((f"{prefix}_{quantity}" for quantity in quantities if f"{prefix}_{quantity}" in group), None)
    if key is None:
        return None
    array = group[key]
    step = max(1, (max(array.shape) + 1199) // 1200)
    crop = metadata["config"].get("crop")
    origin = (crop[0], crop[2]) if crop else (0, 0)
    sources = metadata.get("source_manifest", {}).get("inputs", {}).get("samples", [])
    return (np.asarray(array[::step, ::step]), (array.shape, origin, step), sources)


def _preview_title(stage, preview):
    pipeline = (preview.settings or {}).get("pipeline", {})
    method = None
    if stage == "merge":
        method = pipeline.get("reference_method")
    elif stage in {"raw_filter", "normalized_filter"}:
        options = pipeline.get(stage)
        if options and options.get("enabled"):
            threshold = options["dif"]
            threshold = f"{options['threshold']:g}σ auto" if threshold == "auto" else f"{threshold:g}"
            method = f"{options['size']} px · {threshold}"
        elif options:
            method = "Off"
    elif stage == "denoise":
        method = pipeline.get("radiography_denoise", {}).get("method", "none")
        name = method.replace("_", " ")
        method = {"none": "Off", "nlm": "NLM", "tv": "TV"}.get(method)
        method = method or (name.upper() if name.startswith("bm3d") else name.title())
    return f"{preview.after_title} · {method}" if method else preview.after_title


@dataclass(frozen=True)
class _StagePreview:
    before: np.ndarray
    after: np.ndarray
    before_title: str
    after_title: str
    input_identity: str
    before_grid: tuple
    after_grid: tuple
    comparable: bool
    message: str
    settings: dict | None
    outlier_map: np.ndarray | None
    alignment_views: tuple | None
    input_only: bool = False
    registration: dict | None = None

    @classmethod
    def from_result(cls, result, settings):
        return cls(
            result.before, result.after, result.before_title, result.after_title,
            result.input_identity,
            (result.before_shape, result.before_origin, result.before_stride),
            (result.after_shape, result.after_origin, result.after_stride),
            result.comparable, result.message, settings, getattr(result, "outlier_map", None),
            getattr(result, "alignment_views", None), getattr(result, "input_only", False), getattr(result, "registration", None),
        )

    @property
    def nbytes(self):
        return (self.before.nbytes + self.after.nbytes
                + (self.outlier_map.nbytes if self.outlier_map is not None else 0)
                + sum(a.nbytes for a in self.alignment_views or () if a is not None))


class WhiteAlignmentControls(QtWidgets.QGroupBox):
    """Select detector defects on the unshifted white, stored in native Y, X pixels."""

    changed = QtCore.Signal()

    def __init__(self, *, tomography=False):
        super().__init__("White-field alignment")
        self.hide()
        self.points = []
        form = QtWidgets.QFormLayout(self)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        self.enabled_check = QtWidgets.QCheckBox("Align for each sample group")
        self.enabled_check.setToolTip("Shift the merged white field before normalization.")
        form.addRow(self.enabled_check)
        help_text = QtWidgets.QLabel(
            "Click a dark detector spot on the upper left white field. "
            "Check both transmissions below. Each group gets its own shift."
        )
        help_text.setWordWrap(True)
        if tomography:
            self.enabled_check.setText("Align white field before normalization")
            help_text.setText("Click detector spots on the white field or use the automatic grid. "
                              "One transform applies to the scan. Search sizes use unbinned pixels.")
        form.addRow(help_text)
        self.summary = QtWidgets.QLabel()
        self.summary.setWordWrap(True)
        form.addRow(self.summary)
        self.undo = QtWidgets.QPushButton("Remove last spot")
        self.undo.setToolTip("Remove the last detector point.")
        self.undo.clicked.connect(self._undo)
        form.addRow(self.undo)
        self.half = QtWidgets.QSpinBox()
        self.half.setRange(1, 4096)
        self.half.setSuffix(" px")
        self.half.setToolTip("Search this far around each spot in both axes.")
        form.addRow("Search half-width", self.half)
        self.sigma = QtWidgets.QDoubleSpinBox()
        self.sigma.setRange(0.1, 100)
        self.sigma.setSuffix(" px")
        self.sigma.setToolTip("Gaussian smoothing used only to locate defects.")
        form.addRow("Smoothing σ", self.sigma)
        self.subpixel = QtWidgets.QCheckBox("Subpixel refinement")
        self.subpixel.setToolTip("Refine each minimum between detector pixels.")
        form.addRow(self.subpixel)
        self.method = QtWidgets.QComboBox()
        self.method.addItem("Match local texture", "patch")
        self.method.addItem("Automatic grid", "grid")
        self.method.addItem("Darkest minimum", "minimum")
        if tomography:
            self.method.addItem("Legacy defect minimum", "defect_minimum")
        self.method.setToolTip("Automatic grid uses 49 patches instead of your picks.")
        form.addRow("Match", self.method)
        self.tilt = QtWidgets.QCheckBox("Correct in-plane tilt")
        self.tilt.setToolTip("Use two or more widely separated spots or the automatic grid.")
        form.addRow(self.tilt)
        self.restore({})
        self.method.currentIndexChanged.connect(self._changed)
        self.tilt.toggled.connect(self._changed)
        self.enabled_check.toggled.connect(self._changed)
        self.half.valueChanged.connect(self._changed)
        self.sigma.valueChanged.connect(self._changed)
        self.subpixel.toggled.connect(self._changed)

    def settings(self):
        return {"enabled": self.enabled_check.isChecked(), "points_yx": [list(p) for p in self.points],
                "half": self.half.value(), "smooth_sigma": self.sigma.value(),
                "subpixel": self.subpixel.isChecked(), "method": self.method.currentData(), "tilt": self.tilt.isChecked()}

    def restore(self, options):
        with QtCore.QSignalBlocker(self):
            self.method.setCurrentIndex(self.method.findData(options.get("method", "minimum" if options else "patch")))
            self.tilt.setChecked(options.get("tilt", False))
            self.points = [list(p) for p in options.get("points_yx", [])]
            self.enabled_check.setChecked(options.get("enabled", False))
            self.half.setValue(options.get("half", 32))
            self.sigma.setValue(options.get("smooth_sigma", 2.0))
            self.subpixel.setChecked(options.get("subpixel", True))
            self._changed()

    def add_point(self, y, x):
        if [y, x] not in self.points:
            self.points.append([y, x])
        with QtCore.QSignalBlocker(self.enabled_check):
            self.enabled_check.setChecked(True)
        self._changed()

    def _undo(self):
        if self.points:
            self.points.pop()
            if not self.points and self.method.currentData() != "grid":
                with QtCore.QSignalBlocker(self.enabled_check):
                    self.enabled_check.setChecked(False)
            self._changed()

    def _changed(self):
        self.undo.setEnabled(bool(self.points))
        self.summary.setText(
            f"{len(self.points)} selected · last Y, X = {tuple(self.points[-1])}"
            if self.points else "No spots selected"
        )
        self.summary.setToolTip("\n".join(f"Y {y}, X {x}" for y, x in self.points))
        self.changed.emit()


class RadiographyProcess:
    """Show one stage's controls, input and output without rerunning later stages."""

    def __init__(self, window):
        self.window = w = window
        self._groups = {}
        self._group_key = None
        self._references = ()
        self._history = OrderedDict()
        self.native = None
        self._visible_comparison = None
        self._busy = False
        self.completed = set()
        self.processed = {}
        self.tested = set()
        self._pending_sample = False
        self._align_preview = False
        self._dose_view = None

        self.page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(self.page)
        self.mode = QtWidgets.QComboBox()
        self.mode.setAccessibleName("Radiography processing mode")
        self.mode.addItems(["Step by step", "Configure all steps"])
        self.mode.setToolTip("Inspect each input before processing, or set up the entire recipe first.")
        self.timer = QtCore.QTimer(self.page)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._browse)
        self.mode.currentIndexChanged.connect(self._section_changed)
        self.tabs = QtWidgets.QTabBar()
        self.tabs.setAccessibleName("Radiography processing steps")
        self.tabs.setExpanding(False)
        self.tabs.setDrawBase(False)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setElideMode(QtCore.Qt.ElideNone)
        self.tabs.setStyleSheet("QTabBar::tab { padding: 5px 5px; }")
        for key, title in _STEPS.items():
            index = self.tabs.addTab("Outliers" if key == "normalized_filter" else title)
            self.tabs.setTabData(index, key)
            self.tabs.setTabToolTip(index, title)
        layout.addWidget(self.tabs)

        header = QtWidgets.QHBoxLayout()
        self.sample = QtWidgets.QComboBox()
        self.sample.setAccessibleName("Radiography sample group")
        self.sample.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.sample.setMinimumContentsLength(8)
        self.sample.currentTextChanged.connect(self._sample_changed)
        self.sample_label = QtWidgets.QLabel("Sample group")
        header.addWidget(self.sample_label)
        header.addWidget(self.sample, 1)
        self.source_label = QtWidgets.QLabel("Image source")
        self.source = QtWidgets.QComboBox()
        self.source.setAccessibleName("Radiography stage comparison image source")
        self.source.setToolTip("Inspect the sample or a reference exposure.")
        self.source.currentIndexChanged.connect(self._show_comparison)
        self.source.currentIndexChanged.connect(self._schedule)
        header.addWidget(self.source_label)
        header.addWidget(self.source)
        header.addWidget(self.mode)
        self.sample_header = header
        layout.addLayout(header)

        self.scrubber = QtWidgets.QWidget()
        scrub = QtWidgets.QHBoxLayout(self.scrubber)
        scrub.setContentsMargins(0, 0, 0, 0)
        self.position = QtWidgets.QLabel()
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setAccessibleName("Browse sample groups")
        self.slider.setToolTip("Scrub through the sample groups at this step.")
        self.slider.valueChanged.connect(self.sample.setCurrentIndex)
        scrub.addWidget(self.position)
        scrub.addWidget(self.slider, 1)
        self.previous_sample = QtWidgets.QPushButton("‹ Previous")
        self.next_sample = QtWidgets.QPushButton("Next ›")
        for widget, delta in ((self.previous_sample, -1), (self.next_sample, 1)):
            widget.setToolTip("Previous sample" if delta < 0 else "Next sample")
            widget.clicked.connect(lambda _, n=delta: self.slider.setValue(self.slider.value() + n))
            scrub.addWidget(widget)
        layout.addWidget(self.scrubber)
        self.body = QtWidgets.QStackedWidget()
        step = QtWidgets.QWidget()
        step_layout = QtWidgets.QVBoxLayout(step)
        step_layout.setContentsMargins(0, 0, 0, 0)
        actions = QtWidgets.QHBoxLayout()
        self.view_mode = QtWidgets.QComboBox()
        self.view_mode.setAccessibleName("Radiography stage comparison mode")
        self.view_mode.setToolTip("Compare with the input or the previous preview.")
        self.view_mode.addItem("Input and current output", "input")
        self.view_mode.addItem("Previous and current output", "previous")
        self.view_mode.currentIndexChanged.connect(self._show_comparison)
        actions.addWidget(self.view_mode)
        self.use_previous = QtWidgets.QPushButton("Use previous settings")
        self.use_previous.setToolTip("Restore only this step’s previous settings.")
        self.use_previous.clicked.connect(self._use_previous)
        actions.addWidget(self.use_previous)
        actions.addStretch()
        self.preview_step = QtWidgets.QPushButton("Preview step")
        self.preview_step.setProperty("primary", False)
        self.preview_step.setToolTip("Run through this step for the selected group or reference.")
        self.preview_step.clicked.connect(self._preview)
        self.process_step = QtWidgets.QPushButton("Process all", self.page)
        self.process_step.setProperty("primary", True)
        self.process_step.setToolTip("Process every sample and stay here to inspect the results.")
        self.process_step.clicked.connect(self._process_step)
        self.next_step = QtWidgets.QPushButton("Next step", self.page)
        self.next_step.clicked.connect(self._continue_settings)
        self.next_step.setToolTip("Open the next step in the current processing mode.")
        step_layout.addLayout(actions)
        self.display = ComparisonDisplay(editable=True)
        step_layout.addWidget(self.display)
        views = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.canvases = [ImageCanvas(title) for title in ("Input", "Output", "Output − input")]
        for canvas in self.canvases:
            views.addWidget(canvas)
        self.norm_row = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.norm_canvases = [ImageCanvas("Default transmission"), ImageCanvas("Aligned transmission")]
        for canvas in self.norm_canvases:
            self.norm_row.addWidget(canvas)
        self.norm_row.hide()
        self.canvases[0].roi.addScaleHandle((0, 0), (1, 1))
        self.crop_fields = []
        self.crop_row = QtWidgets.QWidget()
        bounds = QtWidgets.QHBoxLayout(self.crop_row)
        bounds.setContentsMargins(0, 0, 0, 0)
        for label in ("Y start", "Y end", "X start", "X end"):
            spin = QtWidgets.QSpinBox()
            spin.setAccessibleName(label)
            spin.setToolTip("Native detector pixels. End coordinates are excluded.")
            spin.valueChanged.connect(self._draw_crop)
            self.crop_fields.append(spin)
            bounds.addWidget(QtWidgets.QLabel(label))
            bounds.addWidget(spin)
        self.crop_row.hide()
        self.canvases[0].roi.sigRegionChangeFinished.connect(self._read_crop)
        self.dose = DoseEditor(self)
        step_layout.addWidget(self.dose.row)
        self.alignment = WhiteAlignmentControls()
        self.spots = pg.ScatterPlotItem(symbol="o", size=16, pen=pg.mkPen("#fdb64d", width=2), brush=None)
        self.matches = pg.ScatterPlotItem(symbol="o", size=17, brush=None, hoverable=True,
                                          tip=lambda x,y,data: data)
        self.matches.setZValue(25)
        self.canvases[1].view_box.addItem(self.matches, ignoreBounds=True)
        self.spots.setZValue(25)
        self.canvases[0].view_box.addItem(self.spots, ignoreBounds=True)
        self.canvases[0].plot.scene().sigMouseClicked.connect(self._pick_spot)
        self.alignment.changed.connect(self._show_spots)
        self.alignment.changed.connect(self._alignment_changed)
        self.links = LinkedImageViews()
        self._linked = False
        step_layout.addWidget(self.crop_row)
        self.preview_split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.preview_split.addWidget(views)
        self.preview_split.addWidget(self.dose.chart)
        self.preview_split.setCollapsible(0, False)
        self.preview_split.setCollapsible(1, False)
        self.preview_split.setStretchFactor(0, 1)
        self.preview_split.setStretchFactor(1, 0)
        step_layout.addWidget(self.preview_split, 1)
        step_layout.addWidget(self.norm_row, 1)
        from .analysis_panel import AnalysisPanel
        self.analysis = AnalysisPanel(self.canvases[:2], w)
        self.preview_split.addWidget(self.analysis)
        self.preview_split.setCollapsible(self.preview_split.indexOf(self.analysis), False)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        step_layout.addWidget(self.status)
        self.body.addWidget(step)

        summary = QtWidgets.QWidget()
        summary_layout = QtWidgets.QVBoxLayout(summary)
        summary_layout.setContentsMargins(0, 0, 0, 0)
        file_actions = QtWidgets.QHBoxLayout()
        self.scope = QtWidgets.QLabel()
        self.scope.setWordWrap(True)
        file_actions.addWidget(self.scope, 1)
        self.load_settings = QtWidgets.QPushButton("Load settings…")
        self.load_settings.setToolTip("Apply a radiography settings file to the selected TIFFs.")
        self.load_settings.clicked.connect(w.load_radiography_settings)
        self.save_settings = QtWidgets.QPushButton("Save settings…")
        self.save_settings.setToolTip("Save processing choices, crop and dose ROI as JSON.")
        self.save_settings.clicked.connect(w.save_radiography_settings)
        file_actions.addWidget(self.load_settings)
        file_actions.addWidget(self.save_settings)
        summary_layout.addLayout(file_actions)
        self.summary = QtWidgets.QTreeWidget()
        self.summary.setRootIsDecorated(False)
        self.summary.setHeaderLabels(("Step", "Current settings", ""))
        self.summary.setAlternatingRowColors(True)
        self.summary.setAccessibleName("Radiography processing overview")
        self.summary.header().setStretchLastSection(False)
        header = self.summary.header()
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        header.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeToContents)
        for index, (key, title) in enumerate(_STEPS.items()):
            if key == "summary":
                continue
            item = QtWidgets.QTreeWidgetItem(self.summary, (title, "", ""))
            item.setData(0, QtCore.Qt.UserRole, index)
            edit = QtWidgets.QPushButton("Open")
            edit.setMinimumWidth(76)
            edit.setStyleSheet("QPushButton { margin: 2px 4px; padding: 2px 6px; }")
            edit.setAccessibleName(f"Open {title}")
            edit.setToolTip(f"Open the {title} tab.")
            edit.clicked.connect(lambda _, i=index: self.tabs.setCurrentIndex(i))
            self.summary.setItemWidget(item, 2, edit)
        self.summary.itemActivated.connect(
            lambda item, _: self.tabs.setCurrentIndex(item.data(0, QtCore.Qt.UserRole))
        )
        summary_layout.addWidget(self.summary, 1)
        self.variant_group = QtWidgets.QGroupBox("Try all steps on one sample group")
        actions = QtWidgets.QHBoxLayout(self.variant_group)
        self.variant_actions = actions
        self.test = QtWidgets.QPushButton("Save variant…")
        self.test.setToolTip("Run this group and keep the result for comparison.")
        self.test.clicked.connect(w.test_radiography_settings)
        self.compare = QtWidgets.QPushButton("Compare variants…")
        self.compare.setToolTip("Compare results and reuse a variant’s settings.")
        self.compare.clicked.connect(lambda: w.compare_radiography_variants())
        actions.addWidget(self.test)
        actions.addWidget(self.compare)
        summary_layout.addWidget(self.variant_group)
        self.body.addWidget(summary)
        layout.addWidget(self.body, 1)

        self.tabs.currentChanged.connect(self._section_changed)
        for name, signal in (("reference_combo", "currentIndexChanged"), ("dose_check", "toggled")):
            widget = getattr(w, name, None)
            if widget is not None:
                getattr(widget, signal).connect(self.settings_changed)
        w.views.addWidget(self.page)
        self._configure_step()

    def open_step(self, stage):
        self.tabs.setCurrentIndex(tuple(_STEPS).index(stage))

    def _skipped(self, stage):
        w = self.window
        return {
            "crop": not w.radio_crop_check.isChecked(),
            "raw_filter": not w.raw_filter_check.isChecked(),
            "alignment": not self.alignment.enabled_check.isChecked(),
            "dose": not w.dose_check.isChecked(),
            "normalized_filter": not w.normalized_filter_check.isChecked(),
            "denoise": w.radiography_denoise_method.currentData() in (None, "none"),
        }.get(stage, False)

    def _last(self, stage):
        return stage == ("attenuation" if self.window._radio_normalizes() else "raw_filter")

    def _resolve_changes(self, stage):
        dialog = QtWidgets.QMessageBox(self.page)
        dialog.setWindowTitle("Unprocessed changes")
        dialog.setText(f"{_STEPS[stage]} settings changed after processing. How should we continue?")
        process = dialog.addButton("Reprocess first", QtWidgets.QMessageBox.AcceptRole)
        discard = dialog.addButton("Discard changes", QtWidgets.QMessageBox.DestructiveRole)
        cancel = dialog.addButton(QtWidgets.QMessageBox.Cancel)
        dialog.setDefaultButton(cancel)
        dialog.exec()
        if dialog.clickedButton() is process:
            self._process_step(continue_after=True)
        elif dialog.clickedButton() is discard:
            if self.window.use_radiography_step_settings(stage, self.processed[stage]):
                self.completed.add(stage)
                self._configure_step()
                return True
        return False

    def _continue_settings(self):
        self.timer.stop()
        stage = self.selected_stage()
        if self.mode.currentIndex() == 0 and stage in self.processed and stage not in self.completed:
            if not self._resolve_changes(stage):
                return
        if self.mode.currentIndex() == 0 and self._last(stage) and not self._unavailable_reason(stage):
            if stage in self.completed and self.window._live_result is not None:
                self.window.set_stage("Review", "Radiography")
                self.window.refresh_images()
                self.window._restore_roi_rectangle()
            else:
                self.window.run_radiography()
            return
        if stage == "crop" and self.mode.currentIndex() != 0 and not self.crop_row.isHidden():
            if not self.apply_crop(preview=False):
                return
        self.tabs.setCurrentIndex(self._next_index)

    def _process_step(self, *, continue_after=False):
        self.timer.stop()
        stage = self.selected_stage()
        if stage == "crop" and not self.crop_row.isHidden() and not self.apply_crop(preview=False):
            return
        if self._last(stage):
            self.window.run_radiography(inspect=not continue_after)
        else:
            self.window.preview_radiography_step(stage, self.comparison(), advance=True, continue_after=continue_after)

    def completed_all(self):
        self.timer.stop()
        self.completed = set(_STEPS) - {"summary"} if self.window._radio_normalizes() else set(_REFERENCE_STEPS)

        snapshot = self.window._radiography_settings_snapshot()
        self.processed = dict.fromkeys(self.completed, snapshot)

    def completed_through(self, stage):
        steps = tuple(_STEPS)
        done = steps[1:steps.index(stage) + 1]
        self.completed.update(done)
        self.processed.update(dict.fromkeys(done, self.window._radiography_settings_snapshot()))

    def invalidate(self, stage):
        stages = tuple(_STEPS)
        affected = set(stages[stages.index(stage):])
        self.completed.difference_update(affected)
        for downstream in affected - {stage}:
            self.processed.pop(downstream, None)
        self.tested = {key for key in self.tested if key[1] not in affected}
        if "dose" in affected:
            self.dose.trend = None
            self.dose.chart.data = None
            self.dose.chart.hide()
        for key in list(self._history):
            if key[0] in affected and key[0] != stage:
                del self._history[key]

    def settings_changed(self, *_):
        w = self.window
        if w._live_ready and not w._updating and w.mode == "Radiography" and w.stage == "Process":
            self.invalidate(self.selected_stage())
            self._configure_step()

    def _schedule(self, *_):
        self.timer.stop()
        self._align_preview = False
        stage = self.selected_stage()
        if stage == "summary":
            self._pending_sample = False
        elif self.mode.currentIndex() == 0 or stage in self.completed or stage in {"crop", "dose"}:
            self.timer.start(65 if self._pending_sample else 140)
        elif self._pending_sample:
            self._pending_sample = False
            self._show_comparison()

    def _alignment_changed(self):
        if self.selected_stage() == "alignment" and not self.window._updating:
            self.invalidate("alignment")
            self.matches.hide()
            self._configure_step()
            self._align_preview = True
            self.timer.start(200)

    def _browse(self):
        self.timer.stop()
        stage = self.selected_stage()
        if self._align_preview and stage == "alignment":
            self._align_preview = False
            self._preview()
            return
        if (self.window.stage != "Process" or self.window.mode != "Radiography"
                or stage == "summary" or not self.preview_step.isEnabled()):
            return
        group = self.sample.currentText()
        ready = stage in self.completed or (group, stage, self.comparison()) in self.tested
        # Only build the upstream input until the operator requests this operation.
        self.window.preview_radiography_step(stage, self.comparison(), input_only=not ready,
                                              browsing=self._pending_sample)

    def _preview(self):
        self.timer.stop()
        self._align_preview = False
        w = self.window
        if (w.mode == "Radiography" and w.stage == "Process" and not w.session["demo"]
                and self.selected_stage() != "summary" and self.preview_step.isEnabled()):
            if self.selected_stage() == "crop" and not self.crop_row.isHidden():
                if not self.apply_crop(preview=False):
                    return
            w.preview_radiography_step(self.selected_stage(), self.comparison())

    def _draw_crop(self, *_, sync=False):
        if self.crop_row.isHidden():
            return
        if self._pending_sample:
            return
        if not sync:
            self.invalidate("crop")
            self.next_step.setEnabled(self.mode.currentIndex() != 0)
        stride = self._history["crop", self.comparison()][-1].before_grid[2]
        y, bottom, x, right = [spin.value() for spin in self.crop_fields]
        roi = self.canvases[0].roi
        with QtCore.QSignalBlocker(roi):
            roi.setPos((x / stride, y / stride))
            roi.setSize((max(1, right - x) / stride, max(1, bottom - y) / stride))

    def _read_crop(self, *_):
        if self.crop_row.isHidden() or self._pending_sample:
            return
        self.invalidate("crop")
        self.next_step.setEnabled(self.mode.currentIndex() != 0)
        (h, w), _, stride = self._history["crop", self.comparison()][-1].before_grid
        roi = self.canvases[0].roi
        x, y = roi.pos()
        width, height = roi.size()
        values = (round(y * stride), min(h, round((y + height) * stride)),
                  round(x * stride), min(w, round((x + width) * stride)))
        for spin, value in zip(self.crop_fields, values):
            with QtCore.QSignalBlocker(spin):
                spin.setValue(value)

    def toggle_crop(self, enabled):
        """Keep the disabled rectangle out of all processing and portable settings."""
        w = self.window
        display = w.session["display"]
        current = w.session["pipeline"].get("radiography_crop")
        crop = None
        if enabled:
            crop = display.pop("radiography_crop_draft", None)
        else:
            draft = current
            if not self.crop_row.isHidden():
                y, bottom, x, right = [field.value() for field in self.crop_fields]
                if bottom > y and right > x:
                    height, width = self._history["crop", self.comparison()][-1].before_grid[0]
                    draft = None if (y, bottom, x, right) == (0, height, 0, width) else [y, bottom, x, right]
            if draft:
                display["radiography_crop_draft"] = draft
        self.invalidate("crop")
        self.view_mode.setCurrentIndex(0)
        w._set_detector_crop(crop, editing=enabled)
        self._configure_step()
        if current != crop:
            self.timer.stop()
            self.window.preview_radiography_step("crop", self.comparison())

    def apply_crop(self, *, reset=False, preview=True):
        if self._busy or self.selected_stage() != "crop":
            return
        records = self._history.get(("crop", self.comparison()))
        crop = None
        if not reset and self.window.radio_crop_check.isChecked():
            if not records or self.view_mode.currentData() != "input":
                self.view_mode.setCurrentIndex(0)
                self.timer.stop()
                self.window.preview_radiography_step("crop", self.comparison())
                return False
            crop = tuple(spin.value() for spin in self.crop_fields)
            if crop[0] >= crop[1] or crop[2] >= crop[3]:
                self.status.setText("Each crop end must be greater than its start.")
                return False
            (h, w), _, _ = records[-1].before_grid
            if crop == (0, h, 0, w):
                crop = None
        if tuple(self.window.session["pipeline"].get("radiography_crop") or ()) != tuple(crop or ()):
            self.invalidate("crop")
        self.window._set_detector_crop(crop, editing=not reset and self.window.radio_crop_check.isChecked())
        if preview:
            self.timer.stop()
            self.window.preview_radiography_step("crop", self.comparison())
        return True

    def _spot_grid(self):
        if self.selected_stage() != "alignment" or self.view_mode.currentData() != "input":
            return None
        records = self._history.get(("alignment", "sample"))
        if not records or self._unavailable_reason("alignment"):
            return None
        return records[-1].before_grid

    def _pick_spot(self, event):
        grid = self._spot_grid()
        if grid is None or self._busy or event.button() != QtCore.Qt.LeftButton or event.double():
            return
        canvas = self.canvases[0]
        if canvas.image is None or not canvas.view_box.sceneBoundingRect().contains(event.scenePos()):
            return
        point = canvas.view_box.mapSceneToView(event.scenePos())
        _, (y0, x0), stride = grid
        if 0 <= point.y() < canvas.image.shape[0] and 0 <= point.x() < canvas.image.shape[1]:
            if self.alignment.method.currentData() == "grid":
                self.alignment.method.setCurrentIndex(0)
            self.alignment.add_point(y0 + int(point.y()) * stride, x0 + int(point.x()) * stride)
            self.status.setText("Spot selected. Check both transmissions below. Each group gets its own shift.")

    def _show_spots(self):
        grid = self._spot_grid()
        self.spots.hide()
        self.matches.hide()
        if grid is not None:
            result = self._history["alignment", "sample"][-1].registration
            if result and "alignment" in self.completed.union({k[1] for k in self.tested}):
                stride = grid[2]
                matches = result["matches"]
                def positions(key):
                    return [(m[key][1]/stride+.5, m[key][0]/stride+.5) for m in matches]
                oy, ox = grid[1]
                tips = []
                for i, m in enumerate(matches, 1):
                    y,x = m["sample_yx"]
                    score = "" if m["score"] is None else f" · r {m['score']:.3f}"
                    tips.append(f"#{i} · X {x+ox:.2f}, Y {y+oy:.2f}{score} · residual {m['error_px']:.2f} px")
                self.matches.setData(pos=positions("sample_yx"), data=tips, pen=[
                    pg.mkPen("#30de91" if m["used"] else "#ff5060", width=2) for m in matches])
                self.matches.show()
                self.spots.setData(pos=positions("white_yx"))
                self.spots.show()
                return
        if grid is not None and self.alignment.points:
            _, (y0, x0), stride = grid
            self.spots.setData(pos=[((x - x0) / stride + .5, (y - y0) / stride + .5)
                                    for y, x in self.alignment.points])
            self.spots.show()

    def selected_stage(self):
        return self.tabs.tabData(self.tabs.currentIndex()) or "summary"

    def comparison(self):
        return self.source.currentData() or "sample"

    def selected_files(self):
        name = self.sample.currentText()
        return name, tuple(self._groups.get(name, ()))

    def _section_changed(self, _index):
        if self.window._live_ready and not self.window._updating:
            self.window.session["display"]["radiography_process_step"] = self.selected_stage()
            self.window.mark_dirty()
        self.sync_settings()
        self._schedule()
        if hasattr(self.window, "stage_docks"):
            self.window.stage_docks.sync_process_actions()

    def sync_settings(self):
        w = self.window
        if w.mode != "Radiography" or w.stage != "Process" or w.session["demo"]:
            self.alignment.hide()
            return
        step = w.session["display"].get("radiography_process_step", "summary")
        if step not in _STEPS:
            step = "summary"
        with QtCore.QSignalBlocker(self.tabs):
            self.tabs.setCurrentIndex(tuple(_STEPS).index(step))
        for widget, stages in (
            (w.radio_crop_group, {"crop"}),
            (w._radio_reference_group, {"summary", "merge"}),
            (w.raw_filter_group, {"raw_filter"}),
            (self.alignment, {"alignment"}),
            (w.radiography_dose_group, {"summary", "normalize", "dose"}),
            (w.normalized_filter_group, {"normalized_filter"}),
            (w.radiography_denoise_group, {"denoise"}),
            (w.radio_save_checkpoint, {"summary"}),
            (w.expert_toggle, _ADVANCED_STEPS),
        ):
            widget.setVisible(step in stages)
        w.processing_flow_note.hide()
        w.radiography_dose_group.setTitle("Dose correction" if step == "dose" else "Normalization")
        w.radio_output_combo.setVisible(step in {"summary", "normalize"})
        for widget in w._radio_dose_widgets:
            widget.setVisible(step == "dose")
        w.expert_group.setVisible(step in _ADVANCED_STEPS and w.expert_toggle.isChecked())
        self._configure_step()

    def sync_actions(self, *, ready, busy, real):
        w = self.window
        sources = w.session["sources"]
        mode = w.radio_grouping.currentData()
        key = (tuple(sources["projections"]), mode) if real else None
        if key != self._group_key:
            groups = group_repeated_files(key[0], combine_scans=mode == "name",
                                          merge_all=mode == "all") if real else {}
            self._group_key = key
        else:
            groups = self._groups
        quantity = "normalized transmission" if w._radio_normalizes() else "merged detector counts"
        w.radio_group_summary.setText(
            f"{len(groups)} sample group{'s' if len(groups) != 1 else ''} · {quantity}"
        )
        references = tuple((role, tuple(sources[role])) for role in ("white", "dark") if sources[role]) if real else ()
        if groups != self._groups or references != self._references:
            name = self.sample.currentText()
            self._groups, self._references = groups, references
            self.completed.clear()
            self.dose.trend = None
            w._radiography_step_state = None
            self.clear_stage_results()
            self._schedule()
            with QtCore.QSignalBlocker(self.sample):
                self.sample.clear()
                self.sample.addItems(groups)
                for index, (group, files) in enumerate(groups.items()):
                    self.sample.setItemData(index, f"{group} · {len(files)} TIFFs", QtCore.Qt.ToolTipRole)
                if name in groups:
                    self.sample.setCurrentText(name)
            self.sample.setToolTip(self.sample.currentData(QtCore.Qt.ToolTipRole) or "Choose a sample group.")
        self.load_settings.setEnabled(real and not busy)
        self.save_settings.setEnabled(real and not busy)
        self.summary.setEnabled(not busy)
        self._busy = busy
        self.mode.setEnabled(not busy)
        self.canvases[0].roi.setEnabled(not busy)
        self.crop_row.setEnabled(not busy)
        self.dose.row.setEnabled(not busy)
        self.slider.setEnabled(not busy)
        self.alignment.setEnabled(not busy and w._radio_normalizes())
        self.sample.setEnabled(bool(groups) and not busy)
        self.tabs.setEnabled(not busy)
        self.test.setEnabled(bool(groups) and ready and not busy)
        self.compare.setEnabled(bool(w.session.get("radiography_variants")) and not busy)
        self._configure_step()

    def _sample_changed(self, sample):
        if self.dose.grid is not None:
            self._dose_view = self.dose.grid, self.canvases[0].view_box.targetRect()
        self.sample.setToolTip(self.sample.currentData(QtCore.Qt.ToolTipRole) or "Choose a sample group.")
        self._pending_sample = self.selected_stage() != "summary"
        self._history.clear()
        if self._pending_sample:
            self.canvases[0].roi.setEnabled(False)
            self.dose.row.setEnabled(False)
        self._configure_step()
        self._schedule()

    def _configure_step(self):
        stage = self.selected_stage()
        summary = stage == "summary"
        self.body.setCurrentIndex(1 if summary else 0)
        self.sample_label.setVisible(not summary)
        self.scrubber.setVisible(not summary and self.sample.count() > 1 and self.comparison() == "sample")
        with QtCore.QSignalBlocker(self.slider):
            self.slider.setRange(0, max(0, self.sample.count()-1))
            self.slider.setValue(max(0, self.sample.currentIndex()))
        self.previous_sample.setEnabled(not self._busy and self.slider.value() > 0)
        self.next_sample.setEnabled(not self._busy and self.slider.value() < self.slider.maximum())
        self.position.setText(f"Group {self.sample.currentIndex()+1} / {self.sample.count()}")
        # One selector keeps the same group when switching between a preview and a variant.
        row = self.variant_actions if summary else self.sample_header
        if row.indexOf(self.sample) < 0:
            row.insertWidget(0 if summary else 1, self.sample, 1)
            self.sample.show()
        self.preview_step.setVisible(not summary)
        guided = self.mode.currentIndex() == 0
        counts_only = stage in _TRANSMISSION_STEPS | {"normalize"} and not self.window._radio_normalizes()
        skipped = not summary and (counts_only or self._skipped(stage))
        self.next_step.show()
        self.process_step.setVisible(not summary and guided and not skipped)
        if summary:
            self._next_index = tuple(_STEPS).index("crop")
            self.next_step.setText("Start at Crop ▸")
        else:
            self._next_index = (self.tabs.currentIndex() + 1) % len(_STEPS)
            last = self._last(stage)
            if last or counts_only:
                self._next_index = 0
            target = "Review" if last and guided else _STEPS[tuple(_STEPS)[self._next_index]]
            action = "Skip" if skipped else "Continue"
            self.next_step.setText(f"{action} · {target} ▸")
        source_visible = stage in _REFERENCE_STEPS and bool(self._references)
        self.source_label.setVisible(source_visible)
        self.source.setVisible(source_visible)
        roles = (("Sample", "sample"),) + tuple(
            (f"{role.capitalize()} reference", role) for role, _ in self._references if source_visible
        )
        if [self.source.itemData(index) for index in range(self.source.count())] != [r[1] for r in roles]:
            previous = self.comparison()
            with QtCore.QSignalBlocker(self.source):
                self.source.clear()
                for label, role in roles:
                    self.source.addItem(label, role)
                self.source.setCurrentIndex(max(0, self.source.findData(previous)))
        enabled = bool(self.selected_files()[1]) and not self._busy
        self.source.setEnabled(enabled)
        self.process_step.setText("Reprocess" if stage in self.processed else "Process all")
        self.next_step.setEnabled(enabled and (summary or not guided or skipped or stage in self.completed or stage in self.processed))
        unavailable = self._unavailable_reason(stage)
        self.preview_step.setEnabled(enabled and not unavailable)
        self.process_step.setEnabled(enabled and not unavailable)
        if summary:
            self._refresh_summary()
        elif not self._pending_sample:
            self._show_comparison()

    def clear_stage_results(self):
        self.timer.stop()
        self._pending_sample = False
        self.completed.clear()
        self.processed.clear()
        self.tested.clear()
        self.dose.trend = None
        self.dose.chart.data = None
        self.dose.close()
        self.crop_row.hide()
        self._history.clear()
        self.native = None
        self.analysis.set_pair()
        for canvas in self.canvases:
            canvas.pixel_blocks = None
        self._visible_comparison = None
        self.display.clear()
        self._set_linked(False)

    def stage_result(self, sample, stage, comparison, result, *, settings=None):
        if sample != self.selected_files()[0]:
            return
        key = stage, comparison
        self._pending_sample = False
        self.canvases[0].roi.setEnabled(not self._busy)
        self.dose.row.setEnabled(not self._busy)
        if not getattr(result, "input_only", False):
            self.tested.add((sample, stage, comparison))
        earlier = self._history.pop(key, ())
        if earlier and earlier[-1].input_only:
            earlier = earlier[:-1]
        # Repeating a preview should preserve the previous alternative.
        if (earlier and settings is not None and earlier[-1].settings == settings
                and earlier[-1].input_identity == result.input_identity):
            earlier = earlier[:-1]
        self.native = (key, getattr(result, "native_pair", None))
        self._history[key] = (*earlier[-1:], _StagePreview.from_result(result, settings))
        total_bytes = sum(preview.nbytes for records in self._history.values() for preview in records)
        while total_bytes > _PREVIEW_BUDGET and len(self._history) > 1:
            _, removed = self._history.popitem(last=False)
            total_bytes -= sum(preview.nbytes for preview in removed)
        self._visible_comparison = None
        self._configure_step()

    def _refresh_summary(self):
        w = self.window
        sources = w.session["sources"]
        counts = (len(sources["projections"]), len(self._groups), len(sources["white"]), len(sources["dark"]))
        self.scope.setText("  ·  ".join(
            f"{n} {name}{'s' if n != 1 else ''}" for n, name in
            zip(counts, ("exposure", "group", "white", "dark"))
        ))
        settings = {}
        if w._live_ready and hasattr(w, "_radiography_settings_snapshot"):
            try:
                snapshot = w._radiography_settings_snapshot()
                pipe = snapshot["pipeline"]
                crop = pipe.get("radiography_crop")
                normalize = w._radio_normalizes()
                dark = bool(w.session["sources"]["dark"])
                denoise = pipe["radiography_denoise"].get("method", "none")
                grouping = w.radio_grouping.currentText()
                roi = snapshot["dose_roi"]
                output = "White and dark fields" if dark else "White field only"
                if not normalize:
                    output = "Merged counts only"
                if pipe["radiography_output"].startswith("Auto"):
                    output += " · Auto"
                alignment = pipe["radiography_alignment"]
                noise = pipe["radiography_denoise"]
                params = pipe["advanced_settings"].get("denoise_params", {})
                sigma = params.get("sigma", noise.get("sigma", "auto"))
                strength = params.get("strength", noise.get("strength", 1))
                settings = {
                    "crop": (f"Y {crop[0]}–{crop[1]-1} · X {crop[2]}–{crop[3]-1}"
                             if crop else "Full detector"),
                    "merge": f"{pipe['reference_method']} · {grouping}",
                    "alignment": (f"{alignment.get('method','minimum')} · "
                                  f"{'rigid' if alignment.get('tilt') else 'shift'} · ±{alignment['half']} px · "
                                  f"σ {alignment['smooth_sigma']:g} px" if alignment["enabled"] else "Off"),
                    "normalize": output,
                    "dose": (f"X {roi[0]} · Y {roi[1]} · {roi[2]} × {roi[3]} px" if roi
                             else "Set open-beam ROI") if pipe["dose"] else "Off",
                    "denoise": (f"{w.radiography_denoise_method.currentText()} · σ {sigma} · ×{strength}"
                                if denoise != "none" else "Off"),
                    "attenuation": "−ln(transmission)",
                }
                if pipe["dose"] and pipe.get("radiography_dose_rois"):
                    settings["dose"] += f" · {len(pipe['radiography_dose_rois'])} group overrides"
                for name in ("raw_filter", "normalized_filter"):
                    options = pipe[name]
                    scope = "shared" if options["threshold_mode"] == "shared" else "per image"
                    threshold = (f"{options['threshold']:g}σ {scope}" if options["dif"] == "auto"
                                 else f"Δ {options['dif']:g}")
                    direction = "bright + dark" if options["symmetric"] else "bright"
                    settings[name] = (f"{options['size']} px · {threshold} · {direction} · {options['backend']}"
                                      if options["enabled"] else "Off")
            except ValueError:
                settings = dict.fromkeys(_STEPS, "Check expert settings")
        for index, stage in enumerate(tuple(_STEPS)[1:]):
            item = self.summary.topLevelItem(index)
            detail = settings.get(stage, "")
            if stage in _TRANSMISSION_STEPS and not w._radio_normalizes():
                detail = "Skipped for counts"
            elif self._unavailable_reason(stage) and w._radio_normalizes():
                detail = "White field required"
            item.setText(1, detail)
            item.setToolTip(1, detail)

    def _unavailable_reason(self, stage):
        normalize = self.window._radio_normalizes()
        if stage == "normalize" and not normalize:
            return "Merged counts selected. Choose transmission here or return to Overview."
        if stage in _TRANSMISSION_STEPS and not normalize:
            return "This step uses normalized transmission. Choose it in Normalize."
        if ((stage == "normalize" or stage in _TRANSMISSION_STEPS) and normalize
                and not self.window.session["sources"]["white"]):
            return "Add a white-field exposure in Dataset to normalize transmission."
        return ""

    def _set_linked(self, aligned):
        if aligned != self._linked:
            link = self.links.add if aligned else self.links.remove
            for canvas in self.canvases + self.norm_canvases:
                link(canvas)
            self._linked = aligned
            self.links.reset()

    def _show_comparison(self, *_args):
        key = self.selected_stage(), self.comparison()
        records = self._history.get(key, ())
        current = records[-1] if records else None
        prior = records[-2] if len(records) == 2 else None
        viewed = prior is not None and self.view_mode.currentData() == "previous"
        self.view_mode.model().item(1).setEnabled(prior is not None)
        if not prior and self.view_mode.currentIndex() != 0:
            with QtCore.QSignalBlocker(self.view_mode):
                self.view_mode.setCurrentIndex(0)
        same_input = prior is not None and prior.input_identity == current.input_identity
        unavailable = self._unavailable_reason(key[0])
        self.view_mode.setEnabled(not unavailable)
        self.use_previous.setVisible(viewed and not unavailable)
        self.use_previous.setEnabled(bool(viewed and same_input and prior.settings is not None and not self._busy))
        cropping = key[0] == "crop" and self.window.radio_crop_check.isChecked()
        display_key = (key, id(current), id(prior), viewed, unavailable, cropping)
        if display_key == self._visible_comparison:
            return
        self._visible_comparison = display_key
        self.analysis.set_pair()
        for canvas in self.canvases:
            canvas.pixel_blocks = None
        self._show_spots()
        self.canvases[1].setVisible(not current or viewed or not current.input_only)
        if key[0] != "dose":
            self._dose_view = None
        self.scrubber.setVisible(key[0] != "summary" and self.sample.count() > 1 and key[1] == "sample")
        if key[0] != "dose" or viewed or current is None or unavailable:
            self.dose.close()
            self.canvases[0].set_roi_visible(False)
        self.crop_row.hide()
        self.norm_row.hide()
        for canvas in self.norm_canvases:
            canvas.set_image(None)
        if current is None or unavailable:
            self._set_linked(False)
            self.display.clear()
            self.display.hide()
            self.canvases[2].hide()
            titles = {
                "crop": ("Full detector", "Cropped detector"),
                "merge": ("First exposure", "Merged counts"),
                "raw_filter": ("Merged counts", "Filtered counts"),
                "alignment": ("White field", "Sample counts"),
                "normalize": ("Sample counts", "Transmission"),
                "dose": ("Before dose correction", "Corrected transmission"),
                "normalized_filter": ("Transmission", "Filtered transmission"),
                "denoise": ("Transmission", "Denoised transmission"),
                "attenuation": ("Transmission", "Attenuation"),
            }
            for canvas, title in zip(self.canvases, titles.get(key[0], ())):
                canvas.set_image(None, title=title)
            prompt = ("Loading preview…" if self.timer.isActive() else
                      "Preview this step to compare its input and output.")
            self.status.setText(unavailable or prompt)
            return
        if not viewed and current.alignment_views is not None:
            sample, default, shifted = current.alignment_views
            self._set_linked(True)
            self.norm_row.show()
            with self.links.updating_images():
                for canvas in self.canvases[:2]:
                    canvas.set_display()
                self.canvases[0].set_image(current.before, title="White field · click a spot")
                self.canvases[1].set_image(sample, title="Sample counts")
                self.display.set_images(
                    [*self.norm_canvases, self.canvases[2]], default,
                    default if shifted is None else shifted, None,
                    titles=("Default transmission", "Aligned transmission", ""),
                    comparable=False, shared_scale=True,
                )
                if shifted is None:
                    self.norm_canvases[1].set_image(None, title="Select a spot to align")
            self.display.show()
            self.status.setText(current.message)
            return
        if viewed:
            left, right = prior.after, current.after
            titles = (f"Previous · {_preview_title(key[0], prior)}",
                      f"Current · {_preview_title(key[0], current)}", "Current − previous")
            aligned = prior.after_grid == current.after_grid
            comparable = aligned and same_input
        else:
            left, right = current.before, current.after
            titles = (current.before_title, _preview_title(key[0], current), "Output − input")
            aligned = current.before_grid == current.after_grid
            comparable = aligned and current.comparable and key[0] not in {"crop", "dose"}
            if left is right:
                comparable = False
        self._set_linked(aligned)
        with np.errstate(invalid="ignore", over="ignore"):
            flags = None if viewed else current.outlier_map
            difference = right - left if comparable and flags is None else None
        with self.links.updating_images():
            self.display.set_images(self.canvases, left, right, difference,
                                    titles=titles, comparable=comparable, outlier_map=flags,
                                    shared_scale=not viewed and key[0] in {"crop", "dose"})
        pair = self.native[1] if self.native and self.native[0] == key and not viewed else None
        if pair and aligned and key[0] != "crop":
            group, files = self.selected_files()
            _, origin, stride = current.before_grid
            batch = []
            if key[1] == "sample" and key[0] in self.completed:
                cache = self.window._stage_cache()
                for name in self._groups:
                    item = cache.get((name, "sample", key[0]))
                    batch.append((name, item.array if item else None))
            self.analysis.set_pair(pair[:1] if current.input_only else pair, stride=(stride,stride),
                                   origin=origin, group=group, context=f"{group} · {key[0]} · {key[1]}",
                                   files=files if key == ("merge", "sample") else None, batch=batch,
                                   navigate=self.sample.setCurrentIndex)
        if flags is not None and pair:
            from .image_analysis import PixelBlocks
            _, origin, stride = current.before_grid
            blocks = PixelBlocks(pair, stride, origin)
            for canvas in self.canvases:
                canvas.pixel_blocks = blocks
            if stride > 1:
                self.canvases[2].title_label.setText(f"Replacement blocks · {stride} × {stride} · click to inspect")
        self.display.show()
        if not viewed and (current.input_only or (left is right and key[0] not in {"crop", "merge"})):
            self.canvases[1].hide()
        if key[0] == "dose" and not viewed:
            self.dose.show(current.before_grid)
            if self._dose_view is not None:
                grid, rect = self._dose_view
                if grid == current.before_grid:
                    self.canvases[0].view_box.setRange(rect, padding=0)
                self._dose_view = None
        if key[0] == "crop" and not viewed and not cropping:
            self.canvases[1].hide()
            self.status.setText("Crop disabled · all images use the full detector.")
            return
        if cropping and not viewed:
            canvas = self.canvases[0]
            canvas.set_roi_visible(True)
            (h, w), (y, x), _ = current.after_grid
            height, width = current.before_grid[0]
            for i, (field, value, limit) in enumerate(zip(
                    self.crop_fields, (y, y+h, x, x+w), (height, height, width, width))):
                with QtCore.QSignalBlocker(field):
                    field.setRange(i % 2, limit - 1 + i % 2)
                    field.setValue(value)
            self.crop_row.show()
            self._draw_crop(sync=True)
        status = "Preview"
        left_stride = (prior.after_grid if viewed else current.before_grid)[2]
        right_stride = current.after_grid[2]
        if max(left_stride, right_stride) > 1:
            status += f" · Downsampled (left ×{left_stride}, right ×{right_stride})"
        if cropping and not viewed and current.before_grid == current.after_grid:
            self.status.setText("Adjust the rectangle, then apply it or continue to Merge.")
            return
        details = current.message or ("Computed −ln(T) from final transmission." if key[0] == "attenuation" else "")
        if details:
            status += f" · {details}"
        if viewed and not comparable:
            status += " · A signed difference requires the same upstream input and detector grid."
        self.status.setText(status)

    def dose_edited(self):
        self.timer.stop()
        self.invalidate("dose")
        key = ("dose", "sample")
        records = self._history.get(key)
        if records:
            item = records[-1]
            self._history[key] = (replace(item, after=item.before, after_grid=item.before_grid,
                                           input_only=True, message="ROI changed · preview or process all."),)
            self._visible_comparison = None
        self.canvases[1].hide()
        self.status.setText("ROI changed · Preview step for this sample or Process all for the trend.")
        self.next_step.setEnabled(self.mode.currentIndex() != 0 or self._skipped("dose"))
        self.window.stage_docks.sync_process_actions()

    def _use_previous(self):
        records = self._history.get((self.selected_stage(), self.comparison()), ())
        if len(records) == 2 and records[0].input_identity == records[1].input_identity:
            settings = records[0].settings
            if settings is not None:
                self.window.use_radiography_step_settings(self.selected_stage(), settings)
                self.status.setText("Previous settings restored. Preview this step to update the output.")


class _ImageLoadSignals(QtCore.QObject):
    loaded = QtCore.Signal(object, object)


class _ImageLoad(QtCore.QRunnable):
    def __init__(self, records, product):
        super().__init__()
        self.records = records
        self.product = product
        self.signals = _ImageLoadSignals()

    def run(self):
        try:
            panels = [read_variant_image(record, self.product) if record else None for record in self.records]
        except (ValueError, OSError, KeyError, RuntimeError, TypeError, MemoryError) as exc:
            self.signals.loaded.emit(None, str(exc))
        else:
            self.signals.loaded.emit(panels, None)


class RadiographyComparisons(QtWidgets.QDialog):
    def __init__(self, records, focused=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Radiography processing variants")
        self.resize(1150, 690)
        self._task = None
        self._pending = False
        self._closing = False
        self.chosen = None
        self._displayed_request = None
        self._linked_grid = None
        layout = QtWidgets.QVBoxLayout(self)
        fields = QtWidgets.QHBoxLayout()
        layout.addLayout(fields)
        self.variants = []
        for caption in ("Left variant", "Right variant"):
            selector = QtWidgets.QComboBox()
            selector.setAccessibleName(caption)
            selector.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            selector.setMinimumContentsLength(15)
            selector.addItem("Choose variant")
            for record in records:
                selector.addItem(f"Variant {record['number']:02d} · {record['sample']} · {record['summary']}", record)
                selector.setItemData(selector.count() - 1, record["summary"], QtCore.Qt.ToolTipRole)
            fields.addWidget(selector, 1)
            self.variants.append(selector)
        initial = next((i for i, row in enumerate(records, 1) if row["number"] == focused), len(records))
        initial_sample = records[initial - 1]["sample"]
        second = next((i for i in range(len(records), 0, -1)
                       if i != initial and records[i - 1]["sample"] == initial_sample), 0)
        self.variants[0].setCurrentIndex(second or initial)
        self.variants[1].setCurrentIndex(initial if second else 0)
        self.product = QtWidgets.QComboBox()
        self.product.setAccessibleName("Compared radiography product")
        self.product.addItems(PRODUCTS)
        if not records[initial - 1]["normalize"]:
            self.product.setCurrentText("Merged detector counts")
        fields.addWidget(self.product)

        self.levels = ReconstructionLevels()
        self.links = LinkedImageViews()
        layout.addWidget(ReconstructionLevelControls(self.levels, self._fit))
        self.levels.changed.connect(self._apply_display)
        images = QtWidgets.QHBoxLayout()
        self.canvases = [ImageCanvas(title) for title in ("Left variant", "Right variant", "Right − left")]
        for canvas in self.canvases:
            images.addWidget(canvas, 1)
        layout.addLayout(images, 1)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        actions = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        self.use = []
        for i, side in enumerate(("left", "right")):
            action = actions.addButton(f"Use {side} settings", QtWidgets.QDialogButtonBox.ActionRole)
            action.clicked.connect(lambda _checked=False, index=i: self._choose(index))
            self.use.append(action)
        actions.rejected.connect(self.reject)
        layout.addWidget(actions)
        for box in (*self.variants, self.product):
            box.currentIndexChanged.connect(self._load)
        self._load()

    def _fit(self):
        for canvas in self.canvases:
            canvas.fit()

    def _apply_display(self):
        for canvas in self.canvases[:2]:
            self.levels.apply(canvas)

    def _choose(self, index):
        self.chosen = self.variants[index].currentData()
        self.accept()

    def _load(self, *_args):
        if self._closing:
            return
        for action in self.use:
            action.setEnabled(False)
        if self._task is not None:
            self._pending = True
            return
        records = [box.currentData() for box in self.variants]
        self._displayed_request = records, self.product.currentText()
        self.status.setText("Reading selected variants…")
        self._task = _ImageLoad(*self._displayed_request)
        self._task.signals.loaded.connect(self._loaded)
        QtCore.QThreadPool.globalInstance().start(self._task)

    def _loaded(self, result, error):
        self._task = None
        if self._closing:
            return
        if self._pending:
            self._pending = False
            self._load()
            return
        records, product = self._displayed_request
        panels = result or (None, None)
        for action, panel in zip(self.use, panels):
            action.setEnabled(panel is not None)
        aligned = all(panels) and panels[0][1] == panels[1][1]
        comparable = aligned and panels[0][2] == panels[1][2]
        grid = panels[0][1] if aligned else None
        if grid != self._linked_grid:
            if self._linked_grid is None or grid is None:
                link = self.links.add if grid is not None else self.links.remove
                for canvas in self.canvases:
                    link(canvas)
            self._linked_grid = grid
            self.links.reset()
        arrays = [panel[0] if panel else None for panel in panels]
        with self.links.updating_images():
            for canvas, record, array in zip(self.canvases[:2], records, arrays):
                title = f"Variant {record['number']:02d} · {record['sample']}" if record else "Choose a variant"
                canvas.set_image(array, title=title)
            difference = None
            if comparable:
                with np.errstate(invalid="ignore", over="ignore"):
                    difference = arrays[1] - arrays[0]
            delta = self.canvases[2]
            delta.set_image(difference, title="Right − left")
            delta.setVisible(comparable)
            if difference is not None:
                finite = difference[np.isfinite(difference)]
                span = float(np.percentile(np.abs(finite), 99)) if finite.size else 0.0
                span = span or (float(np.max(np.abs(finite))) if finite.size else 0.0) or 1.0
                delta.set_display(colormap="coolwarm", levels=(-span, span))
        self.levels.set_images(arrays)
        units = PRODUCTS[product][0]
        status = (f"{product} · {units}" if comparable else
                  "Difference needs the same sample exposures, detector crop and product."
                  if all(panels) else "Choose another variant or an available product to compare.")
        self.status.setText(error or status)

    def done(self, result):
        self._closing = True
        super().done(result)
