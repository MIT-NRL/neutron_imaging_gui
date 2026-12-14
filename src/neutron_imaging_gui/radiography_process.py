"""Step-by-step radiography processing and saved reduction comparisons."""

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from qtpy import QtCore, QtWidgets

from .comparison_display import ComparisonDisplay
from .processing import group_repeated_files
from .reconstruction_levels import ReconstructionLevelControls, ReconstructionLevels
from .view_navigation import LinkedImageViews
from .workspace_widgets import ImageCanvas


_STEPS = {
    "crop": "Crop",
    "merge": "Merge",
    "raw_filter": "Raw outliers",
    "normalize": "Normalize",
    "dose": "Dose",
    "normalized_filter": "Transmission outliers",
    "denoise": "Denoise",
    "attenuation": "Attenuation",
    "summary": "Summary",
}
_REFERENCE_STEPS = {"crop", "merge", "raw_filter"}
_ADVANCED_STEPS = {"merge", "raw_filter", "normalized_filter", "denoise", "summary"}
_TRANSMISSION_STEPS = {"dose", "normalized_filter", "denoise", "attenuation"}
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
    saved: bool
    outlier_map: np.ndarray | None

    @classmethod
    def from_result(cls, result, settings, saved):
        return cls(
            result.before, result.after, result.before_title, result.after_title,
            result.input_identity,
            (result.before_shape, result.before_origin, result.before_stride),
            (result.after_shape, result.after_origin, result.after_stride),
            result.comparable, result.message, settings, saved, getattr(result, "outlier_map", None),
        )

    @property
    def nbytes(self):
        return (self.before.nbytes + self.after.nbytes
                + (self.outlier_map.nbytes if self.outlier_map is not None else 0))


class RadiographyProcess:
    """Show one stage's controls, input and output without rerunning later stages."""

    def __init__(self, window):
        self.window = w = window
        self._groups = {}
        self._references = ()
        self._history = OrderedDict()
        self._step_status = {}
        self._visible_comparison = None
        self._busy = False

        self.page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(self.page)
        self.tabs = QtWidgets.QTabBar()
        self.tabs.setAccessibleName("Radiography processing steps")
        self.tabs.setExpanding(False)
        self.tabs.setDrawBase(False)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setElideMode(QtCore.Qt.ElideRight)
        self.tabs.setStyleSheet("QTabBar::tab { padding: 5px 7px; }")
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
        header.addWidget(QtWidgets.QLabel("Sample group"))
        header.addWidget(self.sample, 1)
        self.source_label = QtWidgets.QLabel("Image source")
        self.source = QtWidgets.QComboBox()
        self.source.setAccessibleName("Radiography stage comparison image source")
        self.source.setToolTip("Inspect the sample or a reference exposure.")
        self.source.currentIndexChanged.connect(self._show_comparison)
        header.addWidget(self.source_label)
        header.addWidget(self.source)
        layout.addLayout(header)

        self.body = QtWidgets.QStackedWidget()
        step = QtWidgets.QWidget()
        step_layout = QtWidgets.QVBoxLayout(step)
        step_layout.setContentsMargins(0, 0, 0, 0)
        actions = QtWidgets.QHBoxLayout()
        self.view_mode = QtWidgets.QComboBox()
        self.view_mode.setAccessibleName("Radiography stage comparison mode")
        self.view_mode.setToolTip("Compare with the input or the preceding test.")
        self.view_mode.addItem("Input and current output", "input")
        self.view_mode.addItem("Previous and current output", "previous")
        self.view_mode.currentIndexChanged.connect(self._show_comparison)
        actions.addWidget(self.view_mode)
        self.use_previous = QtWidgets.QPushButton("Use previous settings")
        self.use_previous.setToolTip("Restore only this step’s previous settings.")
        self.use_previous.clicked.connect(self._use_previous)
        actions.addWidget(self.use_previous)
        actions.addStretch()
        self.test_step = QtWidgets.QPushButton("Test step")
        self.test_step.setToolTip("Preview this step for one sample group.")
        self.test_step.clicked.connect(lambda: w.test_radiography_step(self.selected_stage(), self.comparison()))
        self.process_step = QtWidgets.QPushButton("Process step")
        self.process_step.setProperty("primary", True)
        self.process_step.setToolTip("Apply this step to the selected group in memory.")
        self.process_step.clicked.connect(lambda: w.process_radiography_step(self.selected_stage(), self.comparison()))
        self.next_step = QtWidgets.QPushButton("Next step", self.page)
        self.next_step.clicked.connect(lambda: self.tabs.setCurrentIndex(self._next_index))
        self.next_step.setToolTip("Open the next step without running it.")
        self.step_actions = QtWidgets.QWidget(self.page)
        buttons = QtWidgets.QHBoxLayout(self.step_actions)
        buttons.setContentsMargins(0, 0, 0, 0)
        for action in (self.test_step, self.process_step):
            buttons.addWidget(action, 1)
        step_layout.addLayout(actions)
        self.display = ComparisonDisplay()
        step_layout.addWidget(self.display)
        views = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.canvases = [ImageCanvas(title) for title in ("Input", "Output", "Output − input")]
        for canvas in self.canvases:
            views.addWidget(canvas)
        self.links = LinkedImageViews()
        self._linked = False
        step_layout.addWidget(views, 1)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        step_layout.addWidget(self.status)
        self.body.addWidget(step)

        summary = QtWidgets.QWidget()
        summary_layout = QtWidgets.QVBoxLayout(summary)
        summary_layout.setContentsMargins(0, 0, 0, 0)
        self.summary = QtWidgets.QTreeWidget()
        self.summary.setRootIsDecorated(False)
        self.summary.setHeaderLabels(("Step", "Last check", "Current settings"))
        self.summary.setAlternatingRowColors(True)
        self.summary.setToolTip("Double-click a step to edit its settings.")
        self.summary.setAccessibleName("Radiography processing step summary")
        for key, title in _STEPS.items():
            if key != "summary":
                self.summary.addTopLevelItem(QtWidgets.QTreeWidgetItem((title, "")))
        self.summary.header().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        self.summary.header().setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        self.summary.itemDoubleClicked.connect(
            lambda item, _column: self.tabs.setCurrentIndex(self.summary.indexOfTopLevelItem(item))
        )
        summary_layout.addWidget(self.summary, 1)
        actions = QtWidgets.QHBoxLayout()
        self.test = QtWidgets.QPushButton("Test current settings")
        self.test.setToolTip("Test all steps on one group and save the settings.")
        self.test.clicked.connect(w.test_radiography_settings)
        self.compare = QtWidgets.QPushButton("Compare saved variants…")
        self.compare.setToolTip("Compare two tested variants on the same detector grid.")
        self.compare.clicked.connect(lambda: w.compare_radiography_variants())
        self.summary_actions = QtWidgets.QWidget(self.page)
        self.summary_actions.setLayout(actions)
        actions.setContentsMargins(0, 0, 0, 0)
        actions.addWidget(self.test, 1)
        actions.addWidget(self.compare, 1)
        self.body.addWidget(summary)
        layout.addWidget(self.body, 1)

        self.tabs.currentChanged.connect(self._section_changed)
        w.views.addWidget(self.page)
        self._configure_step()

    def selected_stage(self):
        return self.tabs.tabData(self.tabs.currentIndex()) or "crop"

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
        if hasattr(self.window, "stage_docks"):
            self.window.stage_docks.sync_process_actions()

    def sync_settings(self):
        w = self.window
        if w.mode != "Radiography" or w.stage != "Process" or w.session["demo"]:
            return
        step = w.session["display"].get("radiography_process_step", "crop")
        if step not in _STEPS:
            step = "crop"
        with QtCore.QSignalBlocker(self.tabs):
            self.tabs.setCurrentIndex(tuple(_STEPS).index(step))
        for widget, stages in (
            (w.radio_crop_group, {"crop"}),
            (w._radio_reference_group, {"merge"}),
            (w.raw_filter_group, {"raw_filter"}),
            (w.radiography_dose_group, {"normalize", "dose"}),
            (w.normalized_filter_group, {"normalized_filter"}),
            (w.radiography_denoise_group, {"denoise"}),
            (w.processing_flow_note, {"summary"}),
            (w.radio_save_checkpoint, {"summary"}),
            (w.expert_toggle, _ADVANCED_STEPS),
        ):
            widget.setVisible(step in stages)
        w.radiography_dose_group.setTitle("Normalization" if step == "normalize" else "Dose correction")
        w.radio_output_combo.setVisible(step == "normalize")
        for widget in w._radio_dose_widgets:
            widget.setVisible(step == "dose")
        w.expert_group.setVisible(step in _ADVANCED_STEPS and w.expert_toggle.isChecked())
        self._configure_step()

    def sync_actions(self, *, ready, busy, real):
        w = self.window
        sources = w.session["sources"]
        groups = group_repeated_files(sources["projections"],
                                      merge_all=w.radio_merge_all.isChecked()) if real else {}
        references = tuple((role, tuple(sources[role])) for role in ("white", "dark") if sources[role]) if real else ()
        if groups != self._groups or references != self._references:
            name = self.sample.currentText()
            self._groups, self._references = groups, references
            self.clear_stage_results()
            with QtCore.QSignalBlocker(self.sample):
                self.sample.clear()
                self.sample.addItems(groups)
                if name in groups:
                    self.sample.setCurrentText(name)
        self._busy = busy
        self.sample.setEnabled(bool(groups) and not busy)
        self.tabs.setEnabled(not busy)
        self.test.setEnabled(bool(groups) and ready and not busy)
        self.compare.setEnabled(bool(w.session.get("radiography_variants")) and not busy)
        self._configure_step()

    def _sample_changed(self, sample):
        self.sample.setToolTip(sample or "Choose a sample group.")
        self.clear_stage_results()
        self._configure_step()

    def _configure_step(self):
        stage = self.selected_stage()
        summary = stage == "summary"
        self.body.setCurrentIndex(1 if summary else 0)
        self.step_actions.setVisible(not summary)
        self.summary_actions.setVisible(summary)
        self.next_step.setVisible(not summary)
        if not summary:
            following = tuple(_STEPS)[self.tabs.currentIndex() + 1]
            if stage == "normalize" and not self.window._radio_normalizes():
                following = "summary"
            self.next_step.setText(f"Continue · {_STEPS[following]} ▸")
            self._next_index = tuple(_STEPS).index(following)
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
        self.next_step.setEnabled(enabled)
        unavailable = self._unavailable_reason(stage)
        for action in (self.test_step, self.process_step):
            action.setEnabled(enabled and not unavailable)
        if summary:
            self._refresh_summary()
        else:
            self._show_comparison()

    def clear_stage_results(self):
        self._history.clear()
        self._step_status.clear()
        self._visible_comparison = None
        self.display.clear()
        self._set_linked(False)

    def stage_result(self, sample, stage, comparison, result, *, saved=False, settings=None):
        if sample != self.selected_files()[0]:
            return
        key = stage, comparison
        earlier = self._history.pop(key, ())
        # Processing an already-tested configuration accepts that candidate.
        # Keep the older alternative in the comparison rather than duplicating the test.
        if (earlier and settings is not None and earlier[-1].settings == settings
                and earlier[-1].input_identity == result.input_identity):
            saved = saved or earlier[-1].saved
            earlier = earlier[:-1]
        self._history[key] = (*earlier[-1:], _StagePreview.from_result(result, settings, saved))
        self._step_status[stage] = "Processed" if saved else "Tested"
        total_bytes = sum(preview.nbytes for records in self._history.values() for preview in records)
        while total_bytes > _PREVIEW_BUDGET and len(self._history) > 1:
            _, removed = self._history.popitem(last=False)
            total_bytes -= sum(preview.nbytes for preview in removed)
        self._configure_step()

    def _refresh_summary(self):
        w = self.window
        settings = {}
        if hasattr(w, "_radiography_settings_snapshot"):
            try:
                snapshot = w._radiography_settings_snapshot()
                pipe = snapshot["pipeline"]
                crop = pipe.get("radiography_crop")
                normalize = w._radio_normalizes()
                dark = bool(w.session["sources"]["dark"])
                denoise = pipe["radiography_denoise"].get("method", "none")
                count = len(self.selected_files()[1])
                settings = {
                    "crop": (f"Y {crop[0]}–{crop[1]-1} · X {crop[2]}–{crop[3]-1}"
                             if crop else "Full detector"),
                    "merge": f"{pipe['reference_method']} · {count} exposure{'s' if count != 1 else ''}",
                    "normalize": ("White and dark fields" if dark else "White field only")
                                 if normalize else "Merged counts only",
                    "dose": ("Open-beam ROI" if snapshot["dose_roi"] else "Set open-beam ROI")
                            if pipe["dose"] else "Off",
                    "denoise": denoise.replace("_", " ") if denoise != "none" else "Off",
                    "attenuation": "−ln(transmission)",
                }
                for name in ("raw_filter", "normalized_filter"):
                    options = pipe[name]
                    threshold = (f"{options['threshold']:g}σ auto" if options["dif"] == "auto"
                                 else f"{options['dif']:g}")
                    settings[name] = (f"{options['size']} px · {threshold}"
                                      if options["enabled"] else "Off")
            except ValueError:
                settings = dict.fromkeys(_STEPS, "Check expert settings")
        for index, stage in enumerate(tuple(_STEPS)[:-1]):
            item = self.summary.topLevelItem(index)
            item.setText(1, self._step_status.get(stage, "—"))
            detail = settings.get(stage, "")
            if stage in _TRANSMISSION_STEPS and not w._radio_normalizes():
                detail = "Skipped for counts"
            elif self._unavailable_reason(stage) and w._radio_normalizes():
                detail = "White field required"
            item.setText(2, detail)
            item.setToolTip(2, detail)

    def _unavailable_reason(self, stage):
        normalize = self.window._radio_normalizes()
        if stage == "normalize" and not normalize:
            return "Merged counts selected. Choose transmission here or continue to Summary."
        if stage in _TRANSMISSION_STEPS and not normalize:
            return "This step uses normalized transmission. Choose it in Normalize."
        if ((stage == "normalize" or stage in _TRANSMISSION_STEPS) and normalize
                and not self.window.session["sources"]["white"]):
            return "Add a white-field exposure in Dataset to normalize transmission."
        return ""

    def _set_linked(self, aligned):
        if aligned != self._linked:
            link = self.links.add if aligned else self.links.remove
            for canvas in self.canvases:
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
        display_key = (key, id(current), id(prior), viewed, unavailable)
        if display_key == self._visible_comparison:
            return
        self._visible_comparison = display_key
        if current is None or unavailable:
            self._set_linked(False)
            self.display.clear()
            self.display.hide()
            self.canvases[2].hide()
            titles = {
                "crop": ("Full detector", "Cropped detector"),
                "merge": ("First exposure", "Merged counts"),
                "raw_filter": ("Merged counts", "Filtered counts"),
                "normalize": ("Sample counts", "Transmission"),
                "dose": ("Before dose correction", "Corrected transmission"),
                "normalized_filter": ("Transmission", "Filtered transmission"),
                "denoise": ("Transmission", "Denoised transmission"),
                "attenuation": ("Transmission", "Attenuation"),
            }
            for canvas, title in zip(self.canvases, titles.get(key[0], ())):
                canvas.set_image(None, title=title)
            self.status.setText(unavailable or "Test this step to compare its input and output.")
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
            comparable = aligned and current.comparable
        self._set_linked(aligned)
        with np.errstate(invalid="ignore", over="ignore"):
            flags = None if viewed else current.outlier_map
            difference = right - left if comparable and flags is None else None
        with self.links.updating_images():
            self.display.set_images(self.canvases, left, right, difference,
                                    titles=titles, comparable=comparable, outlier_map=flags)
        self.display.show()
        status = "Processed" if current.saved else "Tested"
        details = current.message or ("Computed −ln(T) from final transmission." if key[0] == "attenuation" else "")
        if details:
            status += f" · {details}"
        if viewed and not comparable:
            status += " · A signed difference requires the same upstream input and detector grid."
        self.status.setText(status)

    def _use_previous(self):
        records = self._history.get((self.selected_stage(), self.comparison()), ())
        if len(records) == 2 and records[0].input_identity == records[1].input_identity:
            settings = records[0].settings
            if settings is not None:
                self.window.use_radiography_step_settings(self.selected_stage(), settings)
                self.status.setText("Previous settings restored. Test or process this step to update the output.")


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
