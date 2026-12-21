"""Reconstruction candidate controls and linked slice comparison."""

import numpy as np
from qtpy import QtCore, QtWidgets

from .comparison_display import ComparisonDisplay
from .reconstruction_gallery import ReconstructionGallery
from .reconstruction_levels import ReconstructionLevelControls, ReconstructionLevels
from .reconstruction_plan import rough_duration
from .reconstruction_region import DetectorSlabPreview
from .view_navigation import LinkedImageViews
from .workspace import button, combo, decimal, form_group, integer, label
from .workspace_widgets import ImageCanvas


PRECONDITIONERS = ("SQS", "RAMP", "SARR", "None")
TV_METHODS = {"RWLS", "MLTR", "ASDPOCS"}
ITERATIONS_TIP = "Refinement passes. More iterations take longer and can amplify noise."
PADDING_TIP = "Extra slices above and below the slab to reduce boundary artifacts."
PRECONDITIONER_TIP = "Changes how RWLS converges. Start with SQS."
TV_TIP = "Penalize voxel differences to suppress noise while preserving edges."
TV_BETA_TIP = "TV strength. Higher values smooth more and can erase detail."
TV_DELTA_TIP = (
    "Threshold for differences between neighboring voxels. "
    "Try one twentieth of the contrast between two materials you want to distinguish."
)
METHOD_TIPS = {
    "fbp": "Filtered backprojection. A fast analytic baseline.",
    "gridrec": "Fast Fourier reconstruction for parallel-beam data.",
    "rwls": "Refine FBP with weighted least squares.",
    "sirt": "Iterative projection matching. More iterations can amplify noise.",
    "mltr": "Refine FBP using a transmission likelihood model.",
    "asdpocs": "Alternate projection consistency with optional TV filtering.",
}


class CandidateControls(QtWidgets.QWidget):
    def __init__(self, changed):
        super().__init__()
        self.backend = "LEAP"
        self.form = form = QtWidgets.QFormLayout(self)
        self.method = combo([])
        self.iterations = integer(20, 1, 100000)
        self.padding = integer(4, 0, 10000)
        self.preconditioner = combo(PRECONDITIONERS)
        self.tv = QtWidgets.QCheckBox("TV regularization")
        self.beta = decimal(100, 0.0000001, 1000000, decimals=7, step=0.001)
        self.delta = decimal(0.01, 0.0000001, 1000, decimals=7, step=0.001)
        for title, control, tip in (
            ("Method", self.method, "Reconstruction algorithm."),
            ("Iterations", self.iterations, ITERATIONS_TIP),
            ("Padding per side", self.padding, PADDING_TIP),
            ("RWLS preconditioner", self.preconditioner, PRECONDITIONER_TIP),
            ("", self.tv, TV_TIP),
            ("TV beta", self.beta, TV_BETA_TIP),
            ("TV delta", self.delta, TV_DELTA_TIP),
        ):
            control.setToolTip(tip)
            form.addRow(title, control)
            caption = form.labelForField(control)
            if caption is not None:
                caption.setToolTip(tip)
            signal = (control.currentTextChanged if isinstance(control, QtWidgets.QComboBox)
                      else control.toggled if control is self.tv else control.valueChanged)
            signal.connect(changed)
        self.method.currentTextChanged.connect(self.sync)
        self.tv.toggled.connect(self.sync)

    def load_methods(self, backend, methods, preferred, *, tv_enabled=False):
        self.backend = backend
        with QtCore.QSignalBlocker(self.method), QtCore.QSignalBlocker(self.tv):
            self.method.clear()
            visible_methods = [method for method in methods if method != "RWLS + TV"]
            self.method.addItems(visible_methods)
            for i, name in enumerate(visible_methods):
                self.method.model().item(i).setToolTip(METHOD_TIPS.get(name.lower(), ""))
            self.method.setCurrentText(preferred)
            self.tv.setChecked(tv_enabled)
        self.sync()

    def sync(self, *_):
        method = self.method.currentText().upper()
        leap = self.backend == "LEAP"
        tv = self._regularized()
        self.method.setToolTip(METHOD_TIPS.get(method.lower(), "Reconstruction algorithm."))
        for control, enabled in (
            (self.iterations, method not in {"FBP", "GRIDREC", ""}),
            (self.padding, leap),
            (self.preconditioner, leap and method.startswith("RWLS")),
            (self.tv, leap and method in TV_METHODS),
            (self.beta, tv),
            (self.delta, tv),
        ):
            control.setEnabled(enabled)
            control.setVisible(enabled)
            caption = self.form.labelForField(control)
            if caption is not None:
                caption.setVisible(enabled)

    def _regularized(self):
        method = self.method.currentText().upper()
        return self.backend == "LEAP" and method in TV_METHODS and self.tv.isChecked()

    def settings(self):
        return {
            "method": self.method.currentText(),
            "num_iter": self.iterations.value(),
            "pad_each": self.padding.value(),
            "preconditioner": self.preconditioner.currentText().upper(),
            "regularization": (
                {"beta": self.beta.value(), "delta": self.delta.value()}
                if self._regularized() else {}
            ),
        }

    def restore(self, settings):
        if not isinstance(settings, dict):
            return
        method = settings.get("method")
        legacy_tv = method == "RWLS + TV"
        if legacy_tv:
            method = "RWLS"
        if isinstance(method, str) and self.method.findText(method) >= 0:
            self.method.setCurrentText(method)
        preconditioner = settings.get("preconditioner", "SQS")
        if isinstance(preconditioner, str):
            self.preconditioner.setCurrentText("None" if preconditioner == "NONE" else preconditioner)
        regularization = settings.get("regularization")
        regularization = regularization if isinstance(regularization, dict) else {}
        self.tv.setChecked(legacy_tv or bool(regularization))
        for control, value in (
            (self.iterations, settings.get("num_iter")),
            (self.padding, settings.get("pad_each")),
            (self.beta, regularization.get("beta", 100)),
            (self.delta, regularization.get("delta", 0.01)),
        ):
            if isinstance(value, (int, float)) and np.isfinite(value):
                control.setValue(int(value) if isinstance(control, QtWidgets.QSpinBox) else value)
        self.sync()


class ReconstructionComparison:
    def __init__(self, window):
        self.window = window
        self.pair = None
        self.payloads = None
        self.difference_reason = ""
        self.slice_rows = []
        self.row_chosen = False
        self.row_bounds = (0, 0)
        self.next_variant_number = 1
        self.backend_chosen = False
        self.tabs = QtWidgets.QTabWidget()
        self.setup = QtWidgets.QWidget()
        self.view = QtWidgets.QWidget()
        self.levels = ReconstructionLevels()
        self.linked_views = LinkedImageViews()
        self.gallery = ReconstructionGallery(
            display=self.levels, linked_views=self.linked_views,
            display_active=lambda: self.tabs.currentWidget() is self.gallery,
        )
        self.tabs.addTab(self.setup, "Setup")
        self.tabs.addTab(self.gallery, "Comparisons")
        self.tabs.addTab(self.view, "Pairwise")
        self.tabs.addTab(window.saved_trials_page, "Demo trials")
        self.gallery.payloadsRequested.connect(window._load_gallery_payloads)
        self.gallery.comparisonRequested.connect(window._open_gallery_pair)
        self.gallery.selectionChanged.connect(window.mark_dirty)
        self.gallery.focusChanged.connect(window._sync_variant_actions)
        self.levels.changed.connect(self._apply_source_levels)
        self.levels.settingsChanged.connect(window.mark_dirty)
        window.trials_page.layout().addWidget(self.tabs, 1)
        layout = QtWidgets.QVBoxLayout(self.view)
        pair_controls = QtWidgets.QHBoxLayout()
        self.pair_selectors = [combo([]), combo([])]
        for side, selector in zip(("Left variant", "Right variant"), self.pair_selectors):
            selector.setAccessibleName(side)
            pair_controls.addWidget(selector, 1)
            selector.currentIndexChanged.connect(self._pair_selection_changed)
        self.swap = button("Swap", self._swap_pair)
        self.open_pair = button("Compare pair", self._open_pair)
        pair_controls.insertWidget(1, self.swap)
        pair_controls.addWidget(self.open_pair)
        layout.addLayout(pair_controls)
        self.level_controls = ReconstructionLevelControls(self.levels, self._fit_pair_view)
        layout.addWidget(self.level_controls)
        self.display = ComparisonDisplay(image_controls=False)
        self.display.stretch.setChecked(False)
        layout.addWidget(self.display)
        plots = QtWidgets.QHBoxLayout()
        self.canvases = [ImageCanvas(title) for title in ("Left variant", "Right variant", "Difference")]
        for canvas in self.canvases:
            plots.addWidget(canvas, 1)
            self.linked_views.add(canvas)
        layout.addLayout(plots, 1)
        self.slice_label = label("", muted=True)
        self.slice = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slice.setAccessibleName("Comparison output slice")
        scrub = QtWidgets.QHBoxLayout()
        scrub.addWidget(self.slice_label)
        scrub.addWidget(self.slice, 1)
        layout.addLayout(scrub)
        self.info = label("", muted=True)
        layout.addWidget(self.info)
        self.slice.valueChanged.connect(self.render)
        self.slice.valueChanged.connect(lambda _: window.mark_dirty())

        self.controls, form = form_group("Comparison region")
        self.backend = combo(["LEAP", "TomoPy"])
        self.backend.setToolTip("Use the same backend for all candidates. Local LEAP needs a GPU.")
        self.first = integer(0, 0, 0)
        self.first.setToolTip("First slice on the prepared detector grid, counted from zero.")
        self.first.setMaximumWidth(82)
        self.row_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.row_slider.setRange(0, 0)
        self.row_slider.setAccessibleName("First detector row")
        self.row_slider.setToolTip(self.first.toolTip())
        self.row_slider.valueChanged.connect(self.first.setValue)
        row_controls = QtWidgets.QWidget()
        row_layout = QtWidgets.QHBoxLayout(row_controls)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(self.row_slider, 1)
        row_layout.addWidget(self.first)
        self.count = integer(1, 1, 16)
        self.count.setToolTip("One slice or a small contiguous slab. Each candidate sets its padding.")
        for title, widget in (("Backend", self.backend), ("First row", row_controls),
                              ("Slices", self.count)):
            form.addRow(title, widget)
        self.detector_preview = DetectorSlabPreview()
        form.addRow(self.detector_preview)
        setup_layout = QtWidgets.QVBoxLayout(self.setup)
        self.geometry_summary = label("")
        setup_layout.addWidget(self.geometry_summary)
        setup_layout.addWidget(self.controls, 1)
        setup_layout.addWidget(label("Select rows here, then set the method for each variant on the right.", muted=True))
        self.editors = QtWidgets.QTabWidget()
        self.editors.tabBar().setUsesScrollButtons(True)
        self.add_candidate = button("Add variant", self._add_candidate)
        self.add_candidate.setToolTip("Copy the selected variant to try different settings.")
        self.remove_candidate = button("Remove variant", self._remove_candidate)
        self.remove_candidate.setToolTip("Remove the selected draft variant. Saved results stay available.")
        self.editor_actions = QtWidgets.QWidget()
        editor_actions = QtWidgets.QHBoxLayout(self.editor_actions)
        editor_actions.setContentsMargins(0, 0, 0, 0)
        editor_actions.addWidget(self.add_candidate)
        editor_actions.addWidget(self.remove_candidate)
        self.delta_measure = button("Measure delta…", window.measure_reconstruction_delta)
        self.delta_measure.setToolTip("Estimate TV delta from two material regions on a saved baseline.")
        self.run_button = button("Run variant", window.compare_reconstructions, primary=True)
        self._resize_editors(1)
        inspector = window.trials_inspector.layout()
        inspector.insertWidget(1, self.editor_actions)
        self.editors.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Maximum)
        inspector.insertWidget(2, self.editors)
        inspector.insertWidget(3, self.delta_measure)
        self.variant_details = label("", muted=True)
        self.variant_details.setWordWrap(True)
        self.variant_details.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        inspector.insertWidget(4, self.variant_details)
        self.backend.currentTextChanged.connect(self._backend_changed)
        self.first.valueChanged.connect(self._row_changed)
        self.count.valueChanged.connect(self._row_changed)
        self.tabs.currentChanged.connect(self._tab_changed)
        self.use_variant = button("Use selected variant in Run", window.use_focused_reconstruction_variant,
                                  primary=True)
        self.use_buttons = [button("Use variant in Run", lambda _=False, i=i: window.use_comparison_candidate(i))
                            for i in range(2)]
        self.use_row = QtWidgets.QWidget()
        use_layout = QtWidgets.QVBoxLayout(self.use_row)
        use_layout.setContentsMargins(0, 0, 0, 0)
        use_layout.addWidget(self.use_variant)
        for action in self.use_buttons:
            use_layout.addWidget(action)
        self.saved_slice = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.saved_slice.setAccessibleName("Saved candidate slice")
        self.saved_slice.hide()
        self.saved_slice.valueChanged.connect(
            lambda _: window._trial_selected(window.trial_table.currentRow(), 0)
        )
        window.saved_trials_page.layout().insertWidget(1, self.saved_slice)
        self._backend_changed(self.backend.currentText(), notify=False)
        self.editors.currentChanged.connect(window._sync_variant_actions)
        self.render()

    def set_candidates(self, records):
        self.gallery.set_candidates(records)
        choices = [(record["name"], record["id"]) for record in records
                   if isinstance(record.get("id"), str)]
        for selector in self.pair_selectors:
            chosen = selector.currentData()
            with QtCore.QSignalBlocker(selector):
                selector.clear()
                selector.addItem("Choose saved variant…", None)
                for title, identifier in choices:
                    selector.addItem(title, identifier)
                selector.setCurrentIndex(max(0, selector.findData(chosen)))
        self._sync_pair_controls()

    def number_drafts(self, number):
        self.next_variant_number = number
        for i in range(self.editors.count()):
            self.editors.setTabText(i, f"Variant {number + i:02d}")
        self._render_locator()

    def chosen_pair(self):
        return [selector.currentData() for selector in self.pair_selectors]

    def _select_pair(self, pair):
        for selector, identifier in zip(self.pair_selectors, pair or (None, None)):
            with QtCore.QSignalBlocker(selector):
                selector.setCurrentIndex(max(0, selector.findData(identifier)))
        self._sync_pair_controls()

    def _sync_pair_controls(self):
        left, right = self.chosen_pair()
        ready = left is not None and right is not None and left != right
        self.open_pair.setEnabled(ready)
        self.swap.setEnabled(ready)

    def _pair_selection_changed(self, _index):
        self._sync_pair_controls()
        self.render()
        self.window._sync_variant_actions()

    def _open_pair(self):
        self.window._load_comparison_pair(self.chosen_pair(), detector_row=self.detector_row, show=True)

    def _swap_pair(self):
        self._select_pair(self.chosen_pair()[::-1])
        self._open_pair()

    def _apply_source_levels(self):
        for canvas in self.canvases[:2]:
            self.levels.apply(canvas)

    def _fit_pair_view(self):
        canvas = next((canvas for canvas in self.canvases[:2] if canvas.image is not None), None)
        if canvas is not None:
            canvas.fit()

    def _resize_editors(self, size):
        while self.editors.count() < size:
            number = self.next_variant_number + self.editors.count()
            self.editors.addTab(CandidateControls(self.changed), f"Variant {number:02d}")
        while self.editors.count() > size:
            index = self.editors.count() - 1
            widget = self.editors.widget(index)
            self.editors.removeTab(index)
            widget.deleteLater()
        self._sync_draft_actions()

    def _sync_draft_actions(self):
        multiple = self.editors.count() > 1
        self.remove_candidate.setEnabled(multiple)
        self.run_button.setText("Run variants" if multiple else "Run variant")

    def start_next_draft(self, settings):
        self._resize_editors(1)
        self.editors.currentWidget().restore(settings)

    def _add_candidate(self):
        source = self.editors.currentWidget().settings()
        index = self.editors.count()
        self._resize_editors(index + 1)
        backend = self.backend.currentText()
        editor = self.editors.widget(index)
        editor.load_methods(backend, self.window._methods_for(backend), source["method"])
        editor.restore(source)
        self.editors.setCurrentIndex(index)
        self.changed()

    def _remove_candidate(self):
        if self.editors.count() == 1:
            return
        index = self.editors.currentIndex()
        widget = self.editors.widget(index)
        self.editors.removeTab(index)
        widget.deleteLater()
        self.number_drafts(self.next_variant_number)
        self._sync_draft_actions()
        self.changed()

    def changed(self, *_):
        w = self.window
        if w._live_ready and not w._updating:
            w.mark_dirty()
            self._render_locator()
            w._sync_variant_actions()

    def _tab_changed(self, _index):
        w = self.window
        if w._live_ready:
            w._apply_live_state()
            w._refresh_gallery()
            if self.tabs.currentWidget() is self.view:
                self.render()
            elif self.tabs.currentWidget() is self.gallery:
                self.gallery.update_display()
            w.mark_dirty()

    def _row_changed(self, *_):
        self.row_chosen = True
        bounds = self.window._comparison_detector_bounds()
        if bounds is not None:
            self.set_bounds(*bounds)
        self.changed()

    def _backend_changed(self, backend, *, notify=True):
        methods = self.window._methods_for(backend)
        defaults = ("FBP", "RWLS") if backend == "LEAP" else ("gridrec", "sirt")
        for i in range(self.editors.count()):
            self.editors.widget(i).load_methods(
                backend, methods, defaults[min(i, 1)], tv_enabled=backend == "LEAP" and i > 0
            )
        if notify:
            self.backend_chosen = True
            self.changed()
            if self.window._live_ready:
                self.window._apply_live_state()

    def set_bounds(self, start, stop):
        self.row_bounds = start, stop
        maximum = max(start, stop - 1)
        with QtCore.QSignalBlocker(self.first), QtCore.QSignalBlocker(self.count), QtCore.QSignalBlocker(self.row_slider):
            self.first.setRange(start, maximum)
            if not self.row_chosen and stop > start:
                self.first.setValue((start + stop - 1) // 2)
            self.count.setMaximum(max(1, min(16, stop - self.first.value())))
            self.row_slider.setRange(start, maximum)
            self.row_slider.setValue(self.first.value())

    def refresh_locator(self, projection):
        self.detector_preview.set_projection(projection)
        if projection is not None:
            self._render_locator()

    def _render_locator(self):
        if self.detector_preview.isHidden():
            return
        candidates, _ = self.request()
        padding = [item["pad_each"] if item["backend"] == "leap" else 0 for item in candidates]
        self.detector_preview.set_region(self.row_bounds, self.first.value(), self.count.value(), padding,
                                         first_variant=self.next_variant_number)

    def request(self):
        return [
            {**self.editors.widget(i).settings(), "backend": self.backend.currentText().lower()}
            for i in range(self.editors.count())
        ], list(range(self.first.value(), self.first.value() + self.count.value()))

    def snapshot(self):
        candidates, rows = self.request()
        return {"backend": self.backend.currentText(), "first": rows[0], "count": len(rows),
                "candidates": candidates, "pair": self.pair, "slice": self.slice.value(),
                "view": {self.setup: "setup", self.gallery: "comparisons", self.view: "pairwise"}.get(
                    self.tabs.currentWidget(), "setup"),
                "editor": self.editors.currentIndex(), "gallery": self.gallery.snapshot(),
                "levels": self.levels.snapshot()}

    def restore(self, state):
        state = state if isinstance(state, dict) else {}
        backend = state.get("backend", "LEAP")
        self.backend_chosen = "backend" in state
        if isinstance(backend, str):
            with QtCore.QSignalBlocker(self.backend):
                self.backend.setCurrentText(backend)
        candidates = state.get("candidates")
        candidates = candidates if isinstance(candidates, list) else []
        self._resize_editors(max(1, len(candidates)))
        self._backend_changed(self.backend.currentText(), notify=False)
        for i, values in enumerate(candidates):
            self.editors.widget(i).restore(values)
        self.row_chosen = type(state.get("first")) is int
        # The dataset is opened later during workspace restoration.
        with QtCore.QSignalBlocker(self.first), QtCore.QSignalBlocker(self.count):
            self.first.setRange(0, 1000000)
            self.count.setRange(1, 16)
            self.first.setValue(state["first"] if self.row_chosen else 0)
            count = state.get("count", 1)
            self.count.setValue(count if type(count) is int else 1)
        view = state.get("view")
        if not isinstance(view, str):
            view = ("pairwise" if state.get("tab") == 0 and state.get("pair") else
                    "comparisons" if state.get("tab") in (1, 2) else "setup")
        self.tabs.setCurrentWidget({"setup": self.setup, "comparisons": self.gallery,
                                    "pairwise": self.view}.get(view, self.setup))
        editor = state.get("editor", 0)
        self.editors.setCurrentIndex(editor if type(editor) is int and 0 <= editor < self.editors.count() else 0)
        self._select_pair(state.get("pair"))
        self.levels.restore(state.get("levels"))
        self.gallery.restore(state.get("gallery"))

    @property
    def detector_row(self):
        return self.slice_rows[self.slice.value()] if self.slice_rows else None

    def set_result(self, pair, payloads, index=0, *, detector_row=None, difference_reason=""):
        self.pair, self.payloads = pair, payloads
        self.difference_reason = difference_reason
        self._select_pair(pair)
        row_sets = [set(payload["rows"]) for payload in (payloads or []) if payload is not None]
        self.slice_rows = sorted(set.intersection(*row_sets) or set.union(*row_sets)) if row_sets else []
        if detector_row in self.slice_rows:
            index = self.slice_rows.index(detector_row)
        with QtCore.QSignalBlocker(self.slice):
            self.slice.setRange(0, max(0, len(self.slice_rows) - 1))
            self.slice.setValue(index)
        self.render()

    @staticmethod
    def describe(recipe):
        method = recipe["method"]
        if method.lower() in {"fbp", "gridrec"}:
            return method
        text = f"{method} · {recipe['num_iter']} iter"
        if method.upper().startswith("RWLS"):
            text += f" · {recipe['preconditioner']}"
        tv = recipe["regularization"]
        if tv:
            text += f" · β {tv.get('beta', 100):g} · δ {tv.get('delta', .01):g}"
        return text

    def render(self, *_):
        if not self.payloads or self.chosen_pair() != self.pair:
            self.display.hide()
            self.slice.hide()
            self.slice_label.hide()
            for canvas, title in zip(self.canvases, ("Left variant", "Right variant", "Difference")):
                canvas.set_image(None, title)
            self.info.setText("Choose two saved variants and select Compare pair.")
            return
        row = self.detector_row
        images, titles, numbers = [], [], []
        records = {trial.get("id"): trial for trial in self.window.session["trials"]}
        for identifier, payload in zip(self.pair, self.payloads):
            record = records.get(identifier, {})
            number = record.get("variant_number")
            numbers.append(f"Variant {number:02d}" if type(number) is int else record.get("name", "Variant"))
            rows = payload["rows"] if payload is not None else []
            actual_row = min(rows, key=lambda value: abs(value - row)) if rows else None
            images.append(payload["images"][rows.index(actual_row)] if rows else None)
            title = record.get("name", numbers[-1])
            units = "mm⁻¹" if record.get("backend", "").lower() == "leap" else "pixel⁻¹"
            titles.append(f"{title} · row {actual_row} · {units}" if rows else title)
        left, right = images
        compatible = not self.difference_reason
        difference = right - left if compatible and left is not None and right is not None else None
        difference_title = f"{numbers[1]} − {numbers[0]}"
        units = "mm⁻¹" if any(p is not None and p["backend"] == "leap" for p in self.payloads) else "pixel⁻¹"
        with self.linked_views.updating_images():
            self.display.set_images(self.canvases, left, right, difference,
                                    titles=(*titles, difference_title), comparable=difference is not None, units=units)
        self.canvases[2].setVisible(True)
        if self.tabs.currentWidget() is self.view:
            self.levels.set_images(images)
        else:
            self._apply_source_levels()
        for canvas, title in zip(self.canvases, titles):
            canvas.title_label.setToolTip(title)
        self.display.show()
        self.slice.setVisible(self.slice.maximum() > 0)
        self.slice_label.setText(f"Detector row {row}")
        self.slice_label.setVisible(row is not None)
        times = []
        height = self.row_bounds[1] - self.row_bounds[0]
        for name, payload in zip(numbers, self.payloads):
            elapsed = payload.get("elapsed_seconds") if payload is not None else None
            if elapsed is None:
                continue
            timing = f"{name} {elapsed:.1f} s"
            if height and payload["rows"] and elapsed > 0 and np.isfinite(elapsed):
                timing += f" (full volume {rough_duration(elapsed * height / len(payload['rows']))})"
            times.append(timing)
        self.info.setText(self.difference_reason or " · ".join(times))
