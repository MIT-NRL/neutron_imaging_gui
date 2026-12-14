"""Inspection of saved slices from reconstruction variants."""

from __future__ import annotations

from math import ceil

from qtpy import QtCore, QtWidgets

from .reconstruction_levels import ReconstructionLevelControls, ReconstructionLevels
from .view_navigation import LinkedImageViews
from .workspace_widgets import ImageCanvas


class ReconstructionGallery(QtWidgets.QWidget):
    """Display the same detector row across up to nine checked variants."""

    payloadsRequested = QtCore.Signal(list)
    comparisonRequested = QtCore.Signal(list)
    selectionChanged = QtCore.Signal()
    focusChanged = QtCore.Signal(object)

    max_variants = 9

    def __init__(self, parent=None, *, display=None, linked_views=None, display_active=lambda: True):
        super().__init__(parent)
        self._candidates = {}
        self._items = {}
        self._selected = []
        self._payloads = {}
        self._rows = []
        self._requested_row = None
        self._focus = None
        self.canvases = {}
        self.display = display if display is not None else ReconstructionLevels()
        self._display_active = display_active
        self.linked_views = linked_views if linked_views is not None else LinkedImageViews()

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.variants = QtWidgets.QListWidget()
        self.variants.setAccessibleName("Saved reconstruction variants")
        self.variants.setToolTip("Check up to nine variants. Click a variant to select it for Run.")
        self.variants.setMinimumWidth(155)
        self.variants.setMaximumWidth(240)
        self.variants.setTextElideMode(QtCore.Qt.ElideRight)
        layout.addWidget(self.variants)

        content = QtWidgets.QVBoxLayout()
        layout.addLayout(content, 1)
        self.level_controls = ReconstructionLevelControls(self.display, self.fit_view)
        content.addWidget(self.level_controls)
        controls = QtWidgets.QHBoxLayout()
        self.row_label = QtWidgets.QLabel("Detector row")
        self.row_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.row_slider.setAccessibleName("Saved reconstruction detector row")
        self.row_label.setBuddy(self.row_slider)
        controls.addWidget(self.row_label)
        controls.addWidget(self.row_slider, 1)
        self.compare_button = QtWidgets.QPushButton("Compare selected pair")
        self.compare_button.setToolTip("Open the pairwise viewer with the two checked variants.")
        self.compare_button.clicked.connect(lambda: self.comparisonRequested.emit(self._selected.copy()))
        controls.addWidget(self.compare_button)
        content.addLayout(controls)

        self.note = QtWidgets.QLabel()
        self.note.setProperty("muted", True)
        self.note.setWordWrap(True)
        content.addWidget(self.note)
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll.setAccessibleName("Selected reconstruction images")
        self.tiles = QtWidgets.QGridLayout()
        self.tiles.setContentsMargins(0, 0, 0, 0)
        panel = QtWidgets.QWidget()
        panel.setLayout(self.tiles)
        self.scroll.setWidget(panel)
        content.addWidget(self.scroll, 1)

        self._request_timer = QtCore.QTimer(self)
        self._request_timer.setSingleShot(True)
        self._request_timer.timeout.connect(self._request_missing)
        self.variants.itemChanged.connect(self._check_changed)
        self.variants.currentItemChanged.connect(self._focus_changed)
        self.row_slider.valueChanged.connect(self._row_changed)
        self.display.changed.connect(self._apply_display)
        self._update_view()

    def set_candidates(self, records):
        """Update the choices while preserving checked IDs and their A/B order."""
        candidates = {
            record["id"]: (record["name"], record.get("backend"), record.get("parent"))
            for record in records if isinstance(record.get("id"), str)
        }
        if list(candidates.items()) == list(self._candidates.items()):
            return
        focus = self._focus
        previous = self.focused_variant
        self._candidates = candidates
        self._selected = [identifier for identifier in self._selected if identifier in candidates]
        with QtCore.QSignalBlocker(self.variants):
            self.variants.clear()
            self._items.clear()
            for identifier, (name, backend, _parent) in candidates.items():
                item = QtWidgets.QListWidgetItem(name, self.variants)
                self._items[identifier] = item
                item.setData(QtCore.Qt.UserRole, identifier)
                item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
                item.setToolTip(f"{name} · {backend}" if backend else name)
            self._sync_checks()
        self._update_view()
        self._set_focus(focus, previous=previous)
        self._request_timer.start(0)

    def _sync_checks(self):
        with QtCore.QSignalBlocker(self.variants):
            for identifier, item in self._items.items():
                checked = identifier in self._selected
                item.setCheckState(QtCore.Qt.Checked if checked else QtCore.Qt.Unchecked)

    def select_candidate(self, identifier):
        """Check a saved candidate and bring its image into view."""
        item = self._items.get(identifier)
        if item is not None:
            self.variants.setCurrentItem(item)
            item.setCheckState(QtCore.Qt.Checked)
            if identifier in self.canvases:
                self.scroll.ensureWidgetVisible(self.canvases[identifier])

    @property
    def focused_variant(self):
        return self._focus if self._focus in self._candidates else None

    @property
    def selected_variants(self):
        return tuple(self._selected)

    def _set_focus(self, identifier, *, previous=None):
        if self._candidates and identifier not in self._candidates:
            identifier = self._selected[0] if self._selected else None
        self._focus = identifier
        with QtCore.QSignalBlocker(self.variants):
            self.variants.setCurrentItem(self._items.get(self.focused_variant))
        if self.focused_variant != previous:
            self.focusChanged.emit(self.focused_variant)

    def _focus_changed(self, item, _previous):
        identifier = item.data(QtCore.Qt.UserRole) if item is not None else None
        self._focus = identifier
        self.focusChanged.emit(identifier)
        self.selectionChanged.emit()

    def _check_changed(self, item):
        identifier = item.data(QtCore.Qt.UserRole)
        if item.checkState() == QtCore.Qt.Checked:
            if identifier not in self._selected:
                if len(self._selected) >= self.max_variants:
                    with QtCore.QSignalBlocker(self.variants):
                        item.setCheckState(QtCore.Qt.Unchecked)
                    self.note.setText("Uncheck a variant to make room in the nine-panel grid.")
                    return
                self._selected.append(identifier)
        elif identifier in self._selected:
            self._selected.remove(identifier)
        self._update_view()
        self._request_timer.start(0)
        self.selectionChanged.emit()

    def missing_payloads(self):
        return [identifier for identifier in self._selected
                if identifier in self._candidates and identifier not in self._payloads]

    def _request_missing(self):
        missing = self.missing_payloads()
        if missing:
            self.payloadsRequested.emit(missing)

    def set_payloads(self, payloads):
        """Accept saved image/row payloads. A None value marks a failed load."""
        self._payloads.update((identifier, payload) for identifier, payload in payloads.items()
                              if identifier in self._selected)
        self._update_view()

    def set_payload(self, identifier, payload):
        self.set_payloads({identifier: payload})

    def payload(self, identifier):
        return self._payloads.get(identifier)

    def set_detector_row(self, row):
        """Choose the closest available saved row to the requested row."""
        self._requested_row = row
        self._update_view()

    @property
    def detector_row(self):
        return self._rows[self.row_slider.value()] if self._rows else None

    def snapshot(self):
        return {"selected": self._selected.copy(), "row": self._requested_row, "focus": self._focus}

    def restore(self, state):
        state = state if isinstance(state, dict) else {}
        selected = state.get("selected")
        self._selected = (
            list(dict.fromkeys(value for value in selected if isinstance(value, str)
                               and (not self._candidates or value in self._candidates)))[:self.max_variants]
            if isinstance(selected, list) else []
        )
        row = state.get("row")
        self._requested_row = row if type(row) is int else None
        self._sync_checks()
        focus = state.get("focus")
        self._set_focus(focus if isinstance(focus, str) else None, previous=self.focused_variant)
        self._update_view()
        self._request_timer.start(0)

    def _row_changed(self, index):
        if self._rows:
            self._requested_row = self._rows[index]
            self._render(self._requested_row)
            self.selectionChanged.emit()

    def _update_view(self):
        selected = [identifier for identifier in self._selected if identifier in self._candidates]
        for identifier in self.canvases.keys() - set(selected):
            canvas = self.canvases.pop(identifier)
            self.linked_views.remove(canvas)
            self.tiles.removeWidget(canvas)
            canvas.hide()
            canvas.deleteLater()
        self._payloads = {key: value for key, value in self._payloads.items() if key in selected}
        columns = 3 if len(selected) > 4 else min(2, len(selected))
        rows = ceil(len(selected) / columns) if columns else 0
        for index in range(3):
            self.tiles.setColumnStretch(index, int(index < columns))
            self.tiles.setRowStretch(index, int(index < rows))
        for index, identifier in enumerate(selected):
            canvas = self.canvases.get(identifier)
            if canvas is None:
                canvas = self.canvases[identifier] = ImageCanvas()
                self.display.apply(canvas)
                self.linked_views.add(canvas)
            else:
                self.tiles.removeWidget(canvas)
            row, column = divmod(index, columns)
            self.tiles.addWidget(canvas, row, column)
        self._rows = sorted({row for payload in self._payloads.values() if payload is not None
                             for row in payload["rows"]})
        index = 0
        if self._rows and self._requested_row is not None:
            index = min(range(len(self._rows)), key=lambda i: abs(self._rows[i] - self._requested_row))
        with QtCore.QSignalBlocker(self.row_slider):
            self.row_slider.setRange(0, max(0, len(self._rows) - 1))
            self.row_slider.setValue(index)
        self.row_slider.setEnabled(len(self._rows) > 1)
        self._render(self._rows[index] if self._rows else None)

    def _render(self, row):
        self.row_label.setText("Detector row" if row is None else f"Detector row {row}")
        images = self._images_at(row)
        if images and self._display_active():
            self.display.set_images(images.values())
        limits = self.display.limits
        with self.linked_views.updating_images():
            for identifier, canvas in self.canvases.items():
                name, backend, _ = self._candidates[identifier]
                canvas.title_label.setToolTip(f"{name} · {backend}" if backend else name)
                if identifier in images:
                    canvas.set_image(images[identifier], name, levels=limits)
                    continue
                canvas.set_image(None, title=name)
                if identifier not in self._payloads:
                    canvas.readout_label.setText("Loading saved variant…")
                elif self._payloads[identifier] is None:
                    canvas.readout_label.setText("Saved image unavailable")
                else:
                    canvas.readout_label.setText(f"Row {row} is outside this saved selection")
        checked = len(self.canvases)
        self.compare_button.setEnabled(checked == 2)
        if not checked:
            self.note.setText("Check saved variants to view their reconstructed slices."
                              if self._candidates else "Run reconstruction variants to save slices here.")
        elif len({self._payloads[key].get("backend") for key in images}) > 1:
            self.note.setText("Mixed backends may use different intensity units.")
        else:
            self.note.clear()

    def _images_at(self, row):
        return {identifier: payload["images"][payload["rows"].index(row)]
                for identifier, payload in self._payloads.items()
                if payload is not None and row in payload["rows"]}

    def update_display(self):
        self.display.set_images(self._images_at(self.detector_row).values())

    def fit_view(self):
        canvas = next((canvas for canvas in self.canvases.values() if canvas.image is not None), None)
        if canvas is not None:
            canvas.fit()

    def _apply_display(self):
        for canvas in self.canvases.values():
            self.display.apply(canvas)
