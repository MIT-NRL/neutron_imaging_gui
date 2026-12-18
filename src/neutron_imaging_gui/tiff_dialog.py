"""Browse source metadata without decoding detector images."""

from collections import Counter
from pathlib import Path

import tifffile
from qtpy import QtCore, QtWidgets

from neutron_imaging_tools.tiff_fields import is_selector, tiff_fields


class TiffDialog(QtWidgets.QDialog):
    def __init__(self, paths, index, *, target, current, parent=None):
        super().__init__(parent)
        self.setWindowTitle("TIFF tags")
        self.resize(870, 600)
        self.selection = None
        self.target = target
        self.paths = paths
        layout = QtWidgets.QVBoxLayout(self)
        nav = QtWidgets.QHBoxLayout()
        layout.addLayout(nav)
        self.files = QtWidgets.QComboBox()
        self.files.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.files.addItems([Path(p).name for p in paths])
        self.files.setCurrentIndex(index)
        self.previous = QtWidgets.QPushButton("Previous")
        self.next = QtWidgets.QPushButton("Next")
        nav.addWidget(self.previous)
        nav.addWidget(self.files, 1)
        nav.addWidget(self.next)
        self.previous.clicked.connect(lambda: self.files.setCurrentIndex(self.files.currentIndex() - 1))
        self.next.clicked.connect(lambda: self.files.setCurrentIndex(self.files.currentIndex() + 1))
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText("Filter by tag number, name, field or value")
        self.search.setClearButtonEnabled(True)
        layout.addWidget(self.search)
        self.table = QtWidgets.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["ID", "TIFF tag", "Type", "Field", "Value"])
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setStretchLastSection(True)
        for i, width in enumerate((70, 160, 100, 210)):
            self.table.setColumnWidth(i, width)
        layout.addWidget(self.table)
        self.detail = QtWidgets.QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setMaximumHeight(80)
        layout.addWidget(self.detail)
        self.summary = QtWidgets.QLabel()
        self.summary.setTextFormat(QtCore.Qt.PlainText)
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        if target:
            note = QtWidgets.QLabel()
            note.setTextFormat(QtCore.Qt.PlainText)
            note.setWordWrap(True)
            help_text = ("Values are in degrees before angle scaling." if target == "angle"
                         else "Choose a numeric field to plot alongside the ROI. The ROI determines the dose correction.")
            note.setText(f"Current {target} · {current}    {help_text}")
            layout.addWidget(note)
        actions = QtWidgets.QHBoxLayout()
        layout.addLayout(actions)
        self.use = QtWidgets.QPushButton(f"Use as {target}")
        if target == "dose channel":
            self.setWindowTitle("Select reactor power or another numeric TIFF field")
            self.use.setText("Plot selected tag")
        reset = QtWidgets.QPushButton("Reset to auto")
        close = QtWidgets.QPushButton("Close")
        self.use_channel = QtWidgets.QPushButton("Use as dose channel")
        if target == "angle":
            reset.setText("Reset angle")
            reset_channel = QtWidgets.QPushButton("Reset dose channel")
            reset_channel.clicked.connect(lambda: self._choose_channel("auto"))
            self.use_channel.clicked.connect(
                lambda: self._choose_channel(self.fields[self.table.currentRow()].selector))
            actions.addWidget(self.use_channel)
            actions.addWidget(reset_channel)
            note.setText(note.text() + "\nDose plot · " + parent.session["pipeline"].get("dose_channel", "auto")
                         if parent is not None else note.text())
        if target:
            actions.addWidget(self.use)
            actions.addWidget(reset)
        actions.addStretch()
        actions.addWidget(close)
        close.clicked.connect(self.reject)
        reset.clicked.connect(lambda: self._choose("auto"))
        self.use.clicked.connect(lambda: self._choose(self.fields[self.table.currentRow()].selector))
        self.files.currentIndexChanged.connect(self._load)
        self.search.textChanged.connect(self._filter)
        self.table.currentCellChanged.connect(self._selected)
        for button in self.findChildren(QtWidgets.QPushButton):
            button.setAutoDefault(False)
        self._load(index)

    def _choose_channel(self, selector):
        self.target = "dose channel"
        self._choose(selector)

    def _choose(self, selector):
        self.selection = selector
        self.accept()

    def _load(self, index):
        self.previous.setEnabled(index > 0)
        self.next.setEnabled(index + 1 < len(self.paths))
        self.files.setToolTip(str(self.paths[index]))
        self.table.setRowCount(0)
        self.fields = []
        self.error = ""
        try:
            with tifffile.TiffFile(self.paths[index]) as tif:
                self.fields = list(tiff_fields(tif.pages[0]))
        except (OSError, ValueError, IndexError, TypeError, OverflowError) as exc:
            self.error = f"Cannot read TIFF metadata · {exc}"
        self.counts = Counter(f.selector for f in self.fields)
        self.table.setRowCount(len(self.fields))
        for row, f in enumerate(self.fields):
            for col, value in enumerate((str(f.code), f.tag, f.dtype, f.name, f.value[:300])):
                self.table.setItem(row, col, QtWidgets.QTableWidgetItem(value))
        self._filter()

    def _filter(self):
        query = self.search.text().strip().casefold()
        count = 0
        for row, f in enumerate(self.fields):
            show = query in f"{f.code} {f.tag} {f.name} {f.value}".casefold()
            self.table.setRowHidden(row, not show)
            count += show
        hint = "Select a unique numeric field to assign it." if self.target else "Read only"
        self.summary.setText(self.error or f"{count} of {len(self.fields)} fields · {hint}")
        self._selected()

    def _selected(self):
        row = self.table.currentRow()
        field = self.fields[row] if row >= 0 and not self.table.isRowHidden(row) else None
        self.detail.setPlainText((field.raw or field.value) if field else "")
        self.use.setEnabled(bool(
            field and field.number is not None and is_selector(field.selector)
            and self.counts[field.selector] == 1
        ))
        self.use_channel.setEnabled(self.use.isEnabled())
