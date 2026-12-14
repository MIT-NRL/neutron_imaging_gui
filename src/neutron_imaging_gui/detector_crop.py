"""Native detector crop editor with full-acquisition inspection."""
from qtpy import QtCore, QtWidgets
import pyqtgraph as pg

from .workspace_widgets import ImageCanvas


class DetectorCropDialog(QtWidgets.QDialog):
    projectionRequested = QtCore.Signal(int)

    def __init__(self, preview, crop=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Detector crop · inspect every source projection")
        self.resize(950, 800)
        layout = QtWidgets.QVBoxLayout(self)
        self.canvas = ImageCanvas("Full detector · native pixels")
        layout.addWidget(self.canvas, 1)
        self.enabled = QtWidgets.QCheckBox("Enable detector crop")
        self.enabled.setChecked(crop is not None)
        layout.addWidget(self.enabled)
        note = QtWidgets.QLabel("Native detector pixels before binning. Minima are included; maxima are excluded. "
                              "Scrub all source projections to check that the sample stays inside the four lines.")
        note.setWordWrap(True)
        layout.addWidget(note)
        height, width = preview["image"].shape
        self.bounds = []
        self.lines = []
        initial = crop or (0, height, 0, width)
        form = QtWidgets.QFormLayout()
        layout.addLayout(form)
        for index, (name, limit) in enumerate(zip(("Y minimum", "Y maximum", "X minimum", "X maximum"), (height, height, width, width))):
            row = QtWidgets.QHBoxLayout()
            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            spin = QtWidgets.QSpinBox()
            slider.setRange(0 if index % 2 == 0 else 1, limit - 1 if index % 2 == 0 else limit)
            spin.setRange(slider.minimum(), slider.maximum())
            slider.setValue(initial[index])
            spin.setValue(initial[index])
            slider.valueChanged.connect(spin.setValue)
            spin.valueChanged.connect(slider.setValue)
            row.addWidget(slider, 1)
            row.addWidget(spin)
            form.addRow(name, row)
            self.bounds.append((slider, spin))
            line = pg.InfiniteLine(pos=initial[index], angle=0 if index < 2 else 90, pen=pg.mkPen("#ffcc44", width=2))
            self.canvas.plot.addItem(line)
            self.lines.append(line)
            spin.valueChanged.connect(lambda value, i=index: self._bound_changed(i, value))
        self.enabled.toggled.connect(self._enabled_changed)
        self.frames = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.frames.setRange(0, preview["count"] - 1)
        self.frames.setValue(preview["index"])
        self.frames.valueChanged.connect(self.projectionRequested.emit)
        layout.addWidget(self.frames)
        self.status = QtWidgets.QLabel()
        layout.addWidget(self.status)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.show_projection(preview)
        self._enabled_changed(self.enabled.isChecked())

    def _bound_changed(self, index, value):
        partner = index ^ 1
        other = self.bounds[partner][1]
        if index % 2 == 0 and value >= other.value():
            other.setValue(value + 1)
        elif index % 2 == 1 and value <= other.value():
            other.setValue(value - 1)
        self.lines[index].setValue(value)

    def _enabled_changed(self, enabled):
        for (slider, spin), line in zip(self.bounds, self.lines):
            slider.setEnabled(enabled)
            spin.setEnabled(enabled)
            line.setVisible(enabled)

    def crop(self):
        return [spin.value() for _, spin in self.bounds] if self.enabled.isChecked() else None

    def show_projection(self, preview):
        self.canvas.set_image(preview["image"])
        self.status.setText(f"Source projection {preview['index'] + 1} / {preview['count']} · {preview['source_file']}")
