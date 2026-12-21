"""Lazy inspection of saved slabs and selection of the output footprint."""

from pathlib import Path

import numpy as np
from qtpy import QtCore, QtWidgets

from .workspace_widgets import ImageCanvas


class ReconstructionOutputCropDialog(QtWidgets.QDialog):
    def __init__(self, width, crop, preview, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Reconstruction output crop")
        self.resize(720, 700)
        self.width = width
        self.stride = max(1, (width + 767) // 768)
        size = (width + self.stride - 1) // self.stride
        layout = QtWidgets.QVBoxLayout(self)
        self.canvas = ImageCanvas("Reconstructed axial preview" if preview is not None else "Reconstruction grid")
        array = preview[::self.stride, ::self.stride] if preview is not None else np.zeros((size, size), np.uint8)
        self.canvas.set_image(array)
        self.canvas.set_roi_visible(True, "crop")
        self.canvas.roi.addScaleHandle((0, 0), (1, 1))
        self.canvas.roi.sigRegionChangeFinished.connect(self._roi_changed)
        layout.addWidget(self.canvas, 1)
        form = QtWidgets.QFormLayout()
        layout.addLayout(form)
        self.fields = []
        for i, title in enumerate(("Y start", "Y stop", "X start", "X stop")):
            field = QtWidgets.QSpinBox()
            field.setRange(i % 2, width - 1 + i % 2)
            field.setAccessibleName(title)
            form.addRow(title, field)
            field.valueChanged.connect(lambda _value, edge=i: self._field_changed(edge))
            self.fields.append(field)
        reset = QtWidgets.QPushButton("Use full width")
        reset.clicked.connect(lambda: self._set_bounds([0, width, 0, width]))
        form.addRow(reset)
        note = QtWidgets.QLabel("Stop bounds are exclusive. The crop reduces saved data size.")
        layout.addWidget(note)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        valid = crop and 0 <= crop[0] < crop[1] <= width and 0 <= crop[2] < crop[3] <= width
        self._set_bounds(crop if valid else [0, width, 0, width])

    def crop(self):
        bounds = [field.value() for field in self.fields]
        return None if bounds == [0, self.width, 0, self.width] else bounds

    def _set_bounds(self, bounds):
        for field, value in zip(self.fields, bounds):
            with QtCore.QSignalBlocker(field):
                field.setValue(value)
        self._sync_roi()

    def _field_changed(self, edge):
        other = self.fields[edge ^ 1]
        value = self.fields[edge].value()
        if (edge % 2 == 0 and value >= other.value()) or (edge % 2 == 1 and value <= other.value()):
            with QtCore.QSignalBlocker(other):
                other.setValue(value + (1 if edge % 2 == 0 else -1))
        self._sync_roi()

    def _sync_roi(self):
        y0, y1, x0, x1 = (field.value() / self.stride for field in self.fields)
        with QtCore.QSignalBlocker(self.canvas.roi):
            self.canvas.roi.setPos((x0, y0))
            self.canvas.roi.setSize((x1 - x0, y1 - y0))

    def _roi_changed(self):
        x, y, width, height = self.canvas.roi_bounds()
        y0, x0 = min(y * self.stride, self.width - 1), min(x * self.stride, self.width - 1)
        y1 = max(y0 + 1, min((y + height) * self.stride, self.width))
        x1 = max(x0 + 1, min((x + width) * self.stride, self.width))
        self._set_bounds((y0, y1, x0, x1))


class RunningSlicesDialog(QtWidgets.QDialog):
    """Read one plane from the committed slabs of the selected attempt."""

    def __init__(self, run_dir, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Reconstruction slices as they finish")
        self.resize(760, 740)
        self.root = Path(run_dir) / "checkpoints"
        self._blocks = ()
        layout = QtWidgets.QVBoxLayout(self)
        self.canvas = ImageCanvas("Waiting for a saved slab")
        layout.addWidget(self.canvas, 1)
        self.latest = QtWidgets.QCheckBox("Follow newest slice")
        self.latest.setChecked(True)
        self.latest.toggled.connect(lambda follow: self.row.setValue(self.row.maximum()) if follow else None)
        layout.addWidget(self.latest)
        self.row = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.row.setAccessibleName("Committed axial slice")
        self.row.valueChanged.connect(self._show_slice)
        self.row.sliderPressed.connect(lambda: self.latest.setChecked(False))
        layout.addWidget(self.row)

    def update_blocks(self, blocks):
        blocks = tuple(tuple(block) for block in blocks)
        if blocks == self._blocks:
            return
        self._blocks = blocks
        if blocks:
            with QtCore.QSignalBlocker(self.row):
                self.row.setRange(blocks[0][1], blocks[-1][2] - 1)
                if self.latest.isChecked():
                    self.row.setValue(self.row.maximum())
            self._show_slice(self.row.value())

    def _show_slice(self, index):
        from neutron_imaging_tools.workflow import StageStore

        stage = next(((name, start) for name, start, stop in self._blocks if start <= index < stop), None)
        if stage is None or not self.root.is_dir():
            self.canvas.set_image(None, f"Axial slice {index} unavailable")
            return
        name, start = stage
        try:
            volume = StageStore(self.root).open_stage(name)["volume"]
            step = max(1, (max(volume.shape[1:]) + 1023) // 1024)
            self.canvas.set_image(volume[index - start, ::step, ::step], f"Axial slice {index}")
        except (ValueError, KeyError, IndexError, OSError):
            self.canvas.set_image(None, "Saved slice unavailable")
