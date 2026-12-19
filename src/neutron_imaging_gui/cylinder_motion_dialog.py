"""Interactive cylinder tracking on prepared projection zero."""

import numpy as np
import pyqtgraph as pg
from qtpy import QtCore, QtWidgets


class CylinderMotionDialog(QtWidgets.QDialog):
    def __init__(self, parent, image, previous=None):
        super().__init__(parent)
        self.setWindowTitle("Track cylinder · horizontal motion")
        self.resize(720, 570)
        h, w = image.shape
        layout = QtWidgets.QVBoxLayout(self)
        info = QtWidgets.QLabel(
            "Drag the blue edges around both walls. Place the three yellow lines where "
            "both walls stay visible throughout the scan. One horizontal shift applies to all rows."
        )
        info.setWordWrap(True)
        layout.addWidget(info)
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Column · prepared pixels")
        self.plot.setLabel("left", "Row")
        self.plot.invertY()
        self.plot.setAspectLocked()
        self.plot.setMenuEnabled(False)
        layout.addWidget(self.plot, 1)
        item = pg.ImageItem(image, axisOrder="row-major")
        item.setRect(QtCore.QRectF(-0.5, -0.5, w, h))
        sample = image[:: max(1, h // 512), :: max(1, w // 512)]
        lo, hi = np.nanpercentile(sample, [0.5, 99.5])
        if hi > lo:
            item.setLevels((lo, hi))
        self.plot.addItem(item)
        self.plot.setRange(xRange=(0, w), yRange=(0, h), padding=0.03)
        self.fields = []
        self.lines = []
        controls = QtWidgets.QGridLayout()
        layout.addLayout(controls)
        defaults = previous or [
            round(0.39 * w),
            round(0.57 * w),
            round(0.4 * h),
            h // 2,
            round(0.55 * h),
        ]
        for i, title in enumerate(("Left", "Stop", "Row 1", "Row 2", "Row 3")):
            vertical = i < 2
            limit = w - 3 if vertical else h - 4
            field = QtWidgets.QSpinBox()
            field.setAccessibleName(title)
            field.setRange(3, limit)
            field.setKeyboardTracking(False)
            field.setValue(int(defaults[i]))
            field.setToolTip(
                ("First column in the band." if i == 0 else "First excluded column.")
                if vertical
                else "Center of a seven-row strip used for tracking."
            )
            self.fields.append(field)
            controls.addWidget(QtWidgets.QLabel(title), 0, i)
            controls.addWidget(field, 1, i)
            color = "#42b7ff" if vertical else "#ffd45e"
            line = pg.InfiniteLine(
                angle=90 if vertical else 0,
                movable=True,
                bounds=(3, limit),
                pos=field.value(),
                pen=pg.mkPen(color, width=2),
                hoverPen=pg.mkPen("w", width=3),
            )
            self.plot.addItem(line)
            self.lines.append(line)
            field.valueChanged.connect(line.setValue)
            line.sigPositionChanged.connect(
                lambda marker, box=field: box.setValue(round(marker.value()))
            )
            line.sigPositionChangeFinished.connect(
                lambda marker, box=field: marker.setValue(box.value())
            )
        self.note = QtWidgets.QLabel()
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        actions = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        self.run = actions.addButton("Track cylinder", QtWidgets.QDialogButtonBox.AcceptRole)
        self.run.setDefault(True)
        actions.accepted.connect(self.accept)
        actions.rejected.connect(self.reject)
        layout.addWidget(actions)
        for field in self.fields:
            field.valueChanged.connect(self.validate)
        self.validate()

    def selection(self):
        return [field.value() for field in self.fields]

    def validate(self):
        left, stop, *rows = self.selection()
        message = (
            "Choose a band at least 12 columns wide."
            if stop - left < 12
            else "Choose three different rows."
            if len(set(rows)) < 3
            else ""
        )
        self.run.setEnabled(not message)
        self.note.setText(
            message
            or f"Projection 0 · {stop - left} columns · stop excluded · requires at least 180° of ordered views."
        )
