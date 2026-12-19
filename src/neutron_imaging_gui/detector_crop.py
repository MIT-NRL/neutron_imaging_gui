"""Native detector bounds for the inline tomography Crop tab."""

from qtpy import QtCore, QtWidgets


class DetectorBounds(QtWidgets.QWidget):
    """Keep the native-pixel rectangle and its half-open bounds in sync."""

    def __init__(self):
        super().__init__()
        self.canvas = None
        self.sampling = (1, 1, 0)
        self.fields = []
        form = QtWidgets.QGridLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        for col, title in enumerate(("Start", "Stop"), 1):
            form.addWidget(QtWidgets.QLabel(title), 0, col)
        for axis, row in (("X", 1), ("Y", 2)):
            form.addWidget(QtWidgets.QLabel(axis), row, 0)
            for col, name in enumerate(("start", "stop"), 1):
                field = QtWidgets.QSpinBox()
                field.setAccessibleName(f"Detector crop {axis} {name}")
                field.setKeyboardTracking(False)
                field.setToolTip(
                    "First included pixel (zero-based)." if col == 1 else "First excluded pixel."
                )
                index = len(self.fields)
                field.valueChanged.connect(lambda _, i=index: self._edit(i))
                self.fields.append(field)
                form.addWidget(field, row, col)
        self.size_note = QtWidgets.QLabel()
        self.size_note.setWordWrap(True)
        form.addWidget(self.size_note, 3, 0, 1, 3)
        self.setEnabled(False)

    def bind(self, canvas):
        self.canvas = canvas
        canvas.roiChanged.connect(self._sync)

    def set_sampling(self, bx, by, views):
        self.sampling = bx, by, views
        if self.canvas.image is not None:
            self._sync(self.canvas.roi_bounds())

    def _sync(self, bounds):
        if self.canvas.image is None:
            return
        h, w = self.canvas.image.shape
        x, y, width, height = bounds
        for i, (field, value, limit) in enumerate(
            zip(self.fields, (x, x + width, y, y + height), (w, w, h, h))
        ):
            with QtCore.QSignalBlocker(field):
                field.setRange(i % 2, limit - 1 + i % 2)
                field.setValue(value)
        bx, by, views = self.sampling
        nx, ny = width // bx, height // by
        size = nx * ny * views * 4 / 1024**2
        estimate = f"{size:.1f} MiB" if size < 1024 else f"{size / 1024:.2f} GiB"
        self.size_note.setText(
            f"Selection · {width} × {height} px\nAfter binning · {nx} × {ny} px\n"
            + (
                f"One float32 stack · {estimate}"
                if min(nx, ny) >= 2
                else "Select at least 2 × 2 binned pixels."
            )
        )
        self.size_note.setToolTip(
            "Selected projections only. Peak RAM also depends on processing buffers and cached steps."
        )

    def _edit(self, index):
        values = [field.value() for field in self.fields]
        start = index - index % 2
        if values[start] >= values[start + 1]:
            values[index ^ 1] = values[index] + (1 if index % 2 == 0 else -1)
        self.set_rectangle(*values)

    def set_rectangle(self, x0, x1, y0, y1):
        roi = self.canvas.roi
        with QtCore.QSignalBlocker(roi):
            roi.setSize((x1 - x0, y1 - y0))
            roi.setPos((x0, y0))
        self._sync(self.canvas.roi_bounds())
