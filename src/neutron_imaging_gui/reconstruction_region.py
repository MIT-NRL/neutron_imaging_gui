"""Projection locator for the returned slices and their reconstruction padding."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from qtpy import QtWidgets

from .workspace_widgets import COLORS, ImageCanvas


class DetectorSlabPreview(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.canvas = ImageCanvas("Prepared projection 1")
        self.canvas.setAccessibleName("Detector rows and padding on projection")
        self.canvas.setMinimumHeight(130)
        self.canvas.readout_label.hide()
        self.canvas.setToolTip(
            "Prepared detector grid. Teal marks the returned rows. Each padding band "
            "matches a variant, from left to right. Padding is clipped at the valid bounds."
        )
        layout.addWidget(self.canvas, 1)
        self.caption = QtWidgets.QLabel()
        self.caption.setProperty("muted", True)
        self.caption.setWordWrap(True)
        layout.addWidget(self.caption)
        self._projection = None
        self._stride = 1
        self._region = None
        self._core = self._rectangle(COLORS["teal"], z=11)
        self._padding = []
        self.hide()

    def _rectangle(self, color, *, z=10):
        item = QtWidgets.QGraphicsRectItem()
        item.setPen(pg.mkPen(color, width=1.5))
        brush = pg.mkColor(color)
        brush.setAlpha(60)
        item.setBrush(pg.mkBrush(brush))
        item.setZValue(z)
        self.canvas.view_box.addItem(item, ignoreBounds=True)
        item.hide()
        return item

    def set_projection(self, projection):
        if projection is self._projection:
            return
        self._projection = projection
        self._region = None
        self.setVisible(projection is not None)
        if projection is None:
            self.canvas.set_image(None)
            return
        self._stride = max(1, (max(projection.shape) + 383) // 384)
        step = self._stride
        self.canvas.set_image(np.ascontiguousarray(projection[::step, ::step]), reset=True)

    def set_region(self, bounds, first, count, padding, *, first_variant=1):
        if self._projection is None:
            return
        region = (bounds, first, count, tuple(padding), first_variant)
        if region == self._region:
            return
        self._region = region
        stop = first + count
        valid = bounds[0] <= first < stop <= bounds[1]
        self._core.setVisible(valid)
        for pair in self._padding:
            for item in pair:
                item.hide()
        if not valid:
            self.caption.setText("No fully supported detector rows.")
            return

        stride = self._stride
        width = self._projection.shape[1] / stride
        self._core.setRect(0, first / stride, width, count / stride)
        rows = f"Row {first}" if count == 1 else f"Rows {first}–{stop - 1}"
        details = []
        if any(padding):
            lane = width / len(padding)
            for index, pad in enumerate(padding):
                if index >= len(self._padding):
                    colors = (COLORS["amber"], COLORS["violet"], COLORS["blue"], COLORS["red"])
                    self._padding.append(tuple(self._rectangle(colors[index % len(colors)]) for _ in range(2)))
                before = min(pad, first - bounds[0])
                after = min(pad, bounds[1] - stop)
                for item, edge, size in zip(self._padding[index], (first - before, stop), (before, after)):
                    item.setRect(index * lane, edge / stride, lane, size / stride)
                    item.setVisible(size > 0)
                details.append(f"Variant {first_variant + index:02d} {before}/{after}")
        caption = rows
        if details:
            caption += " · Padding above/below " + " · ".join(details)
        self.caption.setText(caption)
