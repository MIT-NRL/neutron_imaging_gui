"""Two-material contrast measurement on saved reconstruction slices."""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from qtpy import QtCore, QtWidgets

from .workspace_widgets import COLORS, ImageCanvas, plot_widget


def _material_stats(image, bounds):
    x0, y0, x1, y1 = bounds
    values = image[y0:y1, x0:x1]
    values = values[np.isfinite(values)]
    if not values.size:
        return np.nan, np.nan
    median = float(np.median(values))
    return median, 1.4826 * float(np.median(np.abs(values - median)))


class ReconstructionROIDialog(QtWidgets.QDialog):
    """Estimate TV delta from two fixed regions on a saved baseline."""

    def __init__(self, payload, parent=None):
        super().__init__(parent)
        self.rows = tuple(payload["rows"])
        self.images = tuple(np.asarray(image) for image in payload["images"])
        if not self.rows or len(self.rows) != len(self.images):
            raise ValueError("This variant has no saved slices to measure.")
        shape = self.images[0].shape
        if len(shape) != 2 or not all(shape) or any(image.shape != shape for image in self.images):
            raise ValueError("The saved reconstruction slices must share a nonempty image grid.")
        self.units = payload.get("units") or (
            "mm⁻¹" if str(payload.get("backend", "")).lower() == "leap" else "pixel⁻¹"
        )
        self.suggested_delta = None
        self.setWindowTitle("Estimate TV delta")
        self.resize(850, 725)
        layout = QtWidgets.QVBoxLayout(self)
        instructions = QtWidgets.QLabel(
            "Place each box inside a different material. Each box measures the median of "
            "the reconstructed values inside it on each saved slice. Scrub the slices "
            "to check that both boxes stay within their materials."
        )
        instructions.setWordWrap(True)
        layout.addWidget(instructions)

        self.canvas = ImageCanvas()
        layout.addWidget(self.canvas, 1)
        height, width = shape
        colors = (COLORS["amber"], COLORS["teal"])
        dx, dy = max(1, width // 7), max(1, height // 7)
        positions = ((width // 4, height // 3), (width * 5 // 8, height // 3))
        self.rois = []
        for index, (color, (x, y)) in enumerate(zip(colors, positions), 1):
            roi = pg.RectROI(
                (x, y), (min(dx, width - x), min(dy, height - y)),
                maxBounds=QtCore.QRectF(0, 0, width, height),
                pen=pg.mkPen(color, width=2), hoverPen=pg.mkPen(color, width=3),
                translateSnap=True, scaleSnap=True,
            )
            roi.setToolTip(f"Material {index}")
            roi.addScaleHandle((0, 0), (1, 1))
            roi.sigRegionChangeFinished.connect(self._measure)
            self.canvas.view_box.addItem(roi, ignoreBounds=True)
            self.rois.append(roi)

        scrub = QtWidgets.QHBoxLayout()
        self.slice_label = QtWidgets.QLabel()
        self.slice_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slice_slider.setAccessibleName("Saved detector row")
        self.slice_slider.setRange(0, len(self.rows) - 1)
        self.slice_slider.setEnabled(len(self.rows) > 1)
        self.slice_slider.valueChanged.connect(self._show_slice)
        scrub.addWidget(self.slice_label)
        scrub.addWidget(self.slice_slider, 1)
        layout.addLayout(scrub)

        self.trace = plot_widget(
            "Median and robust spread across saved slices", "Detector row", f"Intensity ({self.units})",
        )
        self.trace.setToolTip("Bars show ±1.4826 times the median absolute deviation inside each box.")
        self.trace.addLegend(offset=(10, 5))
        self.curves = []
        self.spread_bars = []
        for index, color in enumerate(colors, 1):
            self.curves.append(self.trace.plot(
                name=f"Material {index}", pen=pg.mkPen(color, width=1.5),
                symbol="o", symbolSize=6, symbolPen=None, symbolBrush=color,
            ))
            spread = pg.ErrorBarItem(pen=pg.mkPen(color))
            self.trace.addItem(spread)
            self.spread_bars.append(spread)
        self.row_marker = self.trace.addLine(x=self.rows[0], pen=pg.mkPen(COLORS["muted"]))
        layout.addWidget(self.trace)

        self.measurement_label = QtWidgets.QLabel()
        self.measurement_label.setWordWrap(True)
        self.suggestion_label = QtWidgets.QLabel()
        self.suggestion_label.setWordWrap(True)
        layout.addWidget(self.measurement_label)
        layout.addWidget(self.suggestion_label)

        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        self.use_button = buttons.addButton("Use suggested delta", QtWidgets.QDialogButtonBox.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.canvas.set_image(self.images[0], "Baseline reconstruction")
        self._levels = self.canvas.image_item.getLevels()
        self._measure()
        self._show_slice(0)

    def _bounds(self, roi):
        height, width = self.images[0].shape
        x, y = roi.pos()
        dx, dy = roi.size()
        return (
            max(0, min(width, math.floor(x))), max(0, min(height, math.floor(y))),
            max(0, min(width, math.ceil(x + dx))), max(0, min(height, math.ceil(y + dy))),
        )

    def _measure(self, *_):
        rows = np.asarray(self.rows)
        self._measurements = []
        for roi, curve, bars in zip(self.rois, self.curves, self.spread_bars):
            bounds = self._bounds(roi)
            median, spread = np.asarray([_material_stats(image, bounds) for image in self.images]).T
            self._measurements.append((median, spread))
            curve.setData(rows, median)
            finite = np.isfinite(median) & np.isfinite(spread)
            bars.setData(x=rows[finite], y=median[finite], top=spread[finite], bottom=spread[finite])
        (first, _), (second, _) = self._measurements
        shared = np.isfinite(first) & np.isfinite(second)
        contrast = float(np.median(np.abs(first[shared] - second[shared]))) if np.any(shared) else 0.0
        self.suggested_delta = contrast / 20 if contrast > 0 and math.isfinite(contrast) else None
        self.use_button.setEnabled(self.suggested_delta is not None)
        count = np.count_nonzero(shared)
        self.suggestion_label.setText(
            f"Median contrast across {count} saved {'slice' if count == 1 else 'slices'} "
            f"is {contrast:.5g} {self.units}. "
            f"Suggested delta = median contrast ÷ 20 = {self.suggested_delta:.5g} {self.units}."
            if self.suggested_delta is not None
            else "Place the boxes inside two materials with measurable contrast to suggest a delta."
        )
        self._show_measurement(self.slice_slider.value())

    def _show_measurement(self, index):
        entries = []
        slice_medians = []
        for material, (medians, spreads) in enumerate(self._measurements, 1):
            median, spread = medians[index], spreads[index]
            slice_medians.append(median)
            reading = (
                f"median {median:.5g} {self.units}, spread {spread:.4g} {self.units}"
                if np.isfinite(median) else "no finite pixels"
            )
            entries.append(f"Material {material} · {reading}")
        first, second = slice_medians
        if np.isfinite(first) and np.isfinite(second):
            entries.append(f"This slice's contrast {abs(first - second):.5g} {self.units}")
        self.measurement_label.setText("  |  ".join(entries))

    def _show_slice(self, index):
        row = self.rows[index]
        self.canvas.set_image(self.images[index], "Baseline reconstruction", levels=self._levels)
        self.slice_label.setText(f"Detector row {row}  ·  slice {index + 1} of {len(self.rows)}")
        self.row_marker.setValue(row)
        self._show_measurement(index)

    def accept(self):
        if self.suggested_delta is not None:
            super().accept()
