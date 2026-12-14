"""Open-beam dose ROI editor on normalized (pre-dose) transmission.

Mirrors the detector-crop editor: scrub every selected projection to confirm
the rectangle stays in open beam at all angles. Coordinates are prepared
(cropped and binned) detector pixels; the ROI applies after flat/dark
normalization, which is why it is placed on transmission, not raw counts.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from qtpy import QtCore, QtWidgets

from .comparison_display import ComparisonDisplay
from .workspace_widgets import ImageCanvas


class DoseRoiDialog(QtWidgets.QDialog):
    projectionRequested = QtCore.Signal(int)

    # Wording differs per mode; geometry and behavior are identical.
    TOMOGRAPHY = {
        "title": "Open-beam dose ROI · inspect every projection",
        "item": "Projection",
        "note": ("Prepared detector pixels (after crop and binning). Place the rectangle in open beam: "
                 "transmission ≈ 1 and no specimen, holder or detector edge at any angle. "
                 "Scrub all projections; the plot shows the ROI median at each one you visit."),
    }
    RADIOGRAPHY = {
        "title": "Open-beam dose ROI · inspect every sample group",
        "item": "Sample group",
        "note": ("Detector pixels of the displayed (cropped) image. Place the rectangle in open beam: "
                 "transmission ≈ 1 and no specimen or holder in any sample group. "
                 "Step through the groups; the plot shows the ROI median for each one you visit."),
    }

    def __init__(self, preview, roi=None, parent=None, *, text=None):
        super().__init__(parent)
        self.text = text or self.TOMOGRAPHY
        self.setWindowTitle(self.text["title"])
        self.resize(1000, 820)
        self._medians = {}
        layout = QtWidgets.QVBoxLayout(self)
        self.display = ComparisonDisplay()
        self.display.diff_row.hide()
        layout.addWidget(self.display)
        self.canvas = ImageCanvas("Normalized transmission · before dose correction")
        self._spares = (ImageCanvas(), ImageCanvas())
        for spare in self._spares:
            spare.hide()
        layout.addWidget(self.canvas, 1)
        note = QtWidgets.QLabel(self.text["note"])
        note.setWordWrap(True)
        note.setProperty("muted", True)
        layout.addWidget(note)
        height, width = preview["image"].shape
        x, y, w, h = roi or (max(0, width // 40), max(0, height // 40),
                             max(4, width // 12), max(4, height // 12))
        self.fields = {}
        grid = QtWidgets.QGridLayout()
        for index, (key, title, value, limit) in enumerate((
            ("x", "X start", x, width - 1), ("y", "Y start", y, height - 1),
            ("w", "Width", w, width), ("h", "Height", h, height),
        )):
            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            spin = QtWidgets.QSpinBox()
            low = 1 if key in ("w", "h") else 0
            for control in (slider, spin):
                control.setRange(low, limit)
                control.setValue(int(value))
            slider.valueChanged.connect(spin.setValue)
            spin.valueChanged.connect(slider.setValue)
            spin.valueChanged.connect(self._fields_changed)
            row, column = divmod(index, 2)
            grid.addWidget(QtWidgets.QLabel(title), row, 3 * column)
            grid.addWidget(slider, row, 3 * column + 1)
            grid.addWidget(spin, row, 3 * column + 2)
            self.fields[key] = spin
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(4, 1)
        layout.addLayout(grid)
        self.rect = pg.RectROI((x, y), (w, h), pen=pg.mkPen("#f4bd61", width=2),
                               movable=True, resizable=True, removable=False)
        self.rect.addScaleHandle((0, 0), (1, 1))
        self.canvas.plot.addItem(self.rect)
        self.rect.sigRegionChanged.connect(self._rect_changed)
        scrub = QtWidgets.QHBoxLayout()
        scrub.addWidget(QtWidgets.QLabel(self.text["item"]))
        self.frames = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.frames.setRange(0, preview["count"] - 1)
        self.frames.setValue(preview["index"])
        self.frames.valueChanged.connect(self.projectionRequested.emit)
        scrub.addWidget(self.frames, 1)
        layout.addLayout(scrub)
        self.trace = pg.PlotWidget(background="#0c0f13")
        self.trace.setMaximumHeight(120)
        self.trace.setLabel("bottom", self.text["item"] + " index")
        self.trace.setLabel("left", "ROI median")
        self.trace.addLine(y=1.0, pen=pg.mkPen("#f4bd61", style=QtCore.Qt.DashLine))
        self.curve = self.trace.plot([], [], pen=None, symbol="o", symbolSize=5, symbolBrush="#57c9bc")
        self.marker = self.trace.addLine(x=preview["index"], pen="#dddddd")
        layout.addWidget(self.trace)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.button(QtWidgets.QDialogButtonBox.Ok).setText("Use this ROI")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._syncing = False
        self.show_projection(preview)

    # -- ROI geometry --------------------------------------------------------------
    def roi(self):
        return [self.fields[k].value() for k in ("x", "y", "w", "h")]

    def _clamped(self, x, y, w, h):
        if self.canvas.image is None:
            return x, y, w, h
        height, width = self.canvas.image.shape
        x, y = min(max(0, x), width - 1), min(max(0, y), height - 1)
        return x, y, max(1, min(w, width - x)), max(1, min(h, height - y))

    def _fields_changed(self, *_, keep_trace=False):
        if self._syncing:
            return
        x, y, w, h = self._clamped(*self.roi())
        self._syncing = True
        try:
            for key, value in zip(("x", "y", "w", "h"), (x, y, w, h)):
                self.fields[key].setValue(value)
            self.rect.setPos((x, y), finish=False)
            self.rect.setSize((w, h), finish=False)
        finally:
            self._syncing = False
        if not keep_trace:
            self._medians.clear()  # A different ROI invalidates earlier medians.
        self._update_measure()

    def _rect_changed(self, *_):
        if self._syncing:
            return
        pos, size = self.rect.pos(), self.rect.size()
        x, y, w, h = self._clamped(int(round(pos.x())), int(round(pos.y())),
                                   int(round(size.x())), int(round(size.y())))
        self._syncing = True
        try:
            for key, value in zip(("x", "y", "w", "h"), (x, y, w, h)):
                self.fields[key].setValue(value)
        finally:
            self._syncing = False
        self._medians.clear()
        self._update_measure()

    # -- projections -----------------------------------------------------------------
    def show_projection(self, preview):
        self._current = preview
        image = np.asarray(preview["image"], np.float32)
        self.display.set_images((self.canvas, *self._spares), image, image, None,
                                titles=(self._frame_title(preview), "", ""), comparable=False)
        self._fields_changed(keep_trace=True)
        self.marker.setPos(preview["index"])

    def _frame_title(self, preview):
        where = (f"{preview['name']}" if "name" in preview
                 else f"{preview.get('angle_deg', 0):.3f}°")
        return (f"{self.text['item']} {preview['index'] + 1} / {preview['count']}"
                f" · {where} · pre-dose transmission")

    def _update_measure(self):
        preview = getattr(self, "_current", None)
        if preview is None or self.canvas.image is None:
            return
        x, y, w, h = self._clamped(*self.roi())
        window = self.canvas.image[y:y + h, x:x + w]
        finite = window[np.isfinite(window)]
        if not finite.size:
            self.status.setText("ROI has no finite transmission.")
            return
        median = float(np.median(finite))
        spread = float(np.percentile(finite, 95) - np.percentile(finite, 5))
        self._medians[preview["index"]] = median
        index = np.array(sorted(self._medians))
        self.curve.setData(index, [self._medians[i] for i in index])
        flags = []
        if not 0.8 <= median <= 1.2:
            flags.append("median far from 1 — is this open beam?")
        if spread > 0.1 * max(median, 1e-6):
            flags.append("large spread inside the ROI — specimen or edge may intrude")
        source = "saved flat-corrected checkpoint" if preview.get("saved") else "computed in memory"
        self.status.setText(
            f"ROI x={x}, y={y}, {w} × {h} px · median {median:.4f} · 5–95% spread {spread:.4f} · "
            f"{source}" + ("  ⚠ " + "; ".join(flags) if flags else "  ✓ looks like open beam")
        )
