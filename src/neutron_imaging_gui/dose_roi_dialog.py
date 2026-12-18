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


class DoseRoiEditor(QtWidgets.QWidget):
    projectionRequested = QtCore.Signal(int)
    accepted = QtCore.Signal()
    rejected = QtCore.Signal()

    def __init__(self, preview, roi=None, parent=None):
        super().__init__(parent)
        self._medians = {}
        self._power_task = self._frame_task = None
        self.closed = False
        self.power = {}
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        outer.addWidget(split, 1)
        left = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(left)
        layout.setContentsMargins(0, 0, 0, 0)
        right = QtWidgets.QWidget()
        plots = QtWidgets.QVBoxLayout(right)
        plots.setContentsMargins(0, 0, 0, 0)
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([620, 360])
        split.setChildrenCollapsible(False)
        self.display = ComparisonDisplay(editable=True)
        self.display.diff_row.hide()
        layout.addWidget(self.display)
        self.canvas = ImageCanvas("Normalized transmission · before dose correction")
        self._spares = (ImageCanvas(), ImageCanvas())
        for spare in self._spares:
            spare.hide()
        layout.addWidget(self.canvas, 1)
        actions = QtWidgets.QHBoxLayout()
        self.draw = QtWidgets.QPushButton("Draw open-beam ROI")
        self.draw.clicked.connect(self.start_drawing)
        actions.addWidget(self.draw)
        note = QtWidgets.QLabel("Drag on the image, then scrub to check the sample stays outside the ROI.")
        note.setWordWrap(True)
        actions.addWidget(note, 1)
        layout.addLayout(actions)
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
        self.anchor = None
        self.rect = self.canvas.roi
        self.rect.addScaleHandle((0, 0), (1, 1))
        self.canvas.plot.viewport().installEventFilter(self)
        self.rect.sigRegionChanged.connect(self._rect_changed)
        scrub = QtWidgets.QHBoxLayout()
        scrub.addWidget(QtWidgets.QLabel("Projection"))
        self.frames = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.frames.setRange(0, preview["count"] - 1)
        self.frames.setValue(preview["index"])
        self.frames.valueChanged.connect(self.projectionRequested.emit)
        scrub.addWidget(self.frames, 1)
        self.position = QtWidgets.QSpinBox()
        self.position.setRange(1, preview["count"])
        self.position.setValue(preview["index"] + 1)
        self.position.setSuffix(f" / {preview['count']}")
        self.frames.valueChanged.connect(lambda i: self.position.setValue(i + 1))
        self.position.valueChanged.connect(lambda i: self.frames.setValue(i - 1))
        scrub.addWidget(self.position)
        layout.addLayout(scrub)
        self.trace = pg.PlotWidget(background="#0c0f13")
        self.trace.setTitle("Open beam", size="10pt")
        self.trace.setLabel("bottom", "Projection")
        self.trace.setLabel("left", "ROI median")
        self.trace.getAxis("left").setWidth(105)
        self.trace.addLine(y=1.0, pen=pg.mkPen("#f4bd61", style=QtCore.Qt.DashLine))
        self.curve = self.trace.plot([], [], pen=None, symbol="o", symbolSize=5, symbolBrush="#57c9bc")
        self.marker = self.trace.addLine(x=preview["index"] + 1, pen="#dddddd")
        plots.addWidget(self.trace, 1)
        self.power_plot = pg.PlotWidget(background="#0c0f13")
        self.power_plot.setLabel("bottom", "Projection")
        self.power_plot.getAxis("left").setWidth(105)
        self.power_plot.setXLink(self.trace)
        self.power_marker = self.power_plot.addLine(x=preview["index"] + 1, pen="#dddddd")
        self.trace.setXRange(.5, preview["count"] + .5, padding=0)
        self.trace.enableAutoRange(axis="y")
        plots.addWidget(self.power_plot, 1)
        self.power_note = QtWidgets.QLabel("Reading reactor power from projection TIFFs…")
        self.power_note.setTextFormat(QtCore.Qt.RichText)
        self.power_note.setWordWrap(True)
        plots.addWidget(self.power_note)
        for plot in (self.trace, self.power_plot):
            plot.showGrid(x=True, y=True, alpha=.2)
            plot.scene().sigMouseClicked.connect(lambda event, p=plot: self._jump(p, event))
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        outer.addWidget(self.status)
        buttons = self.buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.apply = buttons.button(QtWidgets.QDialogButtonBox.Ok)
        self.apply.setText("Use this ROI")
        self.apply.setProperty("primary", True)
        buttons.accepted.connect(self.accepted)
        buttons.rejected.connect(self.rejected)
        outer.addWidget(buttons)
        self._syncing = False
        self.show_projection(preview)
        if roi:
            self._place(x, y, x+w, y+h)
        else:
            self.start_drawing()

    def start_drawing(self):
        self.anchor = None
        self.canvas.set_roi_visible(False)
        self.canvas.plot.viewport().setCursor(QtCore.Qt.CrossCursor)
        self._medians.clear()
        self.curve.clear()
        self.apply.setEnabled(False)
        self.status.setText("Drag a rectangle in open beam or enter the prepared pixel coordinates.")

    def eventFilter(self, obj, event):
        from .radiography_dose import draw_rectangle
        return not self.closed and draw_rectangle(self, event)

    def _place(self, x, y, right, bottom):
        with QtCore.QSignalBlocker(self.rect):
            self.canvas.set_roi_visible(True)
            self.rect.setPos((x, y))
            self.rect.setSize((right-x, bottom-y))
        self._rect_changed()

    def commit(self):
        self._fields_changed()


    def _jump(self, plot, event):
        view = plot.getViewBox()
        if event.button() == QtCore.Qt.LeftButton and view.sceneBoundingRect().contains(event.scenePos()):
            self.frames.setValue(round(view.mapSceneToView(event.scenePos()).x()) - 1)

    def read_channels(self, window, files, channel):
        from .live_workspace import _Task
        from .dose_trend import projection_power

        def read(progress, cancel):
            return projection_power(files, channel, cancel)

        if self._power_task is not None:
            self._power_task.cancel.set()
        self.power = {}
        self.failed = None
        self.power_note.setTextFormat(QtCore.Qt.RichText)
        self.power_note.setText("Reading TIFF headers…")
        for curve in self.power_plot.listDataItems():
            self.power_plot.removeItem(curve)
        self.power_plot.setTitle("Reactor power" if channel == "auto" else "TIFF channel", size="10pt")
        self._power_task = _Task(read)
        task = self._power_task
        task.signals.finished.connect(
            lambda result, error: self._channels_ready(result, error) if self._power_task is task else None)
        window._load_pool.start(self._power_task)

    def _channels_ready(self, result, error):
        self._power_task = None
        if self.closed:
            return
        if error:
            self.power_note.setTextFormat(QtCore.Qt.PlainText)
            self.power_note.setText(str(error))
            return
        self.power, self.failed = result
        for i, (name, values) in enumerate(self.power.items()):
            color = ("#57c9bc", "#f4bd61", "#b99cef")[i % 3]
            self.power_plot.plot(np.arange(1, len(values)+1), values, name=name,
                                 pen=pg.mkPen(color, width=1.5), connect="finite",
                                 symbol="o", symbolSize=3, symbolBrush=color, symbolPen=None)
        self._show_readings()

    def _show_readings(self):
        if getattr(self, "failed", None) is None:
            return
        lines = []
        from html import escape
        for i, (name, values) in enumerate(self.power.items()):
            value = values[self._current["index"]]
            text = f"{value:.6g}" if np.isfinite(value) else "missing"
            color = ("#57c9bc", "#f4bd61", "#b99cef")[i % 3]
            lines.append(f'<span style="color:{color}">● {escape(name)}</span> {text} '
                         f'· {np.isfinite(values).sum()}/{len(values)}')
        if not lines:
            lines.append("No matching numeric field. Use Select power TIFF tag… to inspect this projection.")
        if self.failed:
            lines.append(f"{self.failed} unreadable TIFF headers")
        self.power_note.setText("<br>".join(lines))

    def stop(self):
        self.closed = True
        for task in (self._power_task, self._frame_task):
            if task is not None:
                task.cancel.set()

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
            self.canvas.plot.viewport().unsetCursor()
            if not self.canvas._roi_enabled:
                self._place(x, y, x+w, y+h)
                return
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
        self.marker.setPos(preview["index"] + 1)
        self.power_marker.setPos(preview["index"] + 1)
        self._show_readings()

    def _frame_title(self, preview):
        where = (f"{preview['name']}" if "name" in preview
                 else f"{preview.get('angle_deg', 0):.3f}°")
        return (f"Projection {preview['index'] + 1} / {preview['count']}"
                f" · {where} · pre-dose transmission")

    def _update_measure(self):
        preview = getattr(self, "_current", None)
        if preview is None or self.canvas.image is None:
            return
        if not self.canvas._roi_enabled:
            self.apply.setEnabled(False)
            return
        x, y, w, h = self._clamped(*self.roi())
        window = self.canvas.image[y:y + h, x:x + w]
        finite = window[np.isfinite(window)]
        self.apply.setEnabled(bool(self._frame_task is None and self.anchor is None and finite.size == window.size and np.median(finite) > 0))
        if finite.size != window.size:
            self.curve.clear()
            self.status.setText("ROI contains invalid transmission. Choose a different region.")
            return
        median = float(np.median(finite))
        spread = float(np.percentile(finite, 95) - np.percentile(finite, 5))
        self._medians[preview["index"]] = median
        index = np.array(sorted(self._medians))
        self.curve.setData(index + 1, [self._medians[i] for i in index])
        flags = []
        if not 0.8 <= median <= 1.2:
            flags.append("median far from 1 — is this open beam?")
        if spread > 0.1 * max(median, 1e-6):
            flags.append("large spread inside the ROI — specimen or edge may intrude")
        source = "saved flat-corrected checkpoint" if preview.get("saved") else "computed in memory"
        self.status.setText(
            f"ROI x={x}, y={y}, {w} × {h} px · median {median:.4f} · 5–95% spread {spread:.4f} · "
            f"{source}" + ("  ⚠ " + "; ".join(flags) if flags else "")
        )
