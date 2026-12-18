"""In-place open-beam selection on pre-dose radiographs."""

import numpy as np
import pyqtgraph as pg
from qtpy import QtCore, QtWidgets


from .workspace_widgets import COLORS, plot_widget


class DosePlot(QtWidgets.QWidget):
    """Native transmission medians and optional TIFF readbacks on a second axis."""

    def __init__(self, panel):
        super().__init__()
        self.panel = panel
        self.data = None
        self.choices = {}
        self.active = set()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(1)
        self.legend = QtWidgets.QHBoxLayout()
        layout.addLayout(self.legend)
        self.before = QtWidgets.QLabel("● Before")
        self.after = QtWidgets.QLabel("● After")
        self.before.setStyleSheet(f"color: {COLORS['blue']}")
        self.after.setStyleSheet(f"color: {COLORS['teal']}")
        self.legend.addWidget(self.before)
        self.legend.addWidget(self.after)
        self.legend.addStretch()
        self.note = QtWidgets.QLabel()
        self.note.setProperty("muted", True)
        self.legend.addWidget(self.note)
        self.plot = plot_widget(x_label="Sample group", y_label="Transmission")
        self.plot.setToolTip("Full-resolution median transmission. Click a group to inspect it.")
        layout.addWidget(self.plot)
        item = self.plot.getPlotItem()
        self.primary = item.getViewBox()
        self.secondary = pg.ViewBox(enableMenu=False)
        item.scene().addItem(self.secondary)
        item.getAxis("right").linkToView(self.secondary)
        self.secondary.setXLink(self.primary)
        self.secondary.setMouseEnabled(x=False, y=False)
        self.primary.sigResized.connect(self._align)
        self.plot.scene().sigMouseClicked.connect(self._pick)
        self.marker = pg.InfiniteLine(angle=90, pen=pg.mkPen(COLORS["muted"], style=QtCore.Qt.DashLine))
        self.plot.addItem(self.marker, ignoreBounds=True)
        self.curves = [self._curve(self.plot, COLORS[key]) for key in ("blue", "teal")]
        self.hide()

    def sizeHint(self):
        return QtCore.QSize(350, 145)

    def _curve(self, view, color):
        curve = pg.PlotDataItem(pen=pg.mkPen(color, width=1.8), symbol="o", symbolSize=6,
                                symbolBrush=color, symbolPen=None, connect="finite")
        view.addItem(curve)
        return curve

    def _align(self):
        self.secondary.setGeometry(self.primary.sceneBoundingRect())
        self.secondary.linkedViewChanged(self.primary, self.secondary.XAxis)

    def _pick(self, event):
        if (not self.data or self.panel._busy or event.button() != QtCore.Qt.LeftButton
                or not self.primary.sceneBoundingRect().contains(event.scenePos())):
            return
        index = round(self.primary.mapSceneToView(event.scenePos()).x()) - 1
        if 0 <= index < len(self.data.groups):
            self.panel.slider.setValue(index)

    def display(self, data, group):
        if data is None or group not in data.groups:
            self.hide()
            return
        self.show()
        index = data.groups.index(group)
        self.marker.setValue(index + 1)
        if data is not self.data:
            self.data = data
            count = len(data.groups)
            self.x = np.arange(1, count + 1)
            self.curves[0].setData(self.x, data.before)
            self.curves[1].setVisible(data.after is not None)
            self.after.setVisible(data.after is not None)
            if data.after is not None:
                self.curves[1].setData(self.x, data.after)
            self.primary.setXRange(.65, count + .35, padding=0)
            self.primary.enableAutoRange(axis="y")
            self.plot.getAxis("bottom").setTickSpacing(major=max(1, int(np.ceil(count/14))), minor=1)
            if set(self.choices) != set(data.power) or getattr(self, "channel", None) != data.channel:
                self.channel = data.channel
                for check, curve in self.choices.values():
                    check.deleteLater()
                    self.secondary.removeItem(curve)
                self.choices.clear()
                for i, key in enumerate(sorted(data.power)):
                    color = COLORS[("amber", "violet", "red")[i % 3]]
                    check = QtWidgets.QCheckBox(key)
                    check.setStyleSheet(f"color: {color}")
                    check.setToolTip("Mean of available TIFF readings per group, on the right axis.")
                    check.setChecked(data.channel != "auto" or key in self.active)
                    self.legend.addWidget(check)
                    self.choices[key] = check, self._curve(self.secondary, color)
                    check.toggled.connect(self._power)
            self._power()
        self._align()
        self.before.setText(f"● Before {data.before[index]:.5g}")
        if data.after is not None:
            self.after.setText(f"● After {data.after[index]:.5g}")
        if data.channel == "auto":
            note = "Power PVs" if data.power else "No labeled reactor power · See Dataset → TIFF tags"
        else:
            note = "TIFF channel" if data.power else f"Missing or nonnumeric · {data.channel}"
        self.note.setText(f"{len(data.errors)} invalid ROI(s)" if data.errors else note)
        self.note.setToolTip("\n".join(f"{name} · {msg}" for name, msg in data.errors.items()))
        for key, (check, _) in self.choices.items():
            value = data.power[key][index]
            check.setText(f"{key} {value:.5g}" if np.isfinite(value) else f"{key} —")

    def _power(self, *_):
        self.active = {key for key, (check, _) in self.choices.items() if check.isChecked()}
        self.plot.getPlotItem().showAxis("right", bool(self.active))
        if self.active:
            self.plot.setLabel("right", "Power PV" if self.data.channel == "auto" else "TIFF value")
        for key, (_, curve) in self.choices.items():
            curve.setVisible(key in self.active)
            curve.setData(self.x, self.data.power[key])
        self.secondary.enableAutoRange(axis="y")
        self._align()


def draw_rectangle(editor, event):
    """Draw an inclusive pixel rectangle on either open-beam canvas."""
    kind = event.type()
    if kind not in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.MouseMove,
                    QtCore.QEvent.MouseButtonRelease):
        return False
    if editor.anchor is None:
        if (kind != QtCore.QEvent.MouseButtonPress or event.button() != QtCore.Qt.LeftButton
                or editor.canvas.roi.isVisible()):
            return False
    point = editor.canvas.view_box.mapSceneToView(editor.canvas.plot.mapToScene(event.pos()))
    h, w = editor.canvas.image.shape
    x, y = min(w-1, max(0, int(point.x()))), min(h-1, max(0, int(point.y())))
    if editor.anchor is None:
        if not (0 <= point.x() < w and 0 <= point.y() < h):
            return False
        editor.anchor = x, y
    ax, ay = editor.anchor
    editor._place(min(x, ax), min(y, ay), max(x, ax)+1, max(y, ay)+1)
    if kind == QtCore.QEvent.MouseButtonRelease:
        editor.anchor = None
        editor.canvas.plot.viewport().unsetCursor()
        editor.commit()
    return True

class DoseEditor(QtCore.QObject):
    """Draw in preview coordinates, save native detector [x, y, width, height]."""

    def __init__(self, panel):
        super().__init__(panel.page)
        self.panel = panel
        self.window = panel.window
        self.trend = None
        self.chart = DosePlot(panel)
        self.canvas = panel.canvases[0]
        self.grid = None
        self.anchor = None
        self.row = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(self.row)
        layout.setContentsMargins(0, 0, 0, 0)
        self.individual = QtWidgets.QCheckBox("This group only")
        self.individual.setToolTip("Override the shared rectangle for this group. Uncheck to restore it.")
        self.individual.toggled.connect(self._change_scope)
        self.reset = QtWidgets.QPushButton("Use shared ROI for all")
        self.reset.clicked.connect(self._reset)
        self.statistics = QtWidgets.QLabel()
        self.statistics.setWordWrap(True)
        layout.addWidget(self.individual)
        layout.addWidget(self.reset)
        layout.addWidget(self.statistics, 1)
        self.canvas.plot.viewport().installEventFilter(self)
        self.canvas.roi.sigRegionChangeFinished.connect(self.commit)
        self.close()

    def close(self):
        self.grid = self.anchor = None
        self.row.hide()
        self.chart.hide()
        self.canvas.plot.viewport().unsetCursor()

    def _overrides(self):
        return self.window.session["pipeline"].setdefault("radiography_dose_rois", {})

    def _shared(self):
        if self.window._dose_roi_frame == "native":
            return self.window.session["display"].get("roi")
        return None

    def show(self, grid):
        self.grid = grid
        self.row.show()
        self.group = self.panel.sample.currentText()
        self.chart.display(self.trend, self.group)
        overrides = self._overrides()
        self.reset.setEnabled(bool(overrides))
        self.individual.setEnabled(bool(self._shared()) and self.panel.sample.count() > 1)
        with QtCore.QSignalBlocker(self.individual):
            self.individual.setChecked(self.group in overrides)
        region = overrides.get(self.group, self._shared())
        (height, width), (y0, x0), stride = grid
        if region:
            x, y, w, h = region
            x, y = x - x0, y - y0
            right, bottom = min(width, x+w), min(height, y+h)
            x, y = max(0, x), max(0, y)
            if right > x and bottom > y:
                self._place(x/stride, y/stride, right/stride, bottom/stride)
                self._readout()
                return
        self.canvas.set_roi_visible(False)
        self.start_drawing()
        self.statistics.setText("Drag on the left image to set a shared open-beam ROI.")
        self.window.roi_readout.setText("Draw a rectangle in the open beam, away from the sample.")

    def start_drawing(self):
        if self.grid is None:
            return
        self.canvas.set_roi_visible(False)
        self.canvas.plot.viewport().setCursor(QtCore.Qt.CrossCursor)
        self.statistics.setText("Drag a rectangle on the left image.")

    def _place(self, x, y, right, bottom):
        roi = self.canvas.roi
        with QtCore.QSignalBlocker(roi):
            self.canvas.set_roi_visible(True)
            roi.setPos((x, y))
            roi.setSize((right-x, bottom-y))

    def eventFilter(self, obj, event):
        if self.grid is None or self.panel._busy:
            return False
        return draw_rectangle(self, event)

    def _readout(self):
        x, y, width, height = self.canvas.roi_bounds()
        pixels = self.canvas.image[y:y+height, x:x+width]
        finite = pixels[np.isfinite(pixels)]
        if finite.size:
            lo, median, hi = np.percentile(finite, [5, 50, 95])
            self.statistics.setText(f"Preview median {median:.4g} · 5–95% {lo:.4g} to {hi:.4g}")
        else:
            self.statistics.setText("No finite transmission in ROI.")
        region = self._overrides().get(self.group, self._shared())
        if region:
            x, y, width, height = region
            scope = "This group" if self.individual.isChecked() else "Shared"
            self.window.roi_readout.setText(f"{scope} · X {x}, Y {y} · {width} × {height} native px")

    def commit(self, *_):
        if self.grid is None or self.panel._busy or self.anchor is not None:
            return
        (height, width), (y0, x0), stride = self.grid
        roi = self.canvas.roi
        x, y = roi.pos()
        w, h = roi.size()
        left, top = max(0, round(x*stride)), max(0, round(y*stride))
        right, bottom = min(width, round((x+w)*stride)), min(height, round((y+h)*stride))
        if right <= left or bottom <= top:
            return
        region = [left+x0, top+y0, right-left, bottom-top]
        if self.individual.isChecked():
            self._overrides()[self.group] = region
        else:
            self.window.session["display"]["roi"] = region
            self.window._dose_roi_frame = "native"
            self.window.session["dose_roi_state"] = {"frame": "native", "loading": None}
        self.window.dose_check.setChecked(True)
        self._changed()

    def _change_scope(self, checked):
        if checked:
            self._overrides()[self.group] = list(self._shared())
        else:
            self._overrides().pop(self.group, None)
        self._changed()

    def _reset(self):
        self._overrides().clear()
        self._changed()

    def _changed(self):
        self.window.mark_dirty()
        self.panel.dose_edited()
        self.show(self.grid)
