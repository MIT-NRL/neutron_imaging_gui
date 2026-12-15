"""In-place open-beam selection on pre-dose radiographs."""

import numpy as np
from qtpy import QtCore, QtWidgets


class DoseEditor(QtCore.QObject):
    """Draw in preview coordinates, save native detector [x, y, width, height]."""

    def __init__(self, panel):
        super().__init__(panel.page)
        self.panel = panel
        self.window = panel.window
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
        kind = event.type()
        if kind not in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.MouseMove,
                        QtCore.QEvent.MouseButtonRelease):
            return False
        if self.anchor is None:
            if (kind != QtCore.QEvent.MouseButtonPress or event.button() != QtCore.Qt.LeftButton
                    or self.canvas.roi.isVisible()):
                return False
        point = self.canvas.view_box.mapSceneToView(self.canvas.plot.mapToScene(event.pos()))
        h, w = self.canvas.image.shape
        x, y = min(w-1, max(0, int(point.x()))), min(h-1, max(0, int(point.y())))
        if self.anchor is None:
            if not (0 <= point.x() < w and 0 <= point.y() < h):
                return False
            self.anchor = x, y
        ax, ay = self.anchor
        self._place(min(x, ax), min(y, ay), max(x, ax)+1, max(y, ay)+1)
        if kind == QtCore.QEvent.MouseButtonRelease:
            self.anchor = None
            self.canvas.plot.viewport().unsetCursor()
            self.commit()
        return True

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
        self.window._apply_live_state()
        self.show(self.grid)
        self.panel._schedule()
