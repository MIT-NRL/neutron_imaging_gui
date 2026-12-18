"""Inspect the scan-wide white-field transform on detector counts and transmission."""
import pyqtgraph as pg
from qtpy import QtCore, QtWidgets

from .comparison_display import ComparisonDisplay
from .workspace_widgets import ImageCanvas


def alignment_text(result):
    """Describe the applied white-field transform in image and detector coordinates."""
    if not result or result.get("dy_dx_loaded") is None:
        return ""
    dy, dx = result["dy_dx_loaded"]
    lines = [f"White field · projection {result.get('projection_index', '—')}",
             f"X shift   {dx:+.3f} px     Y shift   {dy:+.3f} px"]
    if result.get("dy_dx_native") is not None:
        ny, nx = result["dy_dx_native"]
        if (ny, nx) != (dy, dx):
            lines[1] = f"Prepared px    X {dx:+.3f}    Y {dy:+.3f}"
            lines.append(f"Detector px     X {nx:+.3f}    Y {ny:+.3f}")
    lines.append(f"Tilt   {result.get('roll_degrees', 0):+.4f}°")
    matches = result.get("matches", [])
    if matches:
        used = sum(m["used"] for m in matches)
        lines.append(f"{used}/{len(matches)} matches accepted · {len(matches)-used} rejected")
    return "\n".join(lines)


class AlignmentView(QtWidgets.QWidget):
    def __init__(self, window):
        super().__init__()
        self.window = window
        self.controls = window.white_alignment_group
        self.bins = (1, 1)
        layout = QtWidgets.QVBoxLayout(self)
        self.images = [ImageCanvas(name) for name in (
            "White · click to select spots", "Projection", "Before · transmission", "After · transmission"
        )]
        self.levels = []
        self.spares = []
        self.rows = []
        for pair in (self.images[:2], self.images[2:]):
            levels = ComparisonDisplay(editable=True)
            levels.diff_row.hide()
            self.levels.append(levels)
            spare = ImageCanvas()
            spare.hide()
            self.spares.append(spare)
            layout.addWidget(levels)
            row = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
            self.rows.append(row)
            for canvas in pair:
                row.addWidget(canvas)
            layout.addWidget(row, 1)
        for canvas in self.images[1:]:
            canvas.view_box.setXLink(self.images[0].view_box)
            canvas.view_box.setYLink(self.images[0].view_box)
        self.markers = []
        for canvas in self.images[:2]:
            item = pg.ScatterPlotItem(size=15, brush=None, pen=pg.mkPen("#f4bd61", width=2),
                                      hoverable=True, tip=lambda x, y, data: str(data))
            canvas.plot.addItem(item)
            self.markers.append(item)
        self.images[0].plot.scene().sigMouseClicked.connect(self._pick)
        self.note = QtWidgets.QLabel()
        self.note.setWordWrap(True)
        self.clear()

    def clear(self):
        for levels in self.levels:
            levels.clear()
        for item in self.markers:
            item.clear()
        self.rows[1].hide()
        self.levels[1].hide()
        self.note.setText("Enable alignment to compare white-field and projection counts.")

    def _pick(self, event):
        canvas = self.images[0]
        if (self.window._live_task or event.button() != QtCore.Qt.LeftButton or event.double()
                or canvas.image is None or not canvas.view_box.sceneBoundingRect().contains(event.scenePos())):
            return
        point = canvas.view_box.mapSceneToView(event.scenePos())
        if 0 <= point.y() < canvas.image.shape[0] and 0 <= point.x() < canvas.image.shape[1]:
            if self.controls.method.currentData() == "grid":
                with QtCore.QSignalBlocker(self.controls.method):
                    self.controls.method.setCurrentIndex(self.controls.method.findData("patch"))
            self.controls.add_point(int(point.y()) * self.bins[0], int(point.x()) * self.bins[1])

    def show_pair(self, data, bins, index):
        images, result = data
        self.bins = bins
        self.clear()
        titles = ("White · click to select spots", f"Projection {index}",
                  "Before · transmission", "After · transmission")
        for i in range(len(images) // 2):
            self.rows[i].show()
            self.levels[i].show()
            self.levels[i].set_images(
                (*self.images[2*i:2*i+2], self.spares[i]), *images[2*i:2*i+2], None,
                titles=(*titles[2*i:2*i+2], ""), comparable=False, shared_scale=bool(i),
                units="transmission" if i else "counts",
            )
        matches = result.get("matches", [])
        if matches:
            for marker, key in zip(self.markers, ("white_yx", "sample_yx")):
                marker.setData(
                    pos=[(m[key][1]+.5, m[key][0]+.5) for m in matches],
                    data=[f"Residual {m['error_px']:.2f} px" for m in matches],
                    pen=[pg.mkPen("#30de91" if m["used"] else "#ff5060", width=2) for m in matches],
                )
        elif self.controls.points and self.controls.method.currentData() != "grid":
            self.markers[0].setData(pos=[(x // bins[1]+.5, y // bins[0]+.5)
                                         for y, x in self.controls.points], data=["Selected"]*len(self.controls.points))
        if result:
            self.note.setText(alignment_text(result))
        else:
            self.note.setText("Choose Preview to check registration and compare both transmissions.")
