"""Compact, dark scientific views shared by the desktop workspace.

Image arrays stay in detector order (row, column); levels and gamma affect only
the lookup table. Public view boxes can be linked with pyqtgraph's usual API.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from xml.sax.saxutils import escape

import numpy as np
import pyqtgraph as pg
from qtpy import QtCore, QtGui, QtSvg, QtWidgets


COLORS = {
    "shell": "#161b22",
    "panel": "#202730",
    "canvas": "#0c0f13",
    "text": "#e8edf4",
    "muted": "#a7b1c2",
    "blue": "#6aa5ff",
    "teal": "#65d7c0",
    "amber": "#f4bd61",
    "violet": "#c1a2ff",
    "red": "#ff7b86",
    "border": "#364150",
}

WORKSPACE_STYLE = """
QWidget { color: #e8edf4; font-size: 12px; font-family: "DejaVu Sans", sans-serif; }
QLabel#applicationTitle { font-size: 20px; font-weight: 600; }
QLabel#pageHeading { font-size: 19px; font-weight: 600; }
QLabel#inspectorHeading { font-size: 16px; font-weight: 600; }
QLabel#demoBadge { color: #f4bd61; background: #302b22; border: 1px solid #6d5835;
    border-radius: 4px; padding: 4px 7px; font-size: 10px; }
QFrame#workspaceHeader { border-bottom: 1px solid #364150; }
QMainWindow, QDialog, QMenuBar, QStatusBar { background: #161b22; }
QFrame#panel, QFrame#section { background: #202730; border: 1px solid #364150;
    border-radius: 5px; }
QFrame#actionDock { background: #202730; border: 1px solid #3f6f8f;
    border-radius: 5px; }
QFrame#imageCanvas { background: #0c0f13; border: 1px solid #364150;
    border-radius: 4px; }
QLabel { border: none; background: transparent; }
QLabel[muted="true"] { color: #a7b1c2; }
QLabel[heading="true"] { font-size: 14px; font-weight: 600; }
QLabel[accent="true"] { color: #65d7c0; }
QPushButton, QToolButton, QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
    background: #252e39; border: 1px solid #435064; border-radius: 4px;
    padding: 5px 8px; min-height: 17px;
}
QPushButton:hover, QToolButton:hover, QComboBox:hover { background: #303c4c;
    border-color: #6b809c; }
QPushButton:pressed, QToolButton:pressed { background: #182435; }
QPushButton:checked, QToolButton:checked { background: #243f62; border-color: #6aa5ff; }
QPushButton[primary="true"] { background: #6aa5ff; color: #161b22;
    border-color: #6aa5ff; font-weight: 600; }
QPushButton[primary="true"]:hover { background: #8bb9ff; }
QPushButton:disabled, QToolButton:disabled { color: #778292; background: #202730;
    border-color: #364150; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus,
QPushButton:focus, QToolButton:focus { border-color: #6aa5ff; }
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {
    color: #778292; background: #202730; }
QSpinBox, QDoubleSpinBox { padding-right: 20px; }
QSpinBox::up-button, QDoubleSpinBox::up-button { width: 17px; border-left: 1px solid #435064;
    border-bottom: 1px solid #435064; }
QSpinBox::down-button, QDoubleSpinBox::down-button { width: 17px;
    border-left: 1px solid #435064; }
QComboBox { padding-right: 22px; }
QComboBox::drop-down { width: 20px; border: none; }
QComboBox QAbstractItemView { background: #202730; color: #e8edf4;
    selection-background-color: #28466c; selection-color: #e8edf4; border: 1px solid #435064; }
QCheckBox, QRadioButton { spacing: 7px; background: transparent; }
QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid #758298;
    border-radius: 3px; background: #161b22; }
QCheckBox::indicator:checked { background: #6aa5ff; border-color: #6aa5ff; }
QCheckBox::indicator:disabled { background: #303844; border-color: #435064; }
QRadioButton::indicator { width: 13px; height: 13px; border: 1px solid #758298;
    border-radius: 7px; background: #161b22; }
QRadioButton::indicator:checked { background: #6aa5ff; border: 3px solid #243f62; }
QTabWidget::pane { border: 1px solid #364150; background: #202730; }
QTabBar::tab { background: #161b22; color: #a7b1c2; padding: 7px 13px;
    border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: #e8edf4; background: #202730; border-bottom-color: #6aa5ff; }
QTabBar::tab:hover { background: #293442; }
QTreeView, QTableView, QListView, QTextEdit, QPlainTextEdit {
    background: #161b22; alternate-background-color: #1c242e; border: 1px solid #364150;
    border-radius: 3px; selection-background-color: #28466c; selection-color: #e8edf4;
    gridline-color: #303b49; outline: 0;
}
QTreeView::item, QListView::item { min-height: 26px; padding: 1px 4px; }
QTreeView::item:hover, QListView::item:hover { background: #263447; }
QTreeView::item:selected, QListView::item:selected { background: #28466c; }
QHeaderView::section { background: #252e39; color: #a7b1c2; padding: 6px;
    border: none; border-bottom: 1px solid #364150; border-right: 1px solid #364150; }
QTableCornerButton::section { background: #252e39; border: none; }
QGroupBox { border: 1px solid #364150; border-radius: 4px; margin-top: 16px;
    padding: 8px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }
QScrollArea { border: none; background: #202730; }
QScrollBar:vertical { background: #161b22; width: 9px; margin: 0; }
QScrollBar:horizontal { background: #161b22; height: 9px; margin: 0; }
QScrollBar::handle { background: #48586d; border-radius: 4px; min-height: 24px;
    min-width: 24px; }
QScrollBar::handle:hover { background: #6a7c96; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QSlider::groove:horizontal { background: #364150; height: 4px; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #6aa5ff; border-radius: 2px; }
QSlider::handle:horizontal { background: #c7dbfa; width: 12px; margin: -5px 0;
    border-radius: 6px; }
QProgressBar { border: 1px solid #364150; border-radius: 3px; background: #161b22;
    text-align: center; min-height: 13px; }
QProgressBar::chunk { background: #406c9f; border-radius: 2px; }
QSplitter::handle { background: #161b22; }
QSplitter::handle:hover { background: #435064; }
QSplitter#imageContentSplitter::handle:vertical {
    background: #435064; border-top: 2px solid #202730; border-bottom: 2px solid #202730;
}
QSplitter#imageContentSplitter::handle:vertical:hover { background: #6aa5ff; }
QMenu { background: #202730; border: 1px solid #435064; padding: 4px; }
QMenu::item { padding: 6px 25px 6px 12px; }
QMenu::item:selected, QMenuBar::item:selected { background: #28466c; }
QMenu::separator { height: 1px; background: #364150; margin: 4px; }
QToolBar { background: #161b22; border: none; spacing: 5px; }
QStatusBar { border-top: 1px solid #364150; color: #a7b1c2; }
QStatusBar::item { border: none; }
QDockWidget { titlebar-close-icon: none; }
QDockWidget::title { background: #202730; padding: 7px; border: 1px solid #364150; }
QToolTip { background: #293442; color: #e8edf4; border: 1px solid #65758b;
    padding: 5px; }
"""

_ASSETS = Path(__file__).parent / "assets"
WORKSPACE_STYLE += (
    """
QComboBox::down-arrow { image: url("DOWN"); width: 12px; height: 8px; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {
    image: url("UP"); width: 10px; height: 6px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
    image: url("DOWN"); width: 10px; height: 6px; }
QCheckBox::indicator:checked { image: url("CHECK"); }
""".replace("DOWN", str(_ASSETS / "chevron-down.svg"))
    .replace("UP", str(_ASSETS / "chevron-up.svg"))
    .replace("CHECK", str(_ASSETS / "check.svg"))
)


def apply_workspace_palette(app: QtWidgets.QApplication) -> None:
    """Apply the workspace palette, stylesheet and matching plot defaults."""
    app.setStyle("Fusion")
    # Conda Qt on HPC nodes may have no usable default Fontconfig directory.
    # Register the environment's font explicitly instead of falling back to serif.
    font_file = Path(sys.prefix) / "fonts" / "DejaVuSans.ttf"
    if font_file.is_file():
        QtGui.QFontDatabase.addApplicationFont(str(font_file))
    font = QtGui.QFont("DejaVu Sans", 10)
    font.setStyleHint(QtGui.QFont.SansSerif)
    app.setFont(font)
    palette = QtGui.QPalette()
    roles = {
        QtGui.QPalette.Window: "shell",
        QtGui.QPalette.WindowText: "text",
        QtGui.QPalette.Base: "canvas",
        QtGui.QPalette.AlternateBase: "panel",
        QtGui.QPalette.ToolTipBase: "panel",
        QtGui.QPalette.ToolTipText: "text",
        QtGui.QPalette.Text: "text",
        QtGui.QPalette.Button: "panel",
        QtGui.QPalette.ButtonText: "text",
        QtGui.QPalette.BrightText: "red",
        QtGui.QPalette.Link: "blue",
        QtGui.QPalette.Highlight: "blue",
        QtGui.QPalette.HighlightedText: "shell",
        QtGui.QPalette.Mid: "border",
    }
    for role, key in roles.items():
        palette.setColor(role, QtGui.QColor(COLORS[key]))
    for role in (QtGui.QPalette.Text, QtGui.QPalette.ButtonText, QtGui.QPalette.WindowText):
        palette.setColor(QtGui.QPalette.Disabled, role, QtGui.QColor("#778292"))
    app.setPalette(palette)
    pg.setConfigOptions(background=COLORS["canvas"], foreground=COLORS["muted"])


_ICON_PATHS = {
    "folder": '<path d="M3 7V5h6l2 2h10v12H3z"/>',
    "image": '<rect x="3" y="4" width="18" height="16" rx="2"/>'
    '<circle cx="8" cy="9" r="1.5"/><path d="m4 17 5-5 4 4 3-3 5 5"/>',
    "layers": '<path d="m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5"/>',
    "check": '<path d="m5 12 4 4L19 6"/>',
    "play": '<path d="m7 4 13 8-13 8z"/>',
    "save": '<path d="M4 3h13l4 4v14H3V3h1zm3 0v7h9V3M7 21v-8h10v8"/>',
    "settings": '<circle cx="12" cy="12" r="4"/>'
    '<path d="M12 2v3m0 14v3M2 12h3m14 0h3M5 5l2 2m10 10 2 2M5 19l2-2M17 7l2-2"/>',
    "compare": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M12 4v16M6 12h3m6 0h3"/>',
    "roi": '<path stroke-dasharray="3 2" d="M4 4h16v16H4z"/>'
    '<path d="M2 4h4M4 2v4m14 14h4m-2-2v4"/>',
    "zoom": '<circle cx="10" cy="10" r="6"/><path d="m15 15 6 6M7 10h6M10 7v6"/>',
    "fit": '<path d="M9 3H3v6m12-6h6v6M3 15v6h6m12-6v6h-6M8 8h8v8H8z"/>',
    "line": '<path d="m4 19 16-14"/><circle cx="4" cy="19" r="2"/><circle cx="20" cy="5" r="2"/>',
    "plus": '<path d="M12 4v16M4 12h16"/>',
    "chevron": '<path d="m9 5 7 7-7 7"/>',
}


def icon(name: str, color: str | QtGui.QColor | None = None) -> QtGui.QIcon:
    """Render a small outline icon without platform-dependent icon themes."""
    value = QtGui.QColor(color or COLORS["muted"]).name()
    path = _ICON_PATHS.get(name, _ICON_PATHS["image"])
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" '
        f'viewBox="0 0 24 24" fill="none" stroke="{escape(value)}" '
        f'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
        f"{path}</svg>"
    )
    renderer = QtSvg.QSvgRenderer(QtCore.QByteArray(svg.encode()))
    result = QtGui.QIcon()
    for size in (16, 20, 24, 32, 48):
        pixmap = QtGui.QPixmap(size, size)
        pixmap.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(pixmap)
        renderer.render(painter)
        painter.end()
        result.addPixmap(pixmap)
    return result


def plot_widget(title: str = "", x_label: str = "", y_label: str = "") -> pg.PlotWidget:
    """Create a restrained quantitative plot with readable dark axes."""
    widget = pg.PlotWidget(background=COLORS["canvas"])
    widget.setMinimumSize(100, 95)
    item = widget.getPlotItem()
    item.setMenuEnabled(False)
    item.hideButtons()
    item.showGrid(x=True, y=True, alpha=0.12)
    item.setDefaultPadding(0.03)
    item.layout.setContentsMargins(4, 4, 8, 4)
    font = QtGui.QFont()
    font.setPixelSize(10)
    for name in ("left", "bottom", "right", "top"):
        axis = item.getAxis(name)
        axis.setPen(pg.mkPen(COLORS["border"]))
        axis.setTextPen(pg.mkPen(COLORS["muted"]))
        axis.setTickFont(font)
        axis.setStyle(tickLength=-4)
    if title:
        item.setTitle(escape(title), color=COLORS["text"], size="11px")
    if x_label:
        item.setLabel("bottom", x_label, color=COLORS["muted"], **{"font-size": "11px"})
    if y_label:
        item.setLabel("left", y_label, color=COLORS["muted"], **{"font-size": "11px"})
    from .view_navigation import install_view_all
    install_view_all(widget)
    return widget


class Section(QtWidgets.QFrame):
    """A compact titled inspector section with a public content layout."""

    def __init__(self, title: str, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("section")
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 9, 10, 10)
        layout.setSpacing(8)
        label = QtWidgets.QLabel(title)
        label.setProperty("heading", True)
        layout.addWidget(label)
        self.body = QtWidgets.QVBoxLayout()
        self.body.setSpacing(7)
        layout.addLayout(self.body)


class ImageCanvas(QtWidgets.QFrame):
    """Row-major detector image with display controls and editable overlays.

    ``roi_bounds`` uses (column, row, width, height) in source pixels. The
    measurement line has draggable endpoints and reports its length in pixels.
    Changing same-shaped images preserves pan/zoom unless ``reset`` is true.
    """

    roiChanged = QtCore.Signal(tuple)
    measurementChanged = QtCore.Signal(str)

    def __init__(self, title: str = "", parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("imageCanvas")
        self.setMinimumSize(150, 140)
        self._image: np.ndarray | None = None
        self._lookup_table = None
        self._colormap = "gray"
        self._gamma = 1.0
        self._signed_asinh = False
        self.pixel_stride = (1, 1)
        self.pixel_blocks = None
        self._percentiles = (0.5, 99.5)
        self._fixed_levels: tuple[float, float] | None = None
        self._roi_enabled = False
        self._roi_kind = "roi"
        self._measure_enabled = False
        self._roi_initialized = False
        self._measure_initialized = False

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(5, 4, 5, 5)
        layout.setSpacing(3)
        header = QtWidgets.QHBoxLayout()
        header.setSpacing(6)
        self.title_label = QtWidgets.QLabel(title)
        self.title_label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        header.addWidget(self.title_label, 1)
        self.measurement_label = QtWidgets.QLabel()
        self.measurement_label.setProperty("muted", True)
        self.measurement_label.hide()
        header.addWidget(self.measurement_label)
        self.fit_button = QtWidgets.QToolButton()
        self.fit_button.setIcon(icon("fit"))
        self.fit_button.setToolTip("Fit image to view")
        self.fit_button.setAccessibleName("Fit image to view")
        self.fit_button.setFixedSize(25, 24)
        self.fit_button.setStyleSheet("QToolButton { padding: 2px; min-height: 0; }")
        self.fit_button.clicked.connect(self.fit)
        header.addWidget(self.fit_button)
        layout.addLayout(header)

        self.plot = plot_widget()
        self.plot.setMinimumSize(100, 80)
        item = self.plot.getPlotItem()
        item.hideAxis("left")
        item.hideAxis("bottom")
        item.showGrid(x=False, y=False)
        item.layout.setContentsMargins(0, 0, 0, 0)
        from .view_navigation import install_view_all
        install_view_all(self.plot, self.fit)
        self.view_box = self.plot.getViewBox()
        self.view_box.setAspectLocked(True)
        self.view_box.invertY(True)
        self.image_item = pg.ImageItem(axisOrder="row-major")
        self.view_box.addItem(self.image_item)
        layout.addWidget(self.plot, 1)
        self.readout_label = QtWidgets.QLabel("No image")
        self.readout_label.setProperty("muted", True)
        self.readout_label.setMinimumHeight(15)
        layout.addWidget(self.readout_label)

        self.roi = pg.RectROI(
            (0, 0),
            (10, 10),
            pen=pg.mkPen(COLORS["amber"], width=1.5),
            hoverPen=pg.mkPen(COLORS["amber"], width=2),
        )
        self.roi.setZValue(20)
        self.view_box.addItem(self.roi, ignoreBounds=True)
        self.roi.hide()
        self.roi.sigRegionChanged.connect(self._roi_changed)
        self.measure_line = pg.LineSegmentROI(
            [(0, 0), (10, 10)],
            pen=pg.mkPen(COLORS["teal"], width=1.5),
            hoverPen=pg.mkPen(COLORS["teal"], width=2),
        )
        self.measure_line.setZValue(21)
        self.view_box.addItem(self.measure_line, ignoreBounds=True)
        self.measure_line.hide()
        self.measure_line.sigRegionChanged.connect(self._measurement_changed)
        self.crosshair_x = pg.InfiniteLine(
            angle=90, movable=False, pen=pg.mkPen(COLORS["blue"], width=1)
        )
        self.crosshair_y = pg.InfiniteLine(
            angle=0, movable=False, pen=pg.mkPen(COLORS["blue"], width=1)
        )
        for line in (self.crosshair_x, self.crosshair_y):
            line.setZValue(15)
            self.view_box.addItem(line, ignoreBounds=True)
            line.hide()
        # Bound QObject slots are disconnected automatically when the canvas is
        # destroyed; no deferred scene callbacks outlive a closed workspace.
        self.plot.scene().sigMouseMoved.connect(self._hover)
        self.plot.scene().sigMouseClicked.connect(self._inspect_block)

    @property
    def image(self) -> np.ndarray | None:
        return self._image

    def set_image(self, array, title=None, levels=None, reset: bool = False, *, lookup_table=None) -> None:
        """Display a 2-D array, optionally with a fixed categorical lookup table."""
        self._lookup_table = lookup_table
        if title is not None:
            self.title_label.setText(str(title))
        if array is None:
            self._image = None
            self.image_item.clear()
            self.roi.hide()
            self.measure_line.hide()
            self.measurement_label.hide()
            self.measurementChanged.emit("")
            self.set_crosshair()
            self.readout_label.setText("No image")
            self._roi_initialized = self._measure_initialized = False
            return
        array = np.asarray(array)
        if array.ndim != 2 or not all(array.shape):
            raise ValueError("ImageCanvas requires a nonempty 2-D image.")
        if array.dtype.kind not in "buif":
            raise ValueError("ImageCanvas requires a real numeric image.")
        old_shape = None if self._image is None else self._image.shape
        self._image = array
        limits = self._validate_levels(levels) if levels is not None else self._display_levels()
        self.image_item.setImage(
            array, autoLevels=False, levels=limits, autoDownsample=lookup_table is None,
        )
        self._apply_lut()
        height, width = array.shape
        if old_shape != array.shape:
            self._roi_initialized = self._measure_initialized = False
        self.roi.maxBounds = QtCore.QRectF(0, 0, width, height)
        if self._roi_enabled:
            self.set_roi_visible(True, self._roi_kind)
        if self._measure_enabled:
            self.set_measure_visible(True)
        self.readout_label.setText(f"{width} × {height} px")
        if reset or old_shape != array.shape:
            self.fit()

    @staticmethod
    def _validate_levels(levels) -> tuple[float, float]:
        low, high = map(float, levels)
        if not math.isfinite(low) or not math.isfinite(high) or low >= high:
            raise ValueError("Display levels must be finite and increasing.")
        return low, high

    def _display_levels(self) -> tuple[float, float]:
        if self._fixed_levels is not None:
            return self._fixed_levels
        if self._image is None:
            return 0.0, 1.0
        values = self._image.ravel()
        # Bound percentile work for large detector arrays while retaining an
        # unbiased regular sample of the complete image.
        values = values[:: max(1, math.ceil(values.size / 1_000_000))]
        values = values[np.isfinite(values)]
        if not values.size:
            return 0.0, 1.0
        low, high = map(float, np.percentile(values, self._percentiles))
        if low == high:
            margin = max(abs(low) * 0.01, 0.5)
            low, high = low - margin, high + margin
        return low, high

    def set_display(self, colormap="gray", gamma=1.0, low=0.5, high=99.5, levels=None, *, signed_asinh=False) -> None:
        """Set display mapping; ``low``/``high`` are percentiles, not intensities.

        Explicit ``levels`` persist across image changes until a subsequent
        ``set_display`` call without levels restores percentile scaling.
        """
        gamma = float(gamma)
        low, high = float(low), float(high)
        if not math.isfinite(gamma) or gamma <= 0:
            raise ValueError("Gamma must be finite and positive.")
        if not 0 <= low < high <= 100:
            raise ValueError("Display percentiles must satisfy 0 <= low < high <= 100.")
        fixed = None if levels is None else self._validate_levels(levels)
        self._colormap, self._gamma = str(colormap).lower(), gamma
        self._signed_asinh = signed_asinh
        self._percentiles, self._fixed_levels = (low, high), fixed
        self._apply_lut()
        if self._image is not None:
            self.image_item.setLevels(self._display_levels())

    def _apply_lut(self) -> None:
        if self._lookup_table is not None:
            self.image_item.setLookupTable(self._lookup_table)
            return
        name = self._colormap
        if name in ("gray", "grey", "grayscale", "greyscale"):
            base = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
        else:
            try:
                base = pg.colormap.getFromMatplotlib(name).getLookupTable(nPts=256, alpha=False)
            except (ImportError, ValueError, KeyError, AttributeError):
                try:
                    base = pg.colormap.get(name).getLookupTable(nPts=256, alpha=False)
                except (FileNotFoundError, ValueError, KeyError):
                    base = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
        positions = np.linspace(0, 1, 256)
        if self._signed_asinh:
            positions = 0.5 + 0.5 * np.arcsinh(8 * (2 * positions - 1)) / np.arcsinh(8)
        indices = np.rint(positions ** (1.0 / self._gamma) * 255).astype(int)
        self.image_item.setLookupTable(base[indices])

    def fit(self) -> None:
        if self._image is not None:
            height, width = self._image.shape
            self.view_box.setRange(QtCore.QRectF(0, 0, width, height), padding=0.02)

    def set_crosshair(self, x=None, y=None) -> None:
        for line, coordinate in ((self.crosshair_x, x), (self.crosshair_y, y)):
            visible = coordinate is not None and math.isfinite(float(coordinate))
            line.setVisible(visible and self._image is not None)
            if visible:
                line.setPos(float(coordinate))

    def set_roi_visible(self, enabled: bool, kind: str = "roi") -> None:
        self._roi_enabled = bool(enabled)
        self._roi_kind = kind
        self.roi.setVisible(self._roi_enabled and self._image is not None)
        color = COLORS["blue"] if kind in ("profile", "line") else COLORS["amber"]
        self.roi.setPen(pg.mkPen(color, width=1.5))
        if not self._roi_enabled or self._image is None:
            return
        if not self._roi_initialized:
            height, width = self._image.shape
            roi_width, roi_height = max(1, width * 0.4), max(1, height * 0.4)
            with QtCore.QSignalBlocker(self.roi):
                self.roi.setPos(((width - roi_width) / 2, (height - roi_height) / 2))
                self.roi.setSize((roi_width, roi_height))
            self._roi_initialized = True
            self._roi_changed()

    def roi_bounds(self) -> tuple[int, int, int, int]:
        if self._image is None:
            return 0, 0, 0, 0
        height, width = self._image.shape
        pos, size = self.roi.pos(), self.roi.size()
        x = min(width - 1, max(0, int(math.floor(pos.x()))))
        y = min(height - 1, max(0, int(math.floor(pos.y()))))
        end_x = min(width, max(x + 1, int(math.ceil(pos.x() + size.x()))))
        end_y = min(height, max(y + 1, int(math.ceil(pos.y() + size.y()))))
        return x, y, end_x - x, end_y - y

    def _roi_changed(self, *_args) -> None:
        if self._image is not None:
            height, width = self._image.shape
            pos, size = self.roi.pos(), self.roi.size()
            rw, rh = min(width, max(1, size.x())), min(height, max(1, size.y()))
            x, y = min(width - rw, max(0, pos.x())), min(height - rh, max(0, pos.y()))
            if (x, y, rw, rh) != (pos.x(), pos.y(), size.x(), size.y()):
                with QtCore.QSignalBlocker(self.roi):
                    self.roi.setPos((x, y))
                    self.roi.setSize((rw, rh))
            self.roiChanged.emit(self.roi_bounds())

    def set_measure_visible(self, enabled: bool) -> None:
        self._measure_enabled = bool(enabled)
        visible = self._measure_enabled and self._image is not None
        self.measure_line.setVisible(visible)
        self.measurement_label.setVisible(visible)
        if not visible:
            self.measurementChanged.emit("")
            return
        if not self._measure_initialized:
            height, width = self._image.shape
            self.measure_line.blockSignals(True)
            self.measure_line.setPos((0, 0))
            # LineSegmentROI stores endpoints as handles in its local frame.
            for handle, point in zip(
                self.measure_line.getHandles(),
                ((width * 0.25, height * 0.5), (width * 0.75, height * 0.5)),
            ):
                self.measure_line.movePoint(handle, QtCore.QPointF(*point), finish=False)
            self.measure_line.blockSignals(False)
            self._measure_initialized = True
        self._measurement_changed()

    def _measurement_changed(self, *_args) -> None:
        positions = [
            self.measure_line.mapToParent(point)
            for _handle, point in self.measure_line.getLocalHandlePositions()
        ]
        if len(positions) != 2:
            return
        start, end = positions
        length = math.hypot(end.x() - start.x(), end.y() - start.y())
        text = f"{length:.2f} px"
        self.measurement_label.setText(text)
        self.measurementChanged.emit(text)

    def _inspect_block(self, event):
        if self.pixel_blocks is None or self.pixel_blocks.stride == 1 or event.button() != QtCore.Qt.LeftButton:
            return
        if not self.view_box.sceneBoundingRect().contains(event.scenePos()):
            return
        point = self.view_box.mapSceneToView(event.scenePos())
        x, y = math.floor(point.x()), math.floor(point.y())
        if self.image is None or not (0 <= y < len(self.image) and 0 <= x < self.image.shape[1]):
            return
        summary, lines = self.pixel_blocks.inspect(x, y)
        if lines:
            dialog = QtWidgets.QDialog(self)
            dialog.setWindowTitle("Replacements · detector coordinates")
            layout = QtWidgets.QVBoxLayout(dialog)
            layout.addWidget(QtWidgets.QLabel(summary))
            text = QtWidgets.QPlainTextEdit()
            text.setReadOnly(True)
            text.setPlainText("\n".join(lines))
            layout.addWidget(text)
            dialog.resize(580, 240)
            dialog.setAttribute(QtCore.Qt.WA_DeleteOnClose)
            dialog.show()

    def _hover(self, scene_pos) -> None:
        if self._image is None or not self.view_box.sceneBoundingRect().contains(scene_pos):
            return
        point = self.view_box.mapSceneToView(scene_pos)
        x, y = math.floor(point.x()), math.floor(point.y())
        height, width = self._image.shape
        if 0 <= x < width and 0 <= y < height:
            if self.pixel_blocks is not None:
                summary, lines = self.pixel_blocks.inspect(x, y)
                if lines:
                    if self.pixel_blocks.stride == 1:
                        self.readout_label.setText(lines[0])
                        self.readout_label.setToolTip("")
                        return
                    self.readout_label.setText(summary + " · click for values")
                    self.readout_label.setToolTip("\n".join(lines))
                    return
                self.readout_label.setToolTip("")
            value = self._image[y, x]
            self.readout_label.setText(f"x {x * self.pixel_stride[1]} · y {y * self.pixel_stride[0]}  |  {value:.5g}")
        else:
            self.readout_label.setText(f"{width} × {height} px")
