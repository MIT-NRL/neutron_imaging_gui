"""Right-hand measurements and exports tied to the radiography image panes."""

import pyqtgraph as pg
from qtpy import QtCore, QtWidgets

from .analysis_panel import AnalysisPanel
from .workspace import button, label


def note(text=""):
    widget = label(text, muted=True)
    widget.setWordWrap(True)
    widget.setTextFormat(QtCore.Qt.PlainText)
    widget.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
    return widget


class ReviewAnalysis(AnalysisPanel):
    default_open = True
    preference_key = "radiography_review"
    trace_colors = ("#75afff", "#ed90d8")

    def _build_controls(self):
        layout = QtWidgets.QVBoxLayout(self)
        self.toggle = QtWidgets.QCheckBox("Measure regions")
        self.toggle.toggled.connect(self.refresh)
        layout.addWidget(self.toggle)
        self.help = note()
        layout.addWidget(self.help)
        self.controls = QtWidgets.QWidget()
        layout.addWidget(self.controls)
        controls = QtWidgets.QVBoxLayout(self.controls)
        controls.setContentsMargins(0, 0, 0, 0)
        scope = QtWidgets.QHBoxLayout()
        self.override = QtWidgets.QCheckBox("Sample-specific boxes")
        self.override.setToolTip("Keep separate regions for the selected sample.")
        self.full = button("Full image", self.full_signal)
        self.full.setToolTip("Expand the cyan signal box to the full image or restore its default size.")
        scope.addWidget(self.override)
        scope.addWidget(self.full)
        self.override.toggled.connect(self._change_scope)
        controls.addLayout(scope)
        self.axis = QtWidgets.QComboBox()
        self.axis.addItems(["Horizontal profile", "Vertical profile", "Histogram"])
        self.stat = QtWidgets.QComboBox()
        self.stat.addItems(["mean", "sum"])
        row = QtWidgets.QHBoxLayout()
        for widget, name in ((self.axis, "Signal plot"), (self.stat, "Combine pixels")):
            widget.setAccessibleName(name)
            widget.currentIndexChanged.connect(self.refresh)
            row.addWidget(widget)
        controls.addLayout(row)
        self.plot = pg.PlotWidget()
        self.plot.setFixedHeight(188)
        self.legend = self.plot.addLegend(offset=(2, 0), colCount=2)
        controls.addWidget(self.plot)
        self.note = note()
        controls.addWidget(self.note)
        self.metrics = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(self.metrics)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setVerticalSpacing(3)
        self.cells = {}
        for i, (key, text) in enumerate((
            ("plane", "Measurement"), ("valid", "Valid pixels"), ("mean", "Signal mean"),
            ("reference_mean", "Reference mean"), ("sd", "Signal std. dev."),
            ("snr", "Signal / noise"), ("difference", "Signal − reference"),
            ("contrast_pct", "Contrast (%)"), ("cnr", "Contrast / noise"),
        )):
            grid.addWidget(label(text), i, 0)
            self.cells[key] = [label(""), label("")]
            for j, cell in enumerate(self.cells[key], 1):
                cell.setAlignment(QtCore.Qt.AlignRight)
                cell.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
                grid.addWidget(cell, i, j)
        controls.addWidget(self.metrics)
        self.measure_button = button("Plot contrast / noise across samples", self.trend)
        self.measure_button.setToolTip("In Compare mode, use the right image product.")
        self.exposure_button = button("Study raw exposure time…", self.exposure)
        self.cancel_button = button("Cancel measurement", self.cancel_measurement)
        for widget in (self.measure_button, self.exposure_button, self.cancel_button):
            controls.addWidget(widget)
        layout.addStretch()

    def _change_scope(self, separate):
        groups = self.state.setdefault("groups", {})
        if separate:
            groups[self.group] = list(self.regions)
        else:
            groups.pop(self.group, None)
        self.window_owner.mark_dirty()
        self._scope()

    def full_signal(self):
        h, w = self.pair[0].shape
        full = [0, 0, w, h]
        default = [w // 4, h // 3, max(1, w // 8), max(1, h // 6)]
        self.set_region(0, default if self.regions[0] == full else full)

    def plot_axis(self):
        return ("X", "Y", "Histogram")[self.axis.currentIndex()]

    def refresh(self, *_):
        super().refresh()
        self.stat.setVisible(self.plot_axis() != "Histogram")
        self.metrics.hide()
        if self.pair and self.toggle.isChecked():
            x, y, w, h = self.regions[0]
            self.measure_button.setVisible(bool(self.batch and len(self.batch) > 1))
            self.override.setVisible(self.window_owner.right_group_combo.count() > 1)
            self.full.setText("Reset signal" if (h, w) == self.pair[0].shape else "Full image")
            self.help.setText(
                "Drag or resize the cyan signal and amber reference boxes. "
                f"Signal at x={x+self.origin[1]}, y={y+self.origin[0]} · {w} × {h} px"
            )
        else:
            self.help.setText("Enable regions to compare signal and reference or plot a profile.")

    def start(self, operation, mode):
        self.metrics.hide()
        self.plot.enableAutoRange()
        self.cancel_button.setVisible(mode in ("Group", "Seconds"))
        super().start(operation, mode)

    def cancel_measurement(self):
        self.stop()
        self.cancel_button.hide()
        self.note.setText("Measurement canceled.")

    def _prepare_traces(self):
        if self.mode in ("X", "Y", "Histogram"):
            names = ("Left", "Right") if len(self.rows) == 2 else ("Image",)
            for row, name in zip(self.rows, names):
                row["plane"] = name

    def _ready(self, generation, result):
        if generation != self.generation:
            return
        self.cancel_button.hide()
        super()._ready(generation, result)
        if not self.rows:
            return
        self.legend.setVisible(len(self.traces) > 1)
        if self.mode == "Histogram":
            self.plot.setLabel("bottom", "Signal value")
        elif self.mode in ("X", "Y"):
            self.plot.setLabel("bottom", f"Detector {self.mode} (px)")
        elif self.mode == "Group":
            self.plot.setLabel("bottom", "Sample index")
            self.note.setText("Contrast / noise by sample for the right image product. "
                              "Click a point to inspect that sample. Gaps indicate missing data.")
        if self.mode in ("Group", "Seconds"):
            self.plot.setLabel("left", "Contrast / noise")

    def _show_metrics(self):
        self.metrics.show()
        for key, cells in self.cells.items():
            for i, cell in enumerate(cells):
                cell.setVisible(i < len(self.rows))
                if i < len(self.rows):
                    value = self.rows[i][key]
                    cell.setText("—" if value is None else str(value) if key in ("plane", "valid")
                                 else f"{value:.4g}")
        self.note.setText("—  Undefined or insufficient data")


class ReviewTabs(QtWidgets.QTabWidget):
    def __init__(self, window):
        super().__init__()
        self.owner = window
        self.analysis = ReviewAnalysis([window.image_a, window.image_b], window)
        self.addTab(self.analysis, "Measure")
        page = QtWidgets.QWidget()
        self.addTab(page, "Export")
        layout = QtWidgets.QVBoxLayout(page)
        self.pane = QtWidgets.QComboBox()
        self.pane.addItems(["Right image", "Left image"])
        self.pane.setAccessibleName("Image to export")
        self.pane.currentIndexChanged.connect(self.sync)
        layout.addWidget(self.pane)
        self.selection = note()
        layout.addWidget(self.selection)
        self.data = button("Save TIFF or profile CSV…", lambda: window._export_review(figure=False))
        self.figure = button("Save styled figure…", lambda: window._export_review(figure=True))
        layout.addWidget(self.data)
        layout.addWidget(self.figure)
        layout.addWidget(note("TIFF preserves pixel values. Figures use the displayed colors "
                              "and can include a profile (PNG, PDF or SVG)."))
        layout.addWidget(label("All samples"))
        self.figures = button("Save figures for all samples…",
                              lambda: window._export_review(figure=True, batch=True))
        layout.addWidget(self.figures)
        self.batch_layout = QtWidgets.QVBoxLayout()
        layout.addLayout(self.batch_layout)
        layout.addWidget(note("Apply one figure style across samples or choose processed "
                              "TIFF products and metadata."))
        layout.addWidget(label("Measurements"))
        self.results = button("Save measurements or plot…", self.save_measurements)
        layout.addWidget(self.results)
        self.results_hint = note()
        layout.addWidget(self.results_hint)
        self.status = note()
        layout.addWidget(self.status)
        layout.addStretch()
        self.currentChanged.connect(self.sync)
        self.analysis.signals.ready.connect(self.sync)
        self.analysis.toggle.toggled.connect(self.sync)
        for boxes in self.analysis.boxes:
            for box in boxes:
                box.sigRegionChangeFinished.connect(self.sync)

    def save_measurements(self):
        try:
            saved = self.analysis.export(feedback=self.status)
        except (OSError, ValueError) as exc:
            self.status.setText(f"Export failed. {exc}")
        else:
            if saved:
                self.status.setText(f"Saved {saved}")

    def add_batch_button(self, widget):
        self.batch_layout.addWidget(widget)

    def sync(self, *_):
        w = self.owner
        compare = w.compare_check.isChecked()
        self.pane.setVisible(compare)
        left = compare and self.pane.currentIndex() == 1
        product = (w.left_product_combo if left else w.product_combo).currentText()
        group = (w.left_group_combo if left else w.right_group_combo).currentText()
        self.figures.setEnabled(product not in ("White field", "Dark field"))
        panel = self.analysis
        active = panel.toggle.isChecked() and panel.pair is not None
        full = not active or tuple(panel.regions[0][2:]) == panel.pair[0].shape[::-1]
        area = "Full image" if full else "Cyan signal region"
        axis = "Y" if panel.plot_axis() == "Y" else "X"
        self.selection.setText(
            f"{group} · {product}\n{area} for {axis} profile ({panel.stat.currentText()})"
        )
        ready = bool(active and panel.rows)
        self.results.setEnabled(ready)
        self.results_hint.setText("Save the current measurement as CSV or its plot as PNG."
                                  if ready else "Enable regions in Measure to save results.")
