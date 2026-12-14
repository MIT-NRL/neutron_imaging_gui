"""Read-only acquisition angle inspection with stage/setpoint/readback context."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from qtpy import QtCore, QtWidgets

from .workspace_widgets import COLORS, plot_widget


def _number(value):
    return "—" if value is None else f"{value:.6g}"


class AngleInspectorDialog(QtWidgets.QDialog):
    def __init__(self, report, parent=None):
        super().__init__(parent)
        self.report = report
        self.setWindowTitle("Inspect projection angles")
        self.resize(1180, 820)
        layout = QtWidgets.QVBoxLayout(self)
        summary = report["summary"]
        text = (
            f"Source: {report['selected_field']}   ·   {summary['valid_count']}/{summary['count']} valid angles\n"
            f"Range: {_number(summary['minimum_deg'])} to {_number(summary['maximum_deg'])}°   ·   "
            f"Span: {_number(summary['span_deg'])}°   ·   Median step: {_number(summary['median_step_deg'])}°\n"
            f"Scale: {summary['scale']:g}   ·   Offset: {summary['offset_deg']:g}°   ·   "
            f"Unwrap crossings: {'yes' if summary.get('unwrap') else 'no'}"
        )
        self.summary_label = QtWidgets.QLabel(text)
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)
        self.warning_label = QtWidgets.QLabel(
            "\n".join(report["warnings"])
            or "No angle-order issues detected in the selected projections."
        )
        self.warning_label.setWordWrap(True)
        if report["warnings"]:
            self.warning_label.setStyleSheet(f"color: {COLORS['amber']};")
        layout.addWidget(self.warning_label)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        plots = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.angle_plot = plot_widget(
            "Selected projection angles", "Acquisition index", "Angle (degrees)"
        )
        self.step_plot = plot_widget("Angle steps", "Acquisition index", "Step (degrees)")
        indices = np.asarray(report["indices"])
        values = np.asarray([np.nan if v is None else v for v in report["angles_deg"]], dtype=float)
        if np.isfinite(values).any():
            self.angle_plot.plot(
                indices, values, pen=COLORS["blue"], symbol="o", symbolSize=3, connect="finite"
            )
        if values.size > 1 and np.isfinite(np.diff(values)).any():
            self.step_plot.plot(
                indices[1:],
                np.diff(values),
                pen=COLORS["teal"],
                symbol="o",
                symbolSize=3,
                connect="finite",
            )
        plots.addWidget(self.angle_plot)
        plots.addWidget(self.step_plot)
        split.addWidget(plots)
        fields = report["available_fields"]
        self.table = QtWidgets.QTableWidget(len(report["rows"]), 3 + len(fields))
        self.table.setHorizontalHeaderLabels(
            ["Acquisition index", "File", "Used angle (°)", *fields]
        )
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        for index, row in enumerate(report["rows"]):
            values = [
                str(row["index"]),
                Path(row["file"]).name,
                _number(row["angle_deg"]),
                *[_number(row["angle_fields"].get(field)) for field in fields],
            ]
            for column, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(value)
                item.setToolTip(row["file"] if column == 1 else value)
                self.table.setItem(index, column, item)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        split.addWidget(self.table)
        split.setSizes([360, 340])
        layout.addWidget(split, 1)
        note = QtWidgets.QLabel(
            "VAL = user setpoint; RVAL = measured readback. Choose the rotation field and any corrections in Dataset, then inspect again. Double-click either plot to view all."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
