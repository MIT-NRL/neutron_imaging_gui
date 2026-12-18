"""Geometry controls for marker-free NIT rigid alignment."""

import numpy as np
import pyqtgraph as pg
from qtpy import QtWidgets


def has_pitch(fit):
    return bool(fit and any(row[3] != 0 for row in fit["poses"]))


def summary(fit):
    poses = np.asarray(fit["poses"])
    pixels = np.max(np.abs(poses[:, :2]), axis=0)
    degrees = np.max(np.abs(poses[:, 2:]), axis=0)
    warning = (
        f"\n{fit['boundary_views']} views reached a fit limit. Inspect the curves."
        if fit.get("boundary_views")
        else ""
    )
    if "cylinder_shift_px" in fit:
        warning += f"\nCylinder constraint ±{fit['cylinder_tolerance_px']:.2f} px in X"
    return (
        f"{len(poses)} views · maximum absolute motion\n"
        f"X {pixels[0]:.2f} px · Y {pixels[1]:.2f} px\n"
        f"Angle {degrees[0]:.3f}° · pitch {degrees[1]:.3f}° · roll {degrees[2]:.3f}°" + warning
    )


class RigidAlignmentDialog(QtWidgets.QDialog):
    def __init__(self, parent, shape, geometry):
        super().__init__(parent)
        self.setWindowTitle("Rigid alignment · parallel beam")
        self.resize(650, 700)
        layout = QtWidgets.QVBoxLayout(self)
        self.fit = geometry.get("rigid_alignment")
        settings = (self.fit or {}).get("settings", {})
        n, h, w = shape
        info = QtWidgets.QLabel(
            f"Use all {n} views ({w} × {h}) to fit a single rigid object. "
            "Set the center and roll first. The fit uses a reduced 3D volume. "
            "Reconstruct selected rows at full resolution to verify it."
        )
        info.setWordWrap(True)
        layout.addWidget(info)
        form = QtWidgets.QFormLayout()
        layout.addLayout(form)
        self.fields = {}
        for key, title, low, high, default in (
            ("size", "Longest detector side (pixels)", 16, 160, 80),
            ("outer", "Alignment cycles", 1, 80, 12),
            ("inner", "Volume iterations per cycle", 1, 40, 6),
            ("pose_steps", "Pose iterations per cycle", 1, 40, 6),
            (
                "max_shift",
                "Translation limit per axis (pixels)",
                0.0,
                min(h, w) / 3,
                min(24.0, min(h, w) / 6),
            ),
            ("max_angle", "Rotation limit per axis (degrees)", 0.0, 10.0, 0.25),
            ("tv", "Total variation weight", 0.0, 10.0, 0.02),
        ):
            field = QtWidgets.QSpinBox() if isinstance(low, int) else QtWidgets.QDoubleSpinBox()
            if isinstance(field, QtWidgets.QDoubleSpinBox):
                field.setDecimals(3)
                field.setSingleStep(0.01 if key == "tv" else 0.1)
            field.setRange(low, high)
            field.setValue(settings.get(key, default))
            self.fields[key] = field
            form.addRow(title, field)
        self.pitch = QtWidgets.QCheckBox("Fit out-of-plane pitch (LEAP only)")
        self.pitch.setChecked(settings.get("pitch", True))
        form.addRow(self.pitch)
        self.seed = QtWidgets.QCheckBox("Start from current motion correction")
        self.seed.setEnabled(bool(self.fit or geometry.get("motion_shift_px")))
        self.seed.setChecked(self.seed.isEnabled())
        form.addRow(self.seed)
        self.track = (self.fit or {}).get("cylinder_shift_px", geometry.get("motion_shift_px"))
        self.constrain = QtWidgets.QCheckBox("Keep X close to the tracked cylinder")
        self.constrain.setEnabled(self.track is not None)
        self.constrain.setChecked(bool(self.fit and "cylinder_shift_px" in self.fit))
        self.constrain.setToolTip(
            "Use Track cylinder motion first. The bound applies throughout every pose update."
        )
        self.tolerance = QtWidgets.QDoubleSpinBox()
        self.tolerance.setRange(0, 100)
        self.tolerance.setSingleStep(0.1)
        self.tolerance.setValue((self.fit or {}).get("cylinder_tolerance_px", 0.5))
        self.tolerance.setSuffix(" px")
        self.tolerance.setEnabled(self.constrain.isChecked())
        self.constrain.toggled.connect(self.tolerance.setEnabled)
        form.addRow(self.constrain, self.tolerance)
        self.centroid = QtWidgets.QCheckBox("Initialize from attenuation centroid")
        self.centroid.setToolTip(
            "Disable for laterally truncated samples or strong stationary background."
        )
        self.centroid.setChecked(settings.get("centroid", True))

        def update_initializer():
            self.centroid.setDisabled(self.seed.isChecked() or self.constrain.isChecked())

        update_initializer()
        self.seed.toggled.connect(update_initializer)
        self.constrain.toggled.connect(update_initializer)
        form.addRow(self.centroid)
        note = QtWidgets.QLabel(
            "Limits are relative to the starting poses. For TomoPy trials disable pitch. "
            "Detector shifts and roll are resampled together, keeping the original image size. "
            "Check for exposed edges, drift and angles reaching their bounds."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        if self.fit:
            layout.addWidget(QtWidgets.QLabel(summary(self.fit)))
            tabs = QtWidgets.QTabWidget()
            layout.addWidget(tabs, 1)
            values = np.asarray(self.fit["poses"])
            for name, columns in (
                ("Translation (px)", ("X", "Y")),
                ("Rotation (°)", ("Angle", "Pitch", "Roll")),
            ):
                plot = pg.PlotWidget()
                plot.addLegend()
                plot.setLabel("bottom", "View index")
                for i, title in enumerate(columns):
                    plot.plot(
                        values[:, i + (2 if len(columns) == 3 else 0)],
                        name=title,
                        pen=pg.mkPen(("#28bba5", "#e89739", "#948bff")[i], width=2),
                    )
                tabs.addTab(plot, name)
        actions = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        actions.rejected.connect(self.reject)
        actions.addButton("Fit motion", QtWidgets.QDialogButtonBox.AcceptRole).clicked.connect(
            self.accept
        )
        if self.fit:
            actions.addButton(
                "Export poses…", QtWidgets.QDialogButtonBox.ActionRole
            ).clicked.connect(self.export)
        layout.addWidget(actions)

    def options(self):
        return dict(
            pitch=self.pitch.isChecked(),
            centroid=self.centroid.isChecked() and self.centroid.isEnabled(),
            cylinder_shift_px=self.track if self.constrain.isChecked() else None,
            cylinder_tolerance_px=self.tolerance.value(),
            **{k: v.value() for k, v in self.fields.items()},
        )

    def export(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export rigid motion", "poses.csv", "CSV (*.csv)"
        )
        if path:
            try:
                np.savetxt(
                    path,
                    np.column_stack((self.fit["angles_deg"], self.fit["poses"])),
                    delimiter=",",
                    comments="",
                    header="nominal_deg,dx_px,dy_px,delta_angle_deg,pitch_deg,delta_roll_deg",
                )
            except OSError as exc:
                QtWidgets.QMessageBox.warning(self, "Export failed", str(exc))
