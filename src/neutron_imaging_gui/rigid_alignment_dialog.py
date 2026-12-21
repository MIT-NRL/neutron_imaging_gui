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
    if fit.get("boundary_views") and fit.get("boundary_counts"):
        warning += "\nAt limit · " + " · ".join(
            f"{name} {count}"
            for name, count in zip(("X", "Y", "Angle", "Pitch", "Roll"), fit["boundary_counts"])
            if count
        )
    if "cylinder_shift_px" in fit:
        warning += f"\nCylinder constraint ±{fit['cylinder_tolerance_px']:.2f} px in X"
    if fit.get("levels"):
        level = fit["levels"][-1]
        warning += f"\nFinal grid {max(level['grid'])} px · using cycle {level['selected']} of {len(level['history'])}"
    if fit.get("column_bias"):
        warning += "\nDetector bias correction active"
    if fit.get("settings", {}).get("shell_strength"):
        warning += (
            "\nWall prior active" if fit["levels"][-1].get("axis_fit") else "\nWall fit unavailable"
        )
    return (
        f"{len(poses)} views · maximum absolute motion\n"
        f"X {pixels[0]:.2f} px · Y {pixels[1]:.2f} px\n"
        f"Angle {degrees[0]:.3f}° · pitch {degrees[1]:.3f}° · roll {degrees[2]:.3f}°" + warning
    )


class RigidAlignmentDialog(QtWidgets.QDialog):
    def __init__(self, parent, shape, geometry):
        super().__init__(parent)
        self.setWindowTitle("Rigid alignment · parallel beam")
        self.resize(720, 580)
        layout = QtWidgets.QVBoxLayout(self)
        self.fit = geometry.get("rigid_alignment")
        settings = (self.fit or {}).get("settings", {})
        n, h, w = shape
        info = QtWidgets.QLabel(
            f"Fit shifts and rotations across {n} prepared views ({w} × {h}). "
            "Set center and roll first, then verify the fit on your selected rows."
        )
        info.setWordWrap(True)
        layout.addWidget(info)
        pages = QtWidgets.QTabWidget()
        layout.addWidget(pages, 1)

        def page(title):
            body = QtWidgets.QWidget()
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(body)
            pages.addTab(scroll, title)
            return QtWidgets.QFormLayout(body)

        form = page("Fit settings")
        priors = page("Cylinder")
        advanced = page("Advanced")

        def check(text, tip, key):
            box = QtWidgets.QCheckBox(text)
            box.setChecked(settings.get(key, True))
            box.setToolTip(tip)
            form.addRow(box)
            return box

        self.multi = check(
            "Refine from coarse to fine",
            "Divide the cycle budget among grids. Carry poses forward within the original limits.",
            "multiscale",
        )
        self.adaptive = check(
            "Stop when stable and keep best cycle",
            "Stop after three small changes in both motion and fit cost on a grid.",
            "adaptive",
        )
        tips = {
            "size": "Longest side of the final fitting grid. Runtime grows rapidly above 160.",
            "outer": "Total cycles across all grids. Start with 12 and inspect the cost plot.",
            "inner": "Maximum 3D reconstruction steps before updating poses.",
            "pose_steps": "Maximum optimizer iterations for each motion update.",
            "max_shift": "Maximum change from the starting position in prepared pixels.",
            "max_angle": "Maximum change per axis from the starting orientation. Zero locks rotations.",
            "tv": "Higher weights suppress noise but may blur fine features.",
            "smoothness": "Penalize abrupt changes across successive views. Use zero for real vibration.",
            "bias_strength": "Estimate a fixed column offset from projection residuals. Test with stripe removal off.",
            "shell_strength": "Blend the estimated wall profile into the fitting volume only. Zero disables it.",
        }
        self.fields = {}
        for key, title, low, high, default in (
            ("size", "Final grid (pixels)", 16, 384, 96),
            ("outer", "Total alignment cycles", 1, 80, 12),
            ("inner", "Volume iterations per cycle", 1, 250, 6),
            ("pose_steps", "Pose iterations per cycle", 1, 40, 6),
            (
                "max_shift",
                "Translation limit per axis (pixels)",
                0.0,
                min(h, w) / 3,
                min(24.0, min(h, w) / 6),
            ),
            ("max_angle", "Rotation limit per axis (degrees)", 0.0, 10.0, 0.25),
            ("smoothness", "Motion smoothing", 0.0, 10.0, 0.0),
            ("bias_strength", "Detector bias correction", 0.0, 1.0, 0.0),
            ("shell_strength", "Cylinder wall weight", 0.0, 1.0, 0.0),
            ("tv", "Total variation weight", 0.0, 10.0, 0.02),
        ):
            field = QtWidgets.QSpinBox() if isinstance(low, int) else QtWidgets.QDoubleSpinBox()
            if isinstance(field, QtWidgets.QDoubleSpinBox):
                field.setDecimals(3)
                field.setSingleStep(0.01 if key == "tv" else 0.1)
            field.setRange(low, high)
            field.setValue(settings.get(key, default))
            self.fields[key] = field
            group = (
                priors
                if key == "shell_strength"
                else advanced
                if key in ("inner", "pose_steps", "tv", "smoothness", "bias_strength")
                else form
            )
            group.addRow(title, field)
            field.setToolTip(tips[key])
            group.labelForField(field).setToolTip(tips[key])
        self.plan = QtWidgets.QLabel()
        self.plan.setWordWrap(True)

        def refresh():
            k = self.fields["size"].value()
            count = self.fields["outer"].value()
            grids = (
                [
                    v
                    for v in (64, 96, 160, 256)
                    if v < 0.85 * min(k, max(h, w)) and min(h, w) * v / max(h, w) >= 12
                ]
                if self.multi.isChecked()
                else []
            )
            grids = (grids + [min(k, max(h, w))])[-count:]
            self.plan.setText(
                "Grid sequence   "
                + " → ".join(map(str, grids))
                + " px"
                + ("\nLarge CPU fit. Check a smaller grid first." if k > 160 else "")
            )

        for key in ("size", "outer"):
            self.fields[key].valueChanged.connect(refresh)
        self.multi.toggled.connect(refresh)
        refresh()
        form.addRow(self.plan)
        shell = settings.get("cylinder_shell") or [0, 0, 15]
        self.wall_fields = []
        for value, title, tip in zip(
            shell[:3],
            ("Center X offset", "Center Y offset", "Wall band half-width"),
            (
                "From the uncropped slice center. Positive points right.",
                "From the uncropped slice center. Positive points down.",
                "Search this far on each side of the estimated wall radius.",
            ),
        ):
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(-w if len(self.wall_fields) < 2 else 0.01, w)
            spin.setSuffix(" px")
            spin.setToolTip(tip)
            spin.setValue(value)
            priors.addRow(title, spin)
            self.wall_fields.append(spin)
        self.wall = QtWidgets.QLineEdit()
        self.wall.setPlaceholderText("One or more radii, e.g. 60, 115")
        self.wall.setText(", ".join(map(str, shell[3:])))
        self.wall.setToolTip("Distance from the common center to each wall, in prepared pixels.")
        priors.addRow("Wall radii (px)", self.wall)

        def enable_wall(value):
            for field in [*self.wall_fields, self.wall]:
                field.setEnabled(value > 0)

        self.fields["shell_strength"].valueChanged.connect(enable_wall)
        enable_wall(self.fields["shell_strength"].value())
        hint = QtWidgets.QLabel(
            "Set a positive weight to favor round, concentric walls. Leave at zero when measuring deformation."
        )
        hint.setWordWrap(True)
        priors.addRow(hint)
        caution = QtWidgets.QLabel(
            "Detector bias correction is experimental. Compare with stripe removal off. "
            "Leave motion smoothing at zero for abrupt vibration."
        )
        caution.setWordWrap(True)
        advanced.addRow(caution)
        self.pitch = QtWidgets.QCheckBox("Fit out-of-plane pitch (LEAP only)")
        self.pitch.setChecked(settings.get("pitch", True))
        self.pitch.setToolTip("Disable for TomoPy trials or TomoCuPy export.")
        form.addRow(self.pitch)
        self.seed = QtWidgets.QCheckBox("Start from current motion correction")
        self.seed.setEnabled(bool(self.fit or geometry.get("motion_shift_px")))
        self.seed.setChecked(self.seed.isEnabled())
        self.seed.setToolTip(
            "Start from the current saved fit. Limits are relative to this starting point. "
            "A successful refinement replaces the current fit."
        )
        form.addRow(self.seed)
        self.track = (self.fit or {}).get("cylinder_shift_px", geometry.get("motion_shift_px"))
        self.constrain = QtWidgets.QCheckBox("Keep X close to the tracked cylinder")
        self.constrain.setEnabled(self.track is not None)
        self.constrain.setChecked(bool(self.fit and "cylinder_shift_px" in self.fit))
        self.constrain.setToolTip(
            "Use Track cylinder first. The bound applies throughout every pose update."
        )
        self.tolerance = QtWidgets.QDoubleSpinBox()
        self.tolerance.setRange(0, 100)
        self.tolerance.setSingleStep(0.1)
        self.tolerance.setValue((self.fit or {}).get("cylinder_tolerance_px", 0.5))
        self.tolerance.setSuffix(" px")
        self.tolerance.setEnabled(self.constrain.isChecked())
        self.constrain.toggled.connect(self.tolerance.setEnabled)
        self.tolerance.setToolTip(
            "Allowed deviation from tracked X in prepared pixels. Zero locks X."
        )
        priors.insertRow(0, self.constrain, self.tolerance)
        track_hint = QtWidgets.QLabel(
            "Zero tolerance locks horizontal displacement to the tracked wall."
            if self.track is not None
            else "To constrain X, first use Track cylinder in Geometry. The wall fit below works independently."
        )
        track_hint.setWordWrap(True)
        priors.insertRow(1, track_hint)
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
            "Limits apply across all grids relative to the starting poses. Disable pitch for TomoPy."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        if self.fit:
            results = QtWidgets.QWidget()
            results_layout = QtWidgets.QVBoxLayout(results)
            results_layout.setContentsMargins(0, 0, 0, 0)
            tabs = QtWidgets.QTabWidget()
            results_layout.addWidget(tabs)
            pages.addTab(results, "Fit results")
            overview = QtWidgets.QLabel(summary(self.fit))
            overview.setWordWrap(True)
            results_layout.addWidget(overview)
            if self.fit.get("boundary_views"):
                note.setText(
                    f"{self.fit['boundary_views']} views reached a limit. See Fit results before refining."
                )
            levels = self.fit.get("levels") or [
                {"history": self.fit.get("history", []), "grid": self.fit.get("grid", [0])}
            ]
            if levels[-1]["history"]:
                plot = pg.PlotWidget()
                plot.addLegend(offset=(-12, 12))
                plot.setLabel("bottom", "Cycle within grid")
                plot.setLabel("left", "Fit cost / starting cost")
                for i, level in enumerate(levels):
                    values = np.array(level["history"])
                    y = values[:, 1] / max(values[0, 0], 1e-20)
                    selected = level.get("selected", len(y))
                    color = ("#28bba5", "#e89739", "#948bff", "#69bbef", "#ed89af")[i % 5]
                    plot.plot(
                        np.arange(1, len(y) + 1),
                        y,
                        pen=pg.mkPen(color, width=2),
                        name=f"{max(level['grid'])} px",
                    )
                    plot.plot(
                        [selected], [y[selected - 1]], pen=None, symbol="o", symbolBrush=color
                    )
                plot.setTitle("Lower is better · dots show retained cycles")
                tabs.addTab(plot, "Convergence")
                if all(level.get("changes") for level in levels):
                    plot = pg.PlotWidget()
                    plot.addLegend(offset=(-12, 12))
                    plot.setLabel("bottom", "Cycle within grid")
                    plot.setLabel("left", "RMS pose change (grid pixels)")
                    plot.setToolTip(
                        "Rotations are scaled to displacement at half the detector width."
                    )
                    for i, level in enumerate(levels):
                        delta = level["changes"]
                        plot.plot(
                            np.arange(1, len(delta) + 1),
                            delta,
                            pen=pg.mkPen(pg.intColor(i + 2, hues=8), width=2),
                            name=f"{max(level['grid'])} px",
                        )
                    tabs.addTab(plot, "Pose change")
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
        self.preview_after_fit = QtWidgets.QCheckBox("Reconstruct top, middle and bottom after fitting")
        self.preview_after_fit.setToolTip(
            "Preview the three selected rows with local LEAP FBP. Review the slices before accepting geometry."
        )
        layout.addWidget(self.preview_after_fit)
        actions = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        actions.rejected.connect(self.reject)
        run = actions.addButton(
            "Refine 3D fit" if self.fit else "Fit 3D motion", QtWidgets.QDialogButtonBox.AcceptRole
        )
        run.setDefault(True)
        run.clicked.connect(self.accept)
        if self.fit:
            actions.addButton(
                "Export poses…", QtWidgets.QDialogButtonBox.ActionRole
            ).clicked.connect(self.export)
        layout.addWidget(actions)

    def accept(self):
        try:
            self.options()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Check cylinder geometry", str(exc))
            return
        super().accept()

    def options(self):
        shell = None
        if self.fields["shell_strength"].value():
            try:
                shell = [field.value() for field in self.wall_fields] + [
                    float(v) for v in self.wall.text().split(",")
                ]
            except ValueError:
                shell = []
            if (
                len(shell) < 4
                or not np.isfinite(shell).all()
                or shell[2] <= 0
                or min(shell[3:]) <= shell[2]
                or np.any(np.diff(sorted(shell[3:])) < 2 * shell[2])
            ):
                raise ValueError(
                    "Enter radii larger than the band half-width. Leave at least two half-widths between walls."
                )
        return dict(
            multiscale=self.multi.isChecked(),
            adaptive=self.adaptive.isChecked(),
            cylinder_shell=shell,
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
