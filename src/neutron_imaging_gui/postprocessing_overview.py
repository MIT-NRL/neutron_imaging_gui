"""Batch configuration for the selected reconstructed checkpoint."""

from math import prod

from qtpy import QtWidgets

from .postprocessing_jobs import STEPS
from .volume_bm4d import validate_shape
from .volume_postprocessing import POSTPROCESS_METHODS, _normalize_settings, _processing_dtype, ring_geometry
from .workspace import button, integer, label
from .working_volume import workflow


class PostprocessingOverview(QtWidgets.QWidget):
    def __init__(self, workspace):
        super().__init__()
        self.workspace = workspace
        self.owner = workspace.window
        self.handle = workspace.handle
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        shape = " × ".join(map(str, self.handle.volume.shape))
        layout.addWidget(label(f"Input · {self.handle.reconstruction_stage} · {shape} voxels"))
        layout.addWidget(label(
            "Select steps to run in order. The batch updates the postprocessed volume once. "
            "Open a step to edit its settings or preview it on the selected input.", muted=True))
        history = workflow(self.handle)["history"]
        if history:
            completed = QtWidgets.QGroupBox("Processing history")
            row = QtWidgets.QHBoxLayout(completed)
            self.history = QtWidgets.QComboBox()
            for index, entry in enumerate(history, 1):
                steps = entry["steps"]
                names = [POSTPROCESS_METHODS[steps[key]["method"]] if key == "filter" else title
                         for key, title in STEPS.items() if key in steps]
                self.history.addItem(f"{index}. " + " → ".join(names))
            self.history.setCurrentIndex(len(history) - 1)
            row.addWidget(self.history, 1)
            self.reprocess_button = button(
                "Reprocess", lambda: workspace.reprocess_entry(self.history.currentIndex()),
                tip="Rebuild the selected input and restore its settings. Save as first to keep the current version.",
            )
            row.addWidget(self.reprocess_button)
            layout.addWidget(completed)
            layout.addWidget(label("Reprocessing rebuilds earlier operations and replaces the postprocessed result. "
                                   "Use Save as to keep a version.", muted=True))
        group = QtWidgets.QGroupBox("Processing steps")
        grid = QtWidgets.QGridLayout(group)
        grid.setColumnStretch(1, 1)
        grid.setVerticalSpacing(12)
        self.enabled_steps = {}
        self.details = {}
        for row, (key, title) in enumerate(STEPS.items()):
            check = self.enabled_steps[key] = QtWidgets.QCheckBox(title)
            check.toggled.connect(self.refresh)
            grid.addWidget(check, row, 0)
            self.details[key] = label("", muted=True)
            grid.addWidget(self.details[key], row, 1)
            edit = button("Open", lambda _, step=key: self.edit(step))
            edit.setAccessibleName(f"Open {title}")
            grid.addWidget(edit, row, 2)
        layout.addWidget(group)
        self.cluster = QtWidgets.QGroupBox("Slurm settings")
        fields = QtWidgets.QFormLayout(self.cluster)
        options = self.owner._resources()
        self.partition = self.owner._partition_selector()
        fields.addRow("Partition", self.partition)
        fields.addRow(button("Refresh partitions", self.owner._discover_cluster_resources))
        self.cpu_spin = integer(options["cpus"], 1, 1024)
        self.memory_spin = integer(options["memory_gb"], 1, 100000)
        fields.addRow("CPUs", self.cpu_spin)
        fields.addRow("Memory (GiB)", self.memory_spin)
        self.cluster_fields = {}
        for key, title in (("account", "Account (optional)"),
                           ("walltime", "Walltime"), ("python", "Python executable")):
            field = self.cluster_fields[key] = QtWidgets.QLineEdit(options[key] or "")
            fields.addRow(title, field)
        self.email_check, self.email_edit = self.owner._shared_email_controls(fields)
        fields.addRow(label("Postprocessing uses CPUs only.", muted=True))
        self.export_when_complete = QtWidgets.QCheckBox("Export volume when complete")
        fields.addRow(self.export_when_complete)
        self.controls = QtWidgets.QGroupBox("Execution", self)
        settings = QtWidgets.QVBoxLayout(self.controls)
        layout.addStretch()
        self.storage = label("", muted=True)
        layout.addWidget(self.storage)
        self.status = label("")

        self.target = QtWidgets.QComboBox()
        self.target.addItems(["Local", "Cluster"])
        self.target.setAccessibleName("Postprocessing execution target")
        self.target.currentTextChanged.connect(self._target_changed)
        settings.addWidget(self.target)
        settings.addWidget(self.cluster)
        self.run_button = button("Process all steps", self.run, primary=True)

    def _target_changed(self, target):
        self.refresh()
        if target == "Cluster" and not self.owner._cluster_discovered:
            self.owner._discover_cluster_resources()

    def restore_steps(self, steps):
        for key in STEPS:
            if key not in steps:
                continue
            panel = self.workspace.step_panel(key)
            if key == "crop":
                panel.set_bounds(steps[key])
            else:
                settings = steps[key]
                if key == "rings" and "crop" in steps:
                    params = dict(settings["parameters"])
                    params["center_y"] += steps["crop"][1][0]
                    params["center_x"] += steps["crop"][2][0]
                    settings = {**settings, "parameters": params}
                panel.restore_settings(settings)
            self.enabled_steps[key].setChecked(True)
        self.refresh()

    def edit(self, key):
        self.enabled_steps[key].setChecked(True)
        self.workspace.open_section(key)

    def refresh(self, *_):
        cluster = self.target.currentText() == "Cluster"
        self.cluster.setVisible(cluster)
        self.run_button.setText("Submit all steps to cluster" if cluster else "Process all steps")
        self.steps = {}
        errors = []
        shape = self.handle.volume.shape[1:]
        y0 = x0 = 0
        for key, check in self.enabled_steps.items():
            if not check.isChecked():
                self.details[key].setText("Not selected")
                continue
            panel = self.workspace.step_panel(key)
            if key == "crop":
                bounds = self.steps[key] = panel.bounds()
                shape = tuple(hi - lo for lo, hi in bounds[1:])
                y0, x0 = bounds[1][0], bounds[2][0]
                self.details[key].setText(" · ".join(f"{axis} {lo}–{hi}" for axis, (lo, hi) in zip("ZYX", bounds)))
                if bounds == panel.full_bounds:
                    errors.append("Open Crop and select a smaller box.")
            else:
                settings = self.steps[key] = panel.settings()
                method = settings["method"]
                if method == "ring":
                    settings["parameters"]["center_y"] -= y0
                    settings["parameters"]["center_x"] -= x0
                params = ", ".join(f"{k} = {v if v is not None else 'auto'}"
                                   for k, v in settings["parameters"].items())
                self.details[key].setText(f"{POSTPROCESS_METHODS[method]} · {params}")
                if not panel._method_available() and not cluster:
                    errors.append(f"{POSTPROCESS_METHODS[method]} is unavailable locally.")
                try:
                    _, values = _normalize_settings(settings)
                    if method == "ring":
                        ring_geometry(shape, self.handle.volume_spacing_mm[1:],
                                      values["center_y"], values["center_x"])
                    if method == "bm4d":
                        depth = self.handle.volume.shape[0]
                        if "crop" in self.steps:
                            lo, hi = self.steps["crop"][0]
                            depth = hi - lo
                        validate_shape((depth, *shape))
                    if method == "bm3d_cpu" and min(shape) < 8:
                        errors.append("BM3D needs at least 8 × 8 voxels per axial slice.")
                except ValueError as exc:
                    errors.append(str(exc))
        if not self.steps:
            errors.append("Select at least one step to begin.")
        if self.owner._run_in_progress(str(self.handle.run_dir)):
            errors.append("This run already has an active job. See Jobs / Activity.")
        output = self.handle.volume.shape
        if "crop" in self.steps:
            output = tuple(hi - lo for lo, hi in self.steps["crop"])
        dtype = self.handle.volume.dtype
        if "filter" in self.steps or "rings" in self.steps:
            dtype = _processing_dtype(dtype)
        self.output_layout = output, dtype
        raw = prod(output) * dtype.itemsize
        size = self.owner.prepare_review._size(raw) if raw >= 1024**2 else f"{raw / 1024:.1f} KiB"
        dimensions = " × ".join(map(str, output))
        self.storage.setText(f"Postprocessed volume · {dimensions} voxels · {size} before compression" if self.steps else "")
        self.status.setText(" ".join(errors) or " → ".join(STEPS[key] for key in self.steps))
        self.run_button.setEnabled(not errors)

    def run(self):
        self.refresh()
        if self.run_button.isEnabled():
            resources = {**self.owner._resources(), "gpus": 0}
            export = None
            if self.target.currentText() == "Cluster":
                resources.update(cpus=self.cpu_spin.value(), memory_gb=self.memory_spin.value(),
                                 partition=self.partition.currentText().strip() or None)
                for key, field in self.cluster_fields.items():
                    resources[key] = field.text().strip() or None
                if self.export_when_complete.isChecked():
                    export = self.owner._choose_volume_export(self.handle, output_layout=self.output_layout)
                    if export is None:
                        return
            self.owner._run_postprocessing(self.handle, self.steps, self.target.currentText(), resources,
                                           export=export)
