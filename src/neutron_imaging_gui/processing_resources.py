"""Bounded tomography trials. Only the production backend publishes checkpoints."""
from copy import deepcopy
import shutil
from pathlib import Path

import numpy as np
from qtpy import QtCore, QtWidgets


def selection(shape, scope, index, start, stop):
    n, h, _ = shape
    if scope == "Selected projection":
        if not 0 <= index < n:
            raise ValueError(f"Select a projection between 0 and {n-1}.")
        return [index], (0,h)
    if scope == "Representative views":
        return np.linspace(0, n-1, min(5,n), dtype=int).tolist(), (0,h)
    if scope == "Detector rows":
        if not 0 <= start < stop <= h:
            raise ValueError(f"Choose a half-open row range within 0–{h}.")
        return list(range(n)), (start,stop)
    if scope != "Full scan":
        raise ValueError("Unknown processing scope")
    return list(range(n)), (0,h)


def footprint(shape, indices, rows):
    plane = int(np.prod(shape[1:])) * 4
    output = len(indices)*(rows[1]-rows[0])*shape[2]*4
    return 20*plane + 2*output + 128*1024**2, output


def preparation_ram_estimate(recipe, native_shape, cpus):
    """Plan a disk-backed run without applying the GUI node's allocation limits."""
    from math import ceil
    from neutron_imaging_tools.preparation_memory import (
        GIB, MIB, REFERENCE_ROWS, preparation_working_bytes,
    )
    from neutron_imaging_tools.workflow_runner import PROJECTION_CHUNK_ROWS, _geometry, _selected

    _, shape = _geometry(recipe, native_shape)
    height, width = shape
    count = len(_selected(recipe)[0])
    workers = min(cpus, count, 32)  # _frame_workers default cap
    prep = recipe["preparation"]
    stages = {}

    def stage(name, operation, concurrency=1, shared=0, **options):
        per_worker = preparation_working_bytes(operation, shape, **options)
        stages[name] = (shared + per_worker, shared + concurrency * per_worker)

    refs = recipe["input"]
    params = prep["reference_params"]
    halo = max(params.get("local_window", 5) // 2, params.get("edge_guard_size", 11) // 2 + 1)
    # Native TIFF decode is shared across the reference tile workers.
    stage("Merge", "references", min(cpus, 32, ceil(height / REFERENCE_ROWS)),
          shared=8 * int(np.prod(native_shape)), reference_halo=halo,
          reference_count=max(len(refs["white_files"]), len(refs["dark_files"])),
          reference_stride=params.get("noise_sample_stride", 8),
          reference_calibration=prep["reference_method"] == "mad_adaptive")
    if prep["outliers"]["enabled"]:
        stage("Raw outliers", "raw_filter", workers, source_shape=native_shape,
              shared=8 * height * width)
    if prep.get("white_alignment"):
        stage("Align", "white_alignment", source_shape=native_shape)
    stage("Normalize", "normalized", workers, shared=8 * height * width,
          source_shape=native_shape, dose_roi=prep["dose_roi"])
    if prep["normalized_outliers"]["enabled"]:
        stage("Transmission outliers", "transmission_filter", workers)
    ring = prep["ring_method"]
    if ring != "none":
        row = preparation_working_bytes("striped", shape, angle_count=count, stripe_method=ring)
        if ring in ("bm3d", "fourier_svd"):
            row += 192 * MIB + 8 * count * width  # isolated backend and transfers
        block = min(height, PROJECTION_CHUNK_ROWS)
        parallel = 1 if ring in ("bm3d", "fourier_svd", "vo_gpu") else min(cpus, block)
        storage = (16 if ring == "vo_gpu" else 4) * count * width
        stages["Stripes"] = (row + storage, row * parallel + storage * block)
    method = prep["denoise"]
    if method != "none":
        parallel = 1 if method in ("bm3d_cpu", "bm3d_gpu") else min(cpus, count)
        stage("Denoise", "preprocessed", parallel, denoise_method=method)
    stage("Attenuation", "attenuation", workers)

    # Stages run sequentially. Allow 1 GiB for the process and leave a quarter
    # of the remaining allocation free, as the backend's worker planner does.
    peak = max(stages, key=lambda name: stages[name][1])
    return {
        "shape": (count, height, width),
        "single_gib": 1 + ceil(max(one for one, _ in stages.values()) * 4 / (3 * GIB)),
        "suggested_gib": 1 + ceil(stages[peak][1] * 4 / (3 * GIB)),
        "peak": peak,
    }


def full_ram_stage(recipe, through, previous, progress, cancel):
    """Use production kernels and retain their verified outputs until Attenuation."""
    from neutron_imaging_tools.ram_preparation import RamPreparation
    from neutron_imaging_tools.workflow_runner import prepare_recipe

    store = RamPreparation()
    result = prepare_recipe(recipe, run_dir=store.root.parent, through=through,
                            ram_store=store, ram_source=previous, progress=progress, cancel_event=cancel)
    # Keep only inherited stages, not the whole previous branch or task callbacks.
    store.ram_source = store.ram_callbacks = None
    stage = result["completed_stage"]
    return ram_view(store, recipe, stage), f"{stage} · full scan", store


def ram_view(store, recipe, stage):
    """Expose a read-only selection of a full-scan RAM checkpoint to the browser."""
    group = store.open_stage(stage)
    data = {key: group[key] for key in group.array_keys()}
    if not recipe["input"]["dark_files"]:
        data.pop("dark", None)
    if stage == "references_aligned":
        data["white_alignment_result"] = group.attrs["metadata"]["white_alignment_result"]
    if "projections" in data:
        data.update(indices=list(range(data["projections"].shape[0])), row_offset=0)
    return data


def ram_stage(recipe, section, request, progress, cancel):
    from neutron_imaging_tools.advanced import _stripe_rows
    from .prepare_preview_inputs import PreparePreviewInputs, _cancel

    trial = deepcopy(recipe)
    prep = trial["preparation"]
    if section == "merge":
        prep["outliers"] = {"enabled": False}
        prep["white_alignment"] = None
        section = "raw"
    if section in ("raw", "alignment", "normalization"):
        prep["dose_roi"] = None
    source = PreparePreviewInputs(trial, process_cap=True, cancel_event=cancel)
    indices, rows = selection(source.shape, *request)
    peak, retained = footprint(source.shape, indices, rows)
    if section in ("raw", "alignment"):
        retained = 0
        peak = int(np.prod(source.frame_shape))*80 + 128*1024**2
    source._require_preview_memory(peak, "RAM trial including retained output")
    # Preserve the output reservation without charging it again as RSS grows.
    source.trial_headroom = max(0, source._preview_available_bytes() - retained)
    source._cache_limit = min(source._cache_limit, source.trial_headroom // 8)
    if section in ("raw", "alignment"):
        white, dark = source._normalization_references(progress, cancel)
        group = {"white": white}
        if source.refs["dark"]:
            group["dark"] = dark
        if section == "alignment":
            group["white_alignment_result"] = source.alignment_result()
            return group, "Aligned white field"
        return group, "Merged references" if "dark" in group else "Merged white · no dark correction"
    angles = [source.projection_angle(i) for i in indices]
    stripe = section in ("stripe","denoise") and source.prep["ring_method"] != "none"
    if stripe and len(indices) != source.shape[0]:
        raise ValueError("Stripe correction requires every angle. Choose Detector rows or Full scan.")
    lo, hi = rows
    if rows != (0,source.shape[1]) and section == "denoise":
        raise ValueError("Denoising needs complete projections. Choose Full scan or disable stripes for a local projection test.")
    # The GUI keeps the highest fraction it has seen. Each pass must own
    # a separate interval, including when stripes precede denoising.
    phases = 1 + int(stripe) + int(section == "denoise")
    span = 0.98 / phases

    def loading(fraction, message):
        progress(span * fraction, message)

    if section in ("stripe","normalized_outliers","denoise") and len(indices) == source.shape[0]:
        data = source.sinogram_rows(lo, hi, loading, cancel).copy()
        if stripe:
            method = source.prep["ring_method"]
            total = hi - lo

            def report(done):
                progress(span * (1 + done / total),
                         f"Stripe correction · {method} · {done}/{total} detector rows")

            report(0)
            _stripe_rows(data, method, source.prep["ring"], cancel_event=cancel, report=report)
    else:
        data = np.empty((len(indices), hi-lo, source.shape[2]), np.float32)
        for j, i in enumerate(indices):
            _cancel(cancel)
            if section in ("normalization","dose"):
                frame = source._normalized(i, None, cancel)
            else:
                frame, _ = source._before_denoising(i, None, cancel)
            data[j] = frame[lo:hi]
            loading((j+1)/len(indices), f"Projection {i} · {angles[j]:.4g}°")
    if section == "denoise":
        start = span * (phases - 1)
        progress(start, f"Denoising · 0/{len(indices)} projections")
        for j in range(len(indices)):
            _cancel(cancel)
            data[j], _ = source._denoise_frame(data[j], source.prep["denoise"],
                                               source.prep["denoise_params"], None, cancel)
            progress(start + span * (j+1)/len(indices),
                     f"Denoising projection {indices[j]} · {j+1}/{len(indices)}")
    _cancel(cancel)
    progress(0.99, "Checking source files before displaying the RAM result")
    if source._source_stats() != source._fingerprint:
        raise RuntimeError("Source files changed during the RAM trial.")
    label = f"{section} · {len(indices)} views · rows [{lo},{hi})"
    return dict(projections=data, angles_deg=angles, indices=indices, row_offset=lo), label


class ProcessingResources(QtWidgets.QGroupBox):
    def __init__(self, window):
        super().__init__("Processing resources")
        self.owner = window
        form = QtWidgets.QFormLayout(self)
        form.setRowWrapPolicy(form.WrapLongRows)
        def choices(label, items):
            box = QtWidgets.QComboBox()
            box.addItems(items)
            form.addRow(label,box)
            return box
        self.storage = choices("Working storage", ["Disk cache","RAM"])
        self.target = choices("Target", ["Local","Cluster"])
        self.compute = choices("Compute", ["Auto","CPU","GPU"])
        self.scope = choices("Scope", ["Full scan","Selected projection","Representative views","Detector rows"])
        self.start, self.stop = QtWidgets.QSpinBox(), QtWidgets.QSpinBox()
        for box in (self.start,self.stop):
            box.setRange(0,1000000)
        self.stop.setValue(1)
        self.range = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(self.range)
        row.setContentsMargins(0,0,0,0)
        row.addWidget(QtWidgets.QLabel("Rows [start, stop)"))
        row.addWidget(self.start)
        row.addWidget(self.stop)
        form.addRow(self.range)
        self.note = QtWidgets.QLabel("Select projection TIFFs to estimate the working set.")
        self.note.setWordWrap(True)
        form.addRow(self.note)
        for box in (self.storage,self.target,self.compute,self.scope):
            box.currentIndexChanged.connect(self.changed)
        for box in (self.start,self.stop):
            box.valueChanged.connect(self.changed)
        self.changed()

    def settings(self):
        return [box.currentIndex() for box in (self.storage,self.target,self.compute,self.scope)]+[self.start.value(),self.stop.value()]

    def restore(self, values):
        for box, value in zip((self.storage,self.target,self.compute,self.scope,self.start,self.stop),values):
            with QtCore.QSignalBlocker(box):
                if isinstance(box, QtWidgets.QComboBox):
                    box.setCurrentIndex(value)
                else:
                    box.setValue(value)
        self.changed()

    @property
    def ram(self):
        return self.storage.currentText() == "RAM"

    def request(self):
        return self.scope.currentText(), self.owner.prepare_review.frames.index.value(), self.start.value(), self.stop.value()

    def validate(self, *, production=False):
        w = self.owner
        if self.ram and self.target.currentIndex():
            raise ValueError("Cluster preparation requires a shared disk cache.")
        if production and self.ram and self.scope.currentText() != "Full scan":
            raise ValueError("Select Full scan in Dataset to prepare all projections for Geometry.")
        if not self.ram and self.scope.currentIndex():
            raise ValueError("Choose RAM for subsets. Disk cache requires explicit Full scan.")
        from .workspace_model import GPU_BM3D_LABEL, GPU_VO_LABEL
        gpu = w.ring_combo.currentText()==GPU_VO_LABEL or w.denoise_combo.currentText()==GPU_BM3D_LABEL
        if self.compute.currentText() == "GPU" and not gpu:
            raise ValueError("Choose a GPU method on Stripes or Denoise first.")
        if self.compute.currentText() == "CPU" and (gpu or w._prepare_gpu_count()):
            raise ValueError("Choose CPU methods and remove GPU reservations for CPU execution.")

    def changed(self, *_):
        self.range.setVisible(self.scope.currentText()=="Detector rows")
        w = self.owner
        if not getattr(w,"_live_ready",False) or w._updating:
            return
        w.session["processing_resources"] = self.settings()
        w.mark_dirty()
        self.update_estimate()
        w._apply_live_state()

    def update_estimate(self):
        w = self.owner
        try:
            self.validate()
            recipe = w._recipe(preview_section="raw", snapshot_only=True)
            from neutron_imaging_tools.workflow_runner import _selected
            paths, _ = _selected(recipe)
            key = paths[0], len(paths), str(recipe["loading"])
            if key != getattr(self,"_shape_key",None):
                self._shape = w._backend().prepared_shape(recipe)
                self._shape_key = key
            shape = self._shape
            indices, rows = selection(shape,*self.request())
            peak, output = footprint(shape, indices, rows)
            directory = Path(w.output_edit.text()).expanduser()
            while not directory.exists() and directory != directory.parent:
                directory = directory.parent
            free = shutil.disk_usage(directory).free/1024**3
            views = str(indices) if len(indices)<=6 else f"0–{indices[-1]}"
            storage = ("RAM until Attenuation · Save writes checkpoints" if self.scope.currentText() == "Full scan"
                       else "RAM trial only · no restart") if self.ram else f"Resumable · {free:.1f} GiB free"
            self.note.setText(f"Views {views} · rows [{rows[0]}, {rows[1]}) · {shape[2]} columns\n"
                              f"Trial estimate {peak/1024**3:.2f} GiB · output {output/1024**3:.2f} GiB\n"
                              f"{w.cpu_spin.value()} CPUs · {w.memory_spin.value()} GiB limit · {storage}")
        except (ValueError, RuntimeError, OSError, KeyError, TypeError, IndexError) as exc:
            self.note.setText(str(exc))
