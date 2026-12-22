"""Preview and stream axial postprocessing into a derived reconstruction checkpoint."""

from __future__ import annotations

import hashlib
from importlib.util import find_spec
from concurrent.futures import CancelledError
from contextlib import nullcontext
from numbers import Integral
from threading import Event

import numpy as np
from qtpy import QtCore, QtWidgets
from scipy import ndimage

from neutron_imaging_tools.denoising import denoise_image, denoising_capabilities, validate_denoising
from neutron_imaging_tools.workflow import canonical_json, volume_checkpoint_spec, volume_read_array
from neutron_imaging_tools.workflow_runner import _cancel, _run_lock

from . import volume_bm4d
from .comparison_display import ComparisonDisplay
from .view_navigation import LinkedImageViews
from .volume_checkpoint import crop_bounds, crop_metadata, save_volume_crop
from .workspace import button
from .workspace_widgets import ImageCanvas


POSTPROCESS_STAGE_PREFIX = "volume-postprocessed-"
POSTPROCESS_METHODS = {
    "gaussian": "Gaussian",
    "median": "Median",
    "bm3d_cpu": "BM3D · CPU · 2D axial slices",
    "bm4d": "BM4D · CPU · 3D volume",
    "tv": "Total variation",
    "ring": "Radial ring correction",
}
_DENOISING_PARAMETERS = {"bm3d_cpu": ("sigma", "strength"), "tv": ("weight",)}


def postprocessing_capabilities():
    """Report available filter dependencies without initializing numerical backends."""
    dependencies = denoising_capabilities()
    available = find_spec("bm4d") is not None
    dependencies["bm4d"] = {
        "available": available,
        "reason": None if available else "Install the optional bm4d package (non-commercial use only).",
    }
    return {
        method: {
            "available": dependencies[method]["available"],
            "reason": dependencies[method]["reason"],
        } if method in dependencies else {"available": True, "reason": None}
        for method in POSTPROCESS_METHODS
    }


def postprocessing_worker(method):
    """Reuse one isolated native BM3D worker for the slices in the current job."""
    if method != "bm3d_cpu":
        return nullcontext()
    from neutron_imaging_tools._bm3d_worker import worker_scope
    from neutron_imaging_tools.resources import detect_local_limits

    limits = detect_local_limits()
    return worker_scope(limits.get("physical_cpus", limits["cpus"]))


def _normalize_settings(settings):
    method = settings.get("method")
    parameters = settings.get("parameters", {})
    if method == "bm4d":
        return method, volume_bm4d.parameters(parameters)
    if method in _DENOISING_PARAMETERS:
        keys = _DENOISING_PARAMETERS[method]
        unknown = set(parameters) - set(keys)
        if unknown:
            raise ValueError(f"Unsupported {POSTPROCESS_METHODS[method]} settings: {', '.join(sorted(unknown))}.")
        if method == "tv" and parameters.get("weight") == "auto":
            parameters = {**parameters, "weight": None}
        normalized = validate_denoising(method, parameters)
        if method == "bm3d_cpu" and normalized["sigma"] == 0:
            raise ValueError("Manual BM3D sigma must be positive in reconstructed intensity units.")
        return method, {key: normalized[key] for key in keys}
    if method == "gaussian":
        sigma = float(parameters["sigma"])
        if not np.isfinite(sigma) or not 0 < sigma <= 20:
            raise ValueError("Gaussian sigma must be between 0 and 20 pixels.")
        return method, {"sigma": sigma}
    if method not in ("median", "ring"):
        raise ValueError("Choose a volume postprocessing method.")
    width = parameters["width"]
    maximum = 31 if method == "median" else 101
    if not isinstance(width, Integral) or not 3 <= width <= maximum or width % 2 == 0:
        raise ValueError(f"Filter width must be an odd number from 3 to {maximum} pixels.")
    normalized = {"width": int(width)}
    if method == "ring":
        center_y, center_x = (float(parameters[key]) for key in ("center_y", "center_x"))
        strength = float(parameters["strength"])
        if not np.isfinite([center_y, center_x, strength]).all() or not 0 < strength <= 1:
            raise ValueError("Ring strength must be greater than 0 and at most 1, with a finite center.")
        normalized.update(center_y=center_y, center_x=center_x, strength=strength)
    return method, normalized


def _initial_center(handle):
    """Find the source axis in local coordinates, including legacy volume crops."""
    stage = handle.reconstruction_stage
    manifest = handle.store.manifest(stage)
    while stage.startswith(("volume-crop-", POSTPROCESS_STAGE_PREFIX)):
        key = "volume_crop" if stage.startswith("volume-crop-") else "volume_postprocessing"
        stage = manifest["metadata"][key]["source_stage"]
        manifest = handle.store.manifest(stage)
    metadata = manifest["metadata"]
    spacing = handle.volume_spacing_mm[1:]
    world_origin = metadata.get("world_origin_mm")
    if world_origin is not None:
        center = [-position / pitch for position, pitch in zip(world_origin[1:], spacing)]
    else:
        center = [(extent - 1) / 2 for extent in manifest["arrays"]["volume"]["shape"][1:]]
    source_indices = metadata.get("index_origin", (0, 0, 0))[1:]
    return tuple(
        axis - (current - source)
        for axis, current, source in zip(center, handle.volume_index_origin[1:], source_indices)
    )


def ring_geometry(shape, spacing, center_y, center_x):
    height, columns = shape
    scale_y, scale_x = np.asarray(spacing, dtype=np.float64) / min(spacing)
    radius = min(
        scale_y * center_y, scale_y * (height - 1 - center_y),
        scale_x * center_x, scale_x * (columns - 1 - center_x),
    )
    if radius < 3:
        raise ValueError("Ring correction needs a center with at least three pixels of full radial coverage.")
    return radius, scale_y, scale_x


class _RadialRingCorrection:
    """Estimate a high-pass radial median profile inside complete annuli."""

    def __init__(self, shape, spacing, *, width, center_y, center_x, strength):
        height, columns = shape
        radius, scale_y, scale_x = ring_geometry(shape, spacing, center_y, center_x)
        self.radii = np.arange(int(radius) + 1, dtype=np.float32)
        angle = np.linspace(0, 2 * np.pi, 720, endpoint=False, dtype=np.float32)[:, None]
        self.samples = np.asarray([
            center_y + np.sin(angle) * (self.radii / scale_y),
            center_x + np.cos(angle) * (self.radii / scale_x),
        ], dtype=np.float32)
        self.y = ((np.arange(height, dtype=np.float32) - center_y) * scale_y)[:, None]
        self.x = ((np.arange(columns, dtype=np.float32) - center_x) * scale_x)[None, :]
        self.width = width
        self.strength = strength

    def __call__(self, image):
        polar = ndimage.map_coordinates(image, self.samples, order=1, mode="nearest", prefilter=False)
        valid = np.isfinite(polar)
        supported = np.count_nonzero(valid, axis=0) >= len(polar) * 0.75
        if np.count_nonzero(supported) < 3:
            return image.copy()
        profile = np.nanmedian(np.where(valid[:, supported], polar[:, supported], np.nan), axis=0)
        filled = np.interp(self.radii, self.radii[supported], profile)
        background = ndimage.median_filter(filled, size=self.width, mode="nearest")
        correction = (filled - background) * self.strength
        correction[~supported] = 0
        correction[[0, -1]] = 0
        result = image.copy()
        for first in range(0, image.shape[0], 256):
            rows = slice(first, first + 256)
            offsets = np.interp(np.hypot(self.y[rows], self.x), self.radii, correction, right=0)
            result[rows] -= offsets
        return result


def _filter_budget(settings, shape, dtype):
    """Check new read and scratch buffers before decoding the next block."""
    if "memory_gb" not in settings:
        return
    from neutron_imaging_tools.preparation_memory import preparation_available_bytes

    pixels = int(np.prod(shape))
    plane = int(np.prod(shape[-2:]))
    required = (2 * pixels + 8 * plane) * np.dtype(dtype).itemsize
    if required > preparation_available_bytes(settings["memory_gb"]):
        raise MemoryError("Volume filter buffers exceed the remaining application budget.")


def _plane_filter(shape, spacing, method, parameters, *, cancel_event=None, memory_gb=None):
    if method == "ring":
        return _RadialRingCorrection(shape, spacing, **parameters)
    if method in _DENOISING_PARAMETERS:
        status = postprocessing_capabilities()[method]
        if not status["available"]:
            raise ImportError(f"{POSTPROCESS_METHODS[method]} unavailable. {status['reason']}.")
        if method == "bm3d_cpu" and min(shape) < 8:
            raise ValueError("BM3D needs at least 8 × 8 voxels per axial slice.")
        # TV with a manual weight does not need to estimate sigma.
        if method == "tv" and parameters.get("weight") is not None:
            parameters = {**parameters, "sigma": 0.0}

        def denoise(image):
            try:
                options = {}
                if memory_gb is not None:
                    from neutron_imaging_tools import preparation_memory

                    available = preparation_memory.preparation_available_bytes(memory_gb)
                    if not available:
                        raise MemoryError("No application budget remains for denoising.")
                    options["memory_budget_mb"] = available / 1024**2
                    if hasattr(preparation_memory, "application_headroom"):
                        options["planned_headroom"] = True
                filtered = denoise_image(image, method, parameters, cancel_event=cancel_event, **options)
            except InterruptedError:
                _cancel(cancel_event)
                raise
            return filtered.astype(image.dtype, copy=False)

        return denoise

    def apply(image):
        finite = np.isfinite(image)
        if method == "gaussian":
            sigma = parameters["sigma"]
            if finite.all():
                return ndimage.gaussian_filter(image, sigma)
            weights = ndimage.gaussian_filter(finite.astype(image.dtype), sigma)
            smooth = ndimage.gaussian_filter(np.where(finite, image, 0), sigma)
            return np.divide(smooth, weights, out=image.copy(), where=finite & (weights > 0))
        width = parameters["width"]
        if finite.all():
            return ndimage.median_filter(image, size=width)
        surrounded = ndimage.minimum_filter(finite, size=width)
        filtered = ndimage.median_filter(np.where(finite, image, 0), size=width)
        return np.where(surrounded, filtered, image)

    return apply


def _processing_dtype(dtype):
    dtype = np.dtype(dtype)
    return dtype if dtype.kind == "f" and dtype.itemsize >= 4 else np.dtype(np.float32)


def preview_volume_postprocessing(handle, index, settings, *, cancel_event=None, progress=None):
    """Return a sampled source and full filtered axial plane for display."""
    volume = handle.volume
    if volume is None:
        raise ValueError("Open a reconstructed volume before applying postprocessing.")
    if not isinstance(index, Integral) or not 0 <= index < volume.shape[0]:
        raise ValueError("Choose an axial slice within the reconstructed volume.")
    _cancel(cancel_event)
    method, parameters = _normalize_settings(settings)
    if method == "bm4d":
        return volume_bm4d.preview(volume, index, parameters, settings,
                                   _processing_dtype(volume.dtype), cancel_event, progress)
    process = _plane_filter(
        volume.shape[1:], handle.volume_spacing_mm[1:], method, parameters,
        cancel_event=cancel_event, memory_gb=settings.get("memory_gb"),
    )
    _filter_budget(settings, volume.shape[1:], _processing_dtype(volume.dtype))
    before = np.asarray(volume[index, :, :], dtype=_processing_dtype(volume.dtype))
    with postprocessing_worker(method):
        after = process(before)
    _cancel(cancel_event)
    step = max(1, (max(before.shape) + 1199) // 1200)
    return np.ascontiguousarray(before[::step, ::step]), after, step


def save_volume_postprocessing(handle, settings, *, progress=None, cancel_event=None):
    """Process one filter using the same checkpoint format as a one-step batch."""
    key = "rings" if settings.get("method") == "ring" else "filter"
    return save_volume_steps(handle, {key: settings}, progress=progress, cancel_event=cancel_event)


def save_volume_steps(handle, steps, *, progress=None, cancel_event=None, output=None):
    """Read just the requested box and apply all filters in one pass per axial plane."""
    if handle.volume is None:
        raise ValueError("Open a reconstructed volume before applying postprocessing.")
    if not steps or set(steps) - {"crop", "filter", "rings"}:
        raise ValueError("Select valid postprocessing steps.")
    if set(steps) == {"crop"}:
        return save_volume_crop(handle, steps["crop"], progress=progress, cancel_event=cancel_event, output=output)
    source_stage = handle.reconstruction_stage
    store = handle.store
    spacing = handle.volume_spacing_mm
    bounds = [[0, length] for length in handle.volume.shape]
    normalized = {}
    metadata = {
        **handle.volume_metadata,
        "voxel_spacing_mm": list(spacing),
        "index_origin": list(handle.volume_index_origin),
    }
    if handle.volume_world_origin_mm is not None:
        metadata["world_origin_mm"] = list(handle.volume_world_origin_mm)
    if "crop" in steps:
        bounds = normalized["crop"] = crop_bounds(steps["crop"], handle.volume.shape)
        metadata = crop_metadata(handle, bounds)
    filters = []
    for key in ("filter", "rings"):
        if key in steps:
            method, parameters = _normalize_settings(steps[key])
            if (method == "ring") != (key == "rings"):
                raise ValueError("Choose the appropriate filter for each step.")
            normalized[key] = {"method": method, "parameters": parameters}
            filters.append(key)
    shape = tuple(hi - lo for lo, hi in bounds)
    volumetric = normalized[filters[0]]["method"] == "bm4d"
    operation = {"version": 1, "source_stage": source_stage, **normalized[filters[-1]]}
    if volumetric:
        from . import package_version

        volume_bm4d.validate_shape(shape)
        if find_spec("bm4d") is None:
            raise ImportError("Install the optional bm4d package in the processing environment.")
        workers = volume_bm4d.Workers(steps["filter"], shape, _processing_dtype(handle.volume.dtype))
        operation["bm4d"] = {
            "version": package_version("bm4d"), "core_zyx": list(workers.core),
            "halo": volume_bm4d.HALO,
            "noise_estimator": "haar_3d_mad" if normalized["filter"]["parameters"]["sigma"] is None else "manual",
        }
    if len(normalized) > 1:
        operation.update(version=2, steps=normalized)
    metadata["volume_postprocessing"] = operation
    with _run_lock(handle.run_dir):
        _cancel(cancel_event)
        if output:
            volume = handle.volume
            store, name, source_stage = output.prepare(metadata, normalized)
        else:
            source = store.manifest(source_stage)
            name = POSTPROCESS_STAGE_PREFIX + hashlib.sha256(
                canonical_json({"source": source["identity"], "operation": operation}).encode()
            ).hexdigest()[:16]
            if store.stage_path(name).exists():
                store.open_stage(name, expected_metadata=metadata, parent=source_stage, verify_data=True)
                if progress is not None:
                    progress(1, "Reopened saved postprocessing")
                return name
            volume = volume_read_array(store.open_stage(source_stage)["volume"])
        (z0, _), (y0, y1), (x0, x1) = bounds
        dtype = _processing_dtype(volume.dtype)
        processes = [
            _plane_filter(shape[1:], spacing[1:], **normalized[key],
                          cancel_event=cancel_event, memory_gb=steps[key].get("memory_gb"))
            for key in filters if normalized[key]["method"] != "bm4d"
        ]
        spec = volume_checkpoint_spec(shape, dtype)
        depth = workers.core[0] if volumetric else spec["chunks"][0]
        writer = store.create_stage(
            name, {"volume": spec}, metadata, parent=source_stage, cancel_event=cancel_event, archive=True,
        )
        try:
            pool = workers if volumetric else postprocessing_worker(normalized[filters[0]]["method"])
            with pool:
                for start in range(0, shape[0], depth):
                    _cancel(cancel_event)
                    stop = min(start + depth, shape[0])
                    _filter_budget(steps[filters[0]], (stop - start, *shape[1:]), dtype)
                    if volumetric:
                        block = volume_bm4d.filter_slab(
                            volume, bounds, start, stop, dtype, normalized["filter"]["parameters"],
                            progress, cancel_event, workers=workers,
                        )
                    else:
                        block = np.asarray(volume[z0 + start:z0 + stop, y0:y1, x0:x1], dtype=dtype)
                    for offset in range(len(block)):
                        for process in processes:
                            _cancel(cancel_event)
                            block[offset] = process(block[offset])
                        if progress is not None and not volumetric:
                            position = start + offset + 1
                            progress(0.96 * position / shape[0], f"Postprocessing slice {position}/{shape[0]}")
                    writer.write_block("volume", slice(start, stop), block)
                    del block
            if progress is not None:
                progress(0.98, "Verifying derived volume checkpoint…")
            writer.finalize()
        except BaseException:
            writer.abort()
            raise
    return name


class _PreviewSignals(QtCore.QObject):
    progress = QtCore.Signal(float, str)
    finished = QtCore.Signal(object, str)


class _Preview(QtCore.QRunnable):
    def __init__(self, handle, index, settings, *, full_resolution=False, cropped=False):
        super().__init__()
        self.handle = handle
        self.index = index
        self.settings = settings
        self.full_resolution = full_resolution
        self.cropped = cropped
        self.signals = _PreviewSignals()
        self.cancel = Event()

    def run(self):
        try:
            if self.settings is None:
                volume = self.handle.volume
                step = 1 if self.full_resolution else max(1, (max(volume.shape[1:]) + 1199) // 1200)
                _, y, x = volume_bm4d.preview_bounds(volume.shape, self.cropped)
                source = np.asarray(volume[self.index, slice(*y, step), slice(*x, step)],
                                    dtype=_processing_dtype(volume.dtype))
                self.signals.finished.emit((source, None, step), "")
                return
            result = preview_volume_postprocessing(
                self.handle, self.index, self.settings, cancel_event=self.cancel, progress=self.signals.progress.emit,
            )
            self.signals.finished.emit(result, "")
        except CancelledError:
            self.signals.finished.emit(None, "Postprocessing cancelled.")
        except (OSError, ValueError, KeyError, RuntimeError, MemoryError, ImportError) as exc:
            self.signals.finished.emit(None, str(exc))


class VolumeSliceComparison(QtWidgets.QWidget):
    """Three linked views with shared intensity levels and a signed difference."""

    def __init__(self, spacing, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.display = ComparisonDisplay(editable=True)
        layout.addWidget(self.display)
        self.linked_views = LinkedImageViews()
        self._shape = None
        self.canvases = [ImageCanvas(title) for title in ("Before", "After", "After − before")]
        planes = QtWidgets.QHBoxLayout()
        _, dy, dx = spacing
        for canvas in self.canvases:
            canvas.view_box.setAspectLocked(True, ratio=dx / dy)
            self.linked_views.add(canvas)
            planes.addWidget(canvas, 1)
        layout.addLayout(planes, 1)

    def clear(self):
        self.display.clear()

    def show_slices(self, before, after, stride, units):
        if self._shape != before.shape:
            self.linked_views.reset()
            self._shape = before.shape
        for canvas in self.canvases:
            canvas.pixel_stride = (stride, stride)
        if after is None:
            with self.linked_views.updating_images():
                self.display.set_input(self.canvases, before, "Input volume", units)
            return
        self.canvases[1].show()
        with np.errstate(invalid="ignore"):
            difference = after - before
        with self.linked_views.updating_images():
            self.display.set_images(
                self.canvases, before, after, difference, titles=("Before", "After", "After − before"), units=units,
            )


class VolumeFilterPanel(QtWidgets.QWidget):
    """Preview an axial filter and request a derived checkpoint."""

    saveRequested = QtCore.Signal()
    analyzeRequested = QtCore.Signal()
    previewProgress = QtCore.Signal(object, str)  # completed fraction, or None on cancellation

    def __init__(self, handle, slice_index=0, parent=None, *, methods=None, auto_preview=False, memory_budget=None, embedded=False,
                 cpu_budget=None, pool=None):
        super().__init__(parent)
        self.handle = handle
        self.memory_budget = memory_budget
        self._pool = pool or QtCore.QThreadPool.globalInstance()
        self.cpu_budget = cpu_budget
        self._auto_preview = auto_preview
        self._embedded = embedded
        self._busy = False
        shape = handle.volume.shape
        body = QtWidgets.QHBoxLayout(self)
        body.setContentsMargins(0, 0, 0, 0)
        layout = QtWidgets.QVBoxLayout()
        body.addLayout(layout, 1)
        source = QtWidgets.QLabel(f"Input · {handle.reconstruction_stage}")
        source.setWordWrap(True)
        source.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(source)
        self.controls = QtWidgets.QGroupBox("Filter settings", self)
        sidebar = QtWidgets.QVBoxLayout(self.controls)
        if not embedded:
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(self.controls)
            scroll.setMinimumWidth(250)
            scroll.setMaximumWidth(310)
            body.addWidget(scroll)
        self.method = QtWidgets.QComboBox()
        self.method.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.method.setAccessibleName("Postprocessing method")
        capabilities = postprocessing_capabilities()
        for key, title in POSTPROCESS_METHODS.items():
            if methods is not None and key not in methods:
                continue
            capability = capabilities.get(key, {})
            available = capability.get("available", True)
            self.method.addItem(title if available else f"{title} (unavailable)", key)
            if not available:
                item = self.method.model().item(self.method.count() - 1)
                item.setEnabled(False)
                item.setToolTip(capability.get("reason", ""))
        if self.method.count() > 1:
            method_label = QtWidgets.QLabel("Method")
            method_label.setBuddy(self.method)
            sidebar.addWidget(method_label)
            sidebar.addWidget(self.method)
        else:
            self.method.hide()
        self.sigma = self._decimal(1, 0.1, 20, 0.1)
        self.auto_noise = QtWidgets.QCheckBox("Estimate per axial slice")
        self.auto_noise.setChecked(True)
        self.noise = self._decimal(0.01, 1e-7, 1e6, 0.001, decimals=7)
        self.bm3d_strength = self._decimal(1, 0.05, 10, 0.05)
        self.width = QtWidgets.QSpinBox()
        self.width.setRange(3, 101)
        self.width.setSingleStep(2)
        self.width.setValue(5)
        self.strength = self._decimal(0.5, 0.05, 1, 0.05)
        cy, cx = _initial_center(handle) if self.method.findData("ring") >= 0 else (0.0, 0.0)
        center_range = max(*shape, abs(cy), abs(cx))
        self.center_y = self._decimal(cy, -center_range, center_range, 0.5)
        self.center_x = self._decimal(cx, -center_range, center_range, 0.5)
        self.fields = (
            ("Sigma (pixels)", self.sigma, ("gaussian",)),
            ("Noise or weight", self.auto_noise, ("bm3d_cpu", "bm4d", "tv")),
            ("Manual value (reconstruction units)", self.noise, ("bm3d_cpu", "bm4d", "tv")),
            ("Denoising strength", self.bm3d_strength, ("bm3d_cpu", "bm4d")),
            ("Odd width (pixels)", self.width, ("median", "ring")),
            ("Strength", self.strength, ("ring",)),
            ("Center row Y", self.center_y, ("ring",)),
            ("Center column X", self.center_x, ("ring",)),
        )
        self._field_labels = {}
        for title, control, _ in self.fields:
            field_label = self._field_labels[control] = QtWidgets.QLabel(title)
            field_label.setWordWrap(True)
            field_label.setBuddy(control)
            sidebar.addWidget(field_label)
            sidebar.addWidget(control)
            signal = control.toggled if control is self.auto_noise else control.valueChanged
            signal.connect(self._method_changed if control is self.auto_noise else self._schedule_preview)
        self.ring_note = QtWidgets.QLabel(
            "The radial filter corrects thin rings where a complete circle fits inside this volume. "
            "Inspect the difference around circular sample features."
        )
        self.ring_note.setWordWrap(True)
        sidebar.addWidget(self.ring_note)
        self.center_preview = QtWidgets.QCheckBox("Quick preview · center 96 × 96")
        self.center_preview.toggled.connect(self._schedule_preview)
        sidebar.addWidget(self.center_preview)
        self.bm4d_note = QtWidgets.QLabel(
            "Preview uses up to 12 neighboring slices on each side. "
            "Large slices can take time. Process all uses deeper blocks and may differ slightly. "
            "Non-commercial use only."
        )
        self.bm4d_note.setWordWrap(True)
        sidebar.addWidget(self.bm4d_note)
        self.method.currentIndexChanged.connect(self._method_changed)

        scrub = QtWidgets.QHBoxLayout()
        self.z = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.z.setAccessibleName("Axial slice")
        self.z.setRange(0, shape[0] - 1)
        self.z.setValue(slice_index)
        self.z.setTracking(False)
        self.slice_label = QtWidgets.QLabel()
        scrub.addWidget(self.slice_label)
        scrub.addWidget(self.z, 1)
        layout.addLayout(scrub)
        self.comparison = VolumeSliceComparison(handle.volume_spacing_mm, self)
        self.canvases = self.comparison.canvases
        self.display = self.comparison.display
        layout.addWidget(self.comparison, 1)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        self.status.setProperty("muted", True)

        self.preview_button = button("Preview", self._request_preview, symbol="play",
                                     tip="Compare the source, filtered slice and signed change.")
        if auto_preview:
            self.preview_button.hide()
        self.save_button = button("Process all", primary=True,
                                  tip="Apply this filter to every axial slice and save a checkpoint.")
        self.save_button.clicked.connect(self.saveRequested)
        self.analyze_button = button("Analyze preview", tip="Measure or export the filtered preview.")
        self.analyze_button.clicked.connect(self.analyzeRequested)
        if not embedded:
            layout.addWidget(self.status)
            actions = QtWidgets.QHBoxLayout()
            for action in (self.preview_button, self.save_button, self.analyze_button):
                actions.addWidget(action, 1)
            layout.addLayout(actions)
        self._task = None
        self._source = None
        self._filtered_preview = None
        self._pending = None
        self._closed = False
        self._generation = 0
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._start_preview)
        self.z.valueChanged.connect(self._schedule_preview)
        self._method_changed()

    @staticmethod
    def _decimal(value, minimum, maximum, step, *, decimals=3):
        control = QtWidgets.QDoubleSpinBox()
        control.setDecimals(decimals)
        control.setRange(minimum, maximum)
        control.setSingleStep(step)
        control.setValue(value)
        return control

    @property
    def slice_index(self):
        return self.z.value()

    @property
    def preview_image(self):
        return self._filtered_preview

    def settings(self):
        method = self.method.currentData()
        if method == "gaussian":
            parameters = {"sigma": self.sigma.value()}
        elif method == "median":
            parameters = {"width": self.width.value()}
        elif method in ("bm3d_cpu", "bm4d"):
            parameters = {"sigma": None if self.auto_noise.isChecked() else self.noise.value(),
                          "strength": self.bm3d_strength.value()}
        elif method == "tv":
            parameters = {"weight": None if self.auto_noise.isChecked() else self.noise.value()}
        elif method == "ring":
            parameters = {"width": self.width.value(), "strength": self.strength.value(),
                          "center_y": self.center_y.value(), "center_x": self.center_x.value()}
        else:
            parameters = {}
        settings = {"method": method, "parameters": parameters}
        if method == "bm4d" and self.cpu_budget is not None:
            settings["cpus"] = self.cpu_budget()
        if self.memory_budget is not None:
            settings["memory_gb"] = self.memory_budget()
        return settings

    def restore_settings(self, operation):
        method = operation["method"]
        parameters = operation["parameters"]
        self.method.setCurrentIndex(self.method.findData(method))
        if method == "gaussian":
            self.sigma.setValue(parameters["sigma"])
        elif method in ("bm3d_cpu", "bm4d", "tv"):
            value = parameters["weight" if method == "tv" else "sigma"]
            self.auto_noise.setChecked(value is None)
            if value is not None:
                self.noise.setValue(value)
            if method in ("bm3d_cpu", "bm4d"):
                self.bm3d_strength.setValue(parameters["strength"])
        else:
            self.width.setValue(parameters["width"])
            if method == "ring":
                self.strength.setValue(parameters["strength"])
                self.center_y.setValue(parameters["center_y"])
                self.center_x.setValue(parameters["center_x"])

    def _method_changed(self, *_):
        method = self.method.currentData()
        self.ring_note.setVisible(method == "ring")
        self.bm4d_note.setVisible(method == "bm4d")
        self.center_preview.setVisible(method == "bm4d" and max(self.handle.volume.shape[1:]) > 96)
        self.auto_noise.setText("Estimate per 3D block" if method == "bm4d" else "Estimate per axial slice")
        self.save_button.setToolTip("Process the entire volume and advance to the next step."
                                    if self._embedded else "Apply this filter to every axial slice and save a checkpoint.")
        if method in ("bm3d_cpu", "bm4d", "tv"):
            name = "TV weight" if method == "tv" else "Noise sigma"
            self._field_labels[self.auto_noise].setText(name)
            self._field_labels[self.noise].setText(f"{name} (reconstruction units)")
        self.width.setMaximum(31 if method == "median" else 101)
        self.width.setToolTip(
            "Width of the radial background window. Use an odd width larger than the rings."
            if method == "ring" else "Size of the square median-filter window."
        )
        for _, control, modes in self.fields:
            visible = method in modes and (control is not self.noise or not self.auto_noise.isChecked())
            self._field_labels[control].setVisible(visible)
            control.setVisible(visible)
        self._schedule_preview()

    def _cropped(self):
        return self.method.currentData() == "bm4d" and self.center_preview.isChecked()

    def _schedule_preview(self, *_):
        if self._bm4d_running():
            self.previewProgress.emit(None, "BM4D preview cancelled.")
        self._generation += 1
        if self._task is not None:
            self._task.cancel.set()
        self._pending = None
        self._timer.stop()
        self._filtered_preview = None
        source_z = self.handle.volume_index_origin[0] + self.slice_index
        self.slice_label.setText(f"Axial Z {source_z:g}")
        self.status.setText(self._preview_prompt())
        if (self._source is not None and self._source[0] == (self.slice_index, self._cropped())
                and (self.method.currentData() != "bm4d" or self._source[2] == 1)):
            _, before, step = self._source
            self.comparison.show_slices(before, None, step, self._units())
        else:
            self.comparison.clear()
            if not self._auto_preview:
                self.status.setText("Loading input slice…")
                self._pending = (self._generation, self.slice_index, None)
                self._timer.start(0)
        self._sync_actions()
        if self._auto_preview:
            self._request_preview()

    def _preview_prompt(self):
        if self._cropped():
            return "Preview the center at native resolution. Uncheck Quick preview for the whole slice."
        if self.method.currentData() == "bm4d":
            return "Preview the whole axial slice with neighboring slices for 3D context."
        return "Preview this axial slice to compare the filter."

    def _units(self):
        return {"inverse_mm": "mm⁻¹", "inverse_pixel": "pixel⁻¹"}.get(
            self.handle.volume_metadata.get("units"), ""
        )

    def _request_preview(self):
        if not self._method_available():
            return
        if self._bm4d_running():
            self._task.cancel.set()
            self.status.setText("Cancelling preview…")
            self._sync_actions()
            return
        settings = self.settings()
        if self._cropped():
            settings["center_preview"] = True
        self._pending = (self._generation, self.slice_index, settings)
        self.status.setText("Preparing preview…")
        self._timer.start(120 if self._auto_preview else 0)
        self._sync_actions()

    def _method_available(self):
        index = self.method.currentIndex()
        return index >= 0 and self.method.model().item(index).isEnabled()

    def set_busy(self, busy):
        self._busy = busy
        self._sync_actions()

    def _bm4d_running(self):
        return (self._task is not None and self._active_generation == self._generation
                and (self._task.settings or {}).get("method") == "bm4d")

    def _sync_actions(self):
        running = self._bm4d_running()
        self.preview_button.setText("Cancel preview" if running else "Preview")
        if running:
            self.preview_button.setEnabled(not self._task.cancel.is_set())
        else:
            self.preview_button.setEnabled(
                not self._busy and self._method_available()
                and (self._pending is None or self._pending[2] is None)
                and (self._task is None or self._task.settings is None)
            )
        ready = not self._busy and self._filtered_preview is not None and not running
        self.save_button.setEnabled(ready)
        self.analyze_button.setEnabled(ready and not self._cropped())

    def _start_preview(self):
        if self._task is None and self._pending is not None:
            self._active_generation, index, settings = self._pending
            self._pending = None
            self._task = _Preview(self.handle, index, settings, full_resolution=self.method.currentData() == "bm4d",
                                  cropped=self._cropped())
            self._task.signals.finished.connect(self._preview_finished)
            self._task.signals.progress.connect(self._preview_progress)
            self._sync_actions()
            if self._bm4d_running():
                self.previewProgress.emit(0.0, "Preparing BM4D preview…")
            self._pool.start(self._task)

    def _preview_progress(self, fraction, message):
        if not self._closed and self._bm4d_running() and not self._task.cancel.is_set():
            self.status.setText(message)
            self.previewProgress.emit(fraction, message)

    def _preview_finished(self, result, error):
        bm4d = self._bm4d_running()
        self._task = None
        if self._closed:
            return
        if self._active_generation == self._generation:
            if result is None:
                self.status.setText(error)
                if bm4d:
                    self.previewProgress.emit(None, error)
            else:
                before, after_full, step = result
                self._source = ((self.slice_index, self._cropped()), before, step)
                self._filtered_preview = after_full
                after = None if after_full is None else np.ascontiguousarray(after_full[::step, ::step])
                self.comparison.show_slices(before, after, step, self._units())
                if self._pending is None:
                    message = (self._preview_prompt() if after is None else
                               "Process all applies this filter to every axial slice and opens Compare.")
                    if self.method.currentData() == "bm4d" and after is not None:
                        self.previewProgress.emit(1.0, "BM4D preview complete.")
                        message = ("Center crop only. Process all denoises the volume. Use a full preview for analysis."
                                   if self._cropped() else
                                   "Preview shows the full selected slice. Process all denoises the volume.")
                    if self._embedded and after is not None:
                        target = "Compare" if self.method.currentData() == "ring" else "Ring Removal"
                        message = ("Center preview only. " if self._cropped() else "") + (
                            f"Process all updates the working volume and opens {target}."
                        )
                    self.status.setText(message + (f" Preview shows every {step} pixels." if step > 1 else ""))
        if not self._timer.isActive():
            self._start_preview()
        self._sync_actions()

    def stop(self):
        if self._bm4d_running():
            self.previewProgress.emit(None, "BM4D preview cancelled.")
        self._closed = True
        self._timer.stop()
        self._pending = None
        if self._task is not None:
            self._task.cancel.set()

    def analysis_display(self):
        return {"raw": True, "limits": self.canvases[1].image_item.getLevels(),
                "colormap": self.display.cmap.currentText(), "gamma": self.display.gamma,
                "percentiles": self.display.percentiles}


class VolumePostprocessingDialog(QtWidgets.QDialog):
    """Compatibility wrapper for the standalone filter preview."""

    def __init__(self, handle, slice_index=0, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Post-process reconstructed volume")
        self.resize(1080, 650)
        layout = QtWidgets.QVBoxLayout(self)
        self.panel = VolumeFilterPanel(handle, slice_index, self, auto_preview=True)
        layout.addWidget(self.panel)
        cancel = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        cancel.rejected.connect(self.reject)
        layout.addWidget(cancel)
        self.panel.saveRequested.connect(self.accept)
        self.panel.analyzeRequested.connect(self._analyze_preview)
        for field in ("method", "save_button", "analyze_button", "status", "canvases"):
            setattr(self, field, getattr(self.panel, field))

    @property
    def slice_index(self):
        return self.panel.slice_index

    def settings(self):
        return self.panel.settings()

    def accept(self):
        if self.save_button.isEnabled():
            super().accept()

    def done(self, result):
        self.panel.stop()
        super().done(result)

    def _analyze_preview(self):
        from .volume_analysis import VolumeAnalysisDialog

        if self.panel.preview_image is not None:
            dialog = VolumeAnalysisDialog(
                self.panel.handle, (self.slice_index, 0, 0), self, display=self.panel.analysis_display(),
                preview=(self.panel.preview_image, self.settings()),
            )
            try:
                dialog.exec_()
            finally:
                dialog.deleteLater()
