"""Pure processing model for the initial radiography workflow."""

from __future__ import annotations

from collections import OrderedDict
import concurrent.futures
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import multiprocessing
import os
from pathlib import Path
import queue
import re
import shutil
from tempfile import TemporaryDirectory, TemporaryFile
import threading
import time
from typing import Callable, Iterable

import numpy as np
import tifffile


TIFF_SUFFIXES = {".tif", ".tiff"}
_REPEATED_EXPOSURE = re.compile(r"^(?P<group>.+)_(?P<index>\d+)$")
_SCAN_UID_SUFFIX = re.compile(r"^(?P<sample>.+)_(?P<uid>[0-9a-fA-F]{8})$")


RADIOGRAPHY_OUTPUTS = ("Auto (use selected white fields)", "Merged counts only", "Normalized transmission")


def normalize_radiographs(output, white_files):
    if output not in RADIOGRAPHY_OUTPUTS:
        raise ValueError(f"Unknown radiography output: {output}")
    return output == RADIOGRAPHY_OUTPUTS[2] or (output == RADIOGRAPHY_OUTPUTS[0] and bool(white_files))


class DoseRegionError(ValueError):
    """The open-beam region must be changed before processing this group."""


class ProcessingCancelled(RuntimeError):
    """Raised when a queued reduction is cancelled cooperatively."""


@dataclass(frozen=True)
class ReductionConfig:
    white_files: tuple[str, ...]
    dark_files: tuple[str, ...]
    sample_files: tuple[str, ...]
    combine_matching_scans: bool = False
    merge_method: str = "mad_adaptive"
    gamma_filter: bool = True
    gamma_size: int = 5
    dose_normalization: bool = False
    dose_roi: tuple[int, int, int, int] | None = None  # x, y, width, height
    dose_rois: dict[str, tuple[int, int, int, int]] | None = None
    crop: tuple[int, int, int, int] | None = None  # native y0, y1, x0, x1
    dose_statistic: str = "median"
    calculate_attenuation: bool = True
    attenuation_clip_min: float = 1e-6
    use_multiprocessing: bool = False
    process_count: int = 1
    raw_filter: dict | None = None
    normalized_filter: dict | None = None
    reference_params: dict | None = None
    max_memory_mb: float | None = None
    denoise_method: str = "none"
    denoise_params: dict | None = None

    normalize: bool = True
    merge_all_samples: bool = False
    white_alignment: dict | None = None
    dose_channel: str = "auto"

    def sample_groups(self):
        return group_repeated_files(self.sample_files, combine_scans=self.combine_matching_scans,
                                    merge_all=self.merge_all_samples)

    def validate(self) -> None:
        if self.crop is not None:
            _validate_crop(self.crop)
        if self.white_alignment is not None:
            if not self.normalize:
                raise ValueError("White-field alignment requires normalization.")
            validate_white_alignment(self.white_alignment)
        if self.normalize and not self.white_files:
            raise ValueError("Select at least one white-field image.")
        if not self.sample_files:
            raise ValueError("Select at least one sample image.")
        if self.merge_method not in {"mad_adaptive", "mad", "median", "mean"}:
            raise ValueError(f"Unsupported merge method: {self.merge_method}")
        if not isinstance(self.gamma_size, (int, np.integer)) or self.gamma_size < 3 or self.gamma_size % 2 == 0:
            raise ValueError("Gamma filter size must be an odd integer >= 3.")
        if not self.normalize and (self.dose_normalization or _filter_enabled(self.normalized_filter)
                                   or self.denoise_method != "none"):
            raise ValueError("Dose correction and transmission filters require white-field normalization.")
        if self.dose_normalization:
            if self.dose_roi is None and not self.dose_rois:
                raise ValueError("Dose normalization requires a non-empty ROI.")
            if self.dose_roi is not None:
                _validate_roi(self.dose_roi)
            if self.dose_rois is not None:
                for name, roi in self.dose_rois.items():
                    _validate_roi(roi)
            groups = self.sample_groups()
            if self.dose_roi is None and any(name not in self.dose_rois for name in groups):
                raise ValueError("Dose normalization requires an ROI for every sample group.")
        if self.dose_statistic not in {"mean", "median"}:
            raise ValueError("Dose statistic must be mean or median.")
        if not np.isfinite(self.attenuation_clip_min) or self.attenuation_clip_min <= 0:
            raise ValueError("Attenuation clip minimum must be positive.")
        if not isinstance(self.process_count, (int, np.integer)) or self.process_count < 1:
            raise ValueError("Process count must be at least one.")
        if self.max_memory_mb is not None and (
            not isinstance(self.max_memory_mb, (int, float))
            or not np.isfinite(self.max_memory_mb) or self.max_memory_mb <= 0
        ):
            raise ValueError("Maximum memory must be positive and finite.")
        for options in (self.raw_filter, self.normalized_filter):
            _validate_filter_options(options)
        from neutron_imaging_tools.denoising import validate_denoising

        validate_denoising(self.denoise_method, self.denoise_params)
        validate_reference_params(self.merge_method, self.reference_params)


def validate_white_alignment(options, *, draft=False):
    """Check native detector points and the search settings shared by preview and reduction."""
    keys = {"points_yx", "half", "smooth_sigma", "subpixel"}
    if not isinstance(options, dict) or set(options) - {"method", "tilt"} != keys:
        raise ValueError("Invalid white-field alignment settings.")
    points = options["points_yx"]
    if not isinstance(points, list) or any(
        not isinstance(point, list) or len(point) != 2
        or any(type(v) is not int or v < 0 for v in point) for point in points
    ):
        raise ValueError("White-field spots must be nonnegative detector [y, x] coordinates.")
    if options.get("method", "minimum") not in ("minimum", "patch", "grid") or type(options.get("tilt", False)) is not bool:
        raise ValueError("Invalid registration method or tilt setting.")
    if not draft and not points and options.get("method") != "grid":
        raise ValueError("Preview Align and select a detector defect on the white field first.")
    if type(options["half"]) is not int or not 1 <= options["half"] <= 4096:
        raise ValueError("Alignment search half-width must be 1 to 4096 pixels.")
    sigma = options["smooth_sigma"]
    if type(sigma) not in (float, int) or not 0.1 <= sigma <= 100 or type(options["subpixel"]) is not bool:
        raise ValueError("Check alignment smoothing and subpixel settings.")


def _alignment_points(config, shape):
    y0, x0 = (config.crop[0], config.crop[2]) if config.crop else (0, 0)
    if config.white_alignment.get("method") == "grid":
        return []
    points = [(y - y0, x - x0) for y, x in config.white_alignment["points_yx"]]
    if any(not (0 <= y < shape[0] and 0 <= x < shape[1]) for y, x in points):
        raise ValueError("A white-field defect is outside the detector crop. Update the spots on Align.")
    return points


def _align_white(sample, white, config):
    from .registration import register

    return register(white, sample, _alignment_points(config, white.shape), config.white_alignment)


def validate_reference_params(merge_method, params):
    """Check merge options before applying a settings file or running a reduction."""
    if params is not None:
        if not isinstance(params, dict):
            raise ValueError("Reference merge parameters must be a dictionary.")
        common = {"local_window", "scale_floor", "local_std_floor", "chunk_rows"}
        allowed = (common | {"clip_sigma"} if merge_method == "mad" else
                   common | {"bright_clip_sigma", "dark_clip_sigma", "edge_threshold_sigma",
                             "instability_ratio", "edge_guard_size", "noise_sample_stride", "noise_factor"}
                   if merge_method == "mad_adaptive" else set())
        unknown = params.keys() - allowed
        if unknown:
            raise ValueError(f"Unsupported reference merge parameters: {sorted(unknown)}")
        for key, value in params.items():
            if key == "noise_factor" and value is None:
                continue
            if key in {"local_window", "edge_guard_size", "noise_sample_stride", "chunk_rows"}:
                minimum = 3 if key == "local_window" else 1
                valid = isinstance(value, (int, np.integer)) and value >= minimum
                if key in {"local_window", "edge_guard_size"}:
                    valid = valid and value % 2 == 1
            else:
                valid = isinstance(value, (int, float)) and np.isfinite(value) and value > 0
            if not valid:
                raise ValueError(f"Invalid reference merge parameter: {key}")


@dataclass
class ImageProducts:
    name: str
    files: tuple[str, ...]
    combined: np.ndarray
    transmission: np.ndarray | None
    attenuation: np.ndarray | None
    dose_scale: float | None = None
    normalization_diagnostics: dict | None = None
    denoised_transmission: np.ndarray | None = None
    denoising_diagnostics: dict | None = None


@dataclass
class ReductionResult:
    white: np.ndarray | None
    dark: np.ndarray | None
    products: "OrderedDict[str, ImageProducts]" = field(default_factory=OrderedDict)
    config: ReductionConfig | None = None
    processing_elapsed_seconds: float | None = None
    processing_started_utc: str | None = None
    processing_finished_utc: str | None = None
    source_manifest: dict | None = None
    replay: dict | None = None

    @property
    def dark_correction_applied(self) -> bool:
        """Whether an acquired dark reference was used, rather than internal zeros."""
        return bool(self.config is not None and self.config.normalize and self.config.dark_files)


ProgressCallback = Callable[[str, int, int, str], None]


def discover_tiffs(paths: Iterable[str | Path], *, recursive=False, cancel_event=None) -> list[str]:
    """Expand folders once and avoid counting the same TIFF twice via overlapping selections."""
    discovered = set()
    for value in paths:
        path = Path(value).expanduser()
        if path.is_dir():
            candidates = path.rglob("*") if recursive else path.iterdir()
        else:
            candidates = (path,)
        for item in candidates:
            _check_cancelled(cancel_event)
            if item.suffix.lower() in TIFF_SUFFIXES and item.is_file():
                discovered.add(str(item.resolve()))
    return sorted(discovered, key=_natural_key)


def group_repeated_files(
    paths: Iterable[str | Path], *, combine_scans: bool = False, merge_all: bool = False
) -> "OrderedDict[str, tuple[str, ...]]":
    groups: dict[str, list[str]] = {}
    ordered = sorted((str(Path(p)) for p in paths), key=_natural_key)
    if merge_all and ordered:
        return OrderedDict([("merged_sample", tuple(ordered))])
    for value in ordered:
        stem = Path(value).stem
        # Acquisition names end in _<8 hex UID>_<exposure>. Keep numeric
        # sample labels before the UID intact, even for all-numeric UIDs.
        match = _REPEATED_EXPOSURE.match(stem)
        name = match.group("group") if match else stem
        uid = _SCAN_UID_SUFFIX.match(name)
        if uid is None and match and len(match.group("index")) == 8:
            uid = _SCAN_UID_SUFFIX.match(stem)
        if uid:
            name = uid.group("sample")
            if not combine_scans:
                name += "_" + uid.group("uid").lower()
        groups.setdefault(name, []).append(value)
    return OrderedDict((name, tuple(groups[name])) for name in sorted(groups, key=_natural_key))


def load_image(path: str | Path, crop=None) -> np.ndarray:
    from neutron_imaging_tools.io import read_tiff_image

    if crop is not None:
        _validate_crop(crop)
    image = read_tiff_image(path, allow_rgb=True, dtype=np.float32, ncore=1,
                            **({"crop_region": np.s_[crop[0]:crop[1], crop[2]:crop[3]],
                                "minimum_shape": (crop[1], crop[3])} if crop is not None else {}))
    # Unbinned float32 data can still reference a TIFF mapping. A retained
    # radiography preview or result would then lock the input on Windows.
    return np.require(image, requirements=["O"])


def run_reduction(
    config: ReductionConfig,
    *,
    progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    interactive: bool = False,
    expected_sources: dict | None = None,
    stage_cache=None,
) -> ReductionResult:
    config.validate()
    runtime_config = config
    if not config.normalize:
        # Keep selected references in the saved configuration for overwrite protection.
        config = replace(config, calculate_attenuation=False)
        runtime_config = replace(config, white_files=(), dark_files=())
    _check_cancelled(cancel_event)
    started_at = datetime.now(timezone.utc)
    started_clock = time.perf_counter()
    metadata = {}
    memory_plan = _preflight_reduction_memory(
        runtime_config, cancel_event, interactive=interactive, metadata=metadata,
        staged=stage_cache is not None,
    )
    replay = None
    if interactive and memory_plan["small_input"]:
        from neutron_imaging_tools.workflow import source_identity

        files = (*runtime_config.sample_files, *runtime_config.white_files, *runtime_config.dark_files)
        if sum(Path(path).stat().st_size for path in files) <= SMALL_INPUT_BYTES:
            sources = source_identity(files, cancel_event)
            values = asdict(config)
            for key in ("sample_files", "white_files", "dark_files"):
                values[key] = list(values[key])
            replay = {"config": values, "sources": sources}
    if expected_sources is not None and (not replay or replay["sources"] != expected_sources):
        raise ValueError("Source TIFFs changed. Process the dataset again to update the result.")
    runtime_config = replace(runtime_config, process_count=memory_plan["actual_process_count"])
    if stage_cache is not None:
        from .radiography_stages import process_all_groups

        result = process_all_groups(runtime_config, "finish", stage_cache, progress, cancel_event)
    elif runtime_config.use_multiprocessing and runtime_config.process_count > 1:
        result = _run_reduction_parallel(
            runtime_config, sample_workers=memory_plan["sample_workers"],
            progress=progress, cancel_event=cancel_event,
        )
    else:
        result = _run_reduction_serial(
            runtime_config, progress=progress, cancel_event=cancel_event,
            disk_backed=memory_plan["disk_backed_products"],
        )
    if replay is not None:
        for entry in replay["sources"]["files"]:
            info = Path(entry["path"]).stat()
            if (info.st_size, info.st_mtime_ns) != (entry["size"], entry["mtime_ns"]):
                raise ValueError("A source TIFF changed during reduction. Retry after acquisition.")
        result.replay = replay
    result.config = config
    result.processing_elapsed_seconds = float(time.perf_counter() - started_clock)
    result.processing_started_utc = started_at.isoformat()
    result.processing_finished_utc = datetime.now(timezone.utc).isoformat()
    from .exporting import build_export_manifest

    # Bind provenance to the finished calculation, before files can move or
    # subsequent UI edits change the acquisition metadata used by an export.
    result.source_manifest = build_export_manifest(result, metadata=metadata)
    result.source_manifest["execution"] = memory_plan
    roles = "sample_white_dark" if config.normalize else "sample"
    processing_order = [f"crop_{roles}"] if config.crop is not None else []
    processing_order.append(f"merge_{roles}")
    if _raw_filter_enabled(config):
        processing_order.append(f"filter_merged_{roles}")
    if config.white_alignment:
        processing_order.append("align_white_per_sample")
    if config.normalize:
        processing_order.append("normalize")
    if _filter_enabled(config.normalized_filter):
        processing_order.append("filter_normalized")
    if config.denoise_method != "none":
        processing_order.append("denoise_transmission")
    if config.calculate_attenuation:
        processing_order.append("attenuation")
    result.source_manifest["processing_order"] = processing_order
    return result


class RadiographyRoiPreview:
    """Normalized, pre-dose transmission of each sample group, for ROI placement.

    Radiography has no rotation, so a dose ROI is checked against each sample
    group rather than every projection angle. Reference fields are merged once
    and reused. Coordinates are native detector pixels (the reduction applies
    the dose ROI in native coordinates, offset by any crop).
    """

    def __init__(self, config: ReductionConfig, cancel_event=None):
        config = replace(config, dose_normalization=False, normalized_filter=None,
                         denoise_method="none", denoise_params=None,
                         calculate_attenuation=False, use_multiprocessing=False)
        config.validate()
        self.config = config
        self.groups = list(config.sample_groups().items())
        if not config.normalize:
            raise ValueError("Dose correction needs normalized transmission: add white fields.")
        _preflight_reduction_memory(config, cancel_event, preview=True)

        def load(files, stage):
            return _prepare_files(files, config, cancel_event, None, stage, stage, ncore=config.process_count)

        white = load(config.white_files, "white")
        dark = load(config.dark_files, "dark") if config.dark_files else np.zeros_like(white)
        denominator = (None, None) if config.white_alignment else _reference_denominator(white, dark)
        self._refs = (white, dark, *denominator)

    @property
    def count(self):
        return len(self.groups)

    def transmission(self, index, cancel_event=None):
        name, files = self.groups[index]
        white, dark, denominator, valid = self._refs
        combined = _prepare_files(files, self.config, cancel_event, None, "samples", name,
                                  ncore=self.config.process_count)
        product = _sample_product(name, files, combined, white, dark, denominator, valid,
                                  self.config, lambda *_a, **_k: None, cancel_event=cancel_event)
        return {"image": np.asarray(product.transmission, np.float32), "index": int(index),
                "count": self.count, "name": name}


def _radiography_memory_budget(config):
    """Application allowance for new work before the image/worker preflight."""
    from neutron_imaging_tools.preparation_memory import preparation_available_bytes
    from neutron_imaging_tools.resources import recommended_resources

    gb = (config.max_memory_mb / 1024 if config.max_memory_mb is not None
          else recommended_resources()["memory_gb"])
    return preparation_available_bytes(gb)


def _source_image_layouts(paths, cancel_event=None, *, metadata=None):
    """Inspect dimensions and non-mappable TIFF decoding costs without reading pixels."""
    shapes = {}
    decode_peaks = {}
    expected = None
    for path in dict.fromkeys(paths):
        _check_cancelled(cancel_event)
        with tifffile.TiffFile(path) as tif:
            if metadata is not None:
                from .exporting import read_tiff_metadata
                metadata[path] = read_tiff_metadata(path, opened=tif)
            series = tif.series[0]
            shape, axes = tuple(series.shape), series.axes
            pixels = int(np.prod(shape, dtype=object))
            itemsize = series.dtype.itemsize
            # The reader maps contiguous series in native dtype. Its fallback
            # decodes the entire series before cropping.
            decode_bytes = 2 * pixels * itemsize if series.dataoffset is None else 0
            while len(shape) > 2 and shape[0] == 1 and axes[0] not in "YXS":
                shape, axes = shape[1:], axes[1:]
            if tif.pages[0].photometric == tifffile.PHOTOMETRIC.RGB and len(shape) == 3 and "S" in axes:
                sample_axis = axes.index("S")
                shape = shape[:sample_axis] + shape[sample_axis + 1:]
                # Channel selection and the median partition materialize full
                # detector arrays before the spatial crop.
                decode_bytes += int(np.prod(shape, dtype=object)) * (6 * itemsize + 8)
        if len(shape) != 2 or min(shape) < 1:
            raise ValueError(f"Expected a nonempty 2D TIFF image, got {shape} from {path}.")
        if expected is None:
            expected = shape
        elif shape != expected:
            raise ValueError(f"Image shape mismatch: {shape} versus {expected} for {path}.")
        shapes[path] = shape
        decode_peaks[path] = decode_bytes
    return shapes, decode_peaks, expected


# Bound automatic reruns by full detector work, even for highly compressed TIFFs.
SMALL_INPUT_BYTES = 64 * 1024**2
SMALL_INPUT_FILES = 128


def _preflight_reduction_memory(config, cancel_event=None, *, preview=False,
                                retained_extra_bytes=0, stage_budget=None, interactive=False, metadata=None, staged=False):
    """Bound in-memory stacks/products from TIFF headers before decoding pixels."""
    groups = config.sample_groups()
    file_groups = [files for files in (config.white_files, config.dark_files, *groups.values()) if files]
    shapes, decode_peaks, expected = _source_image_layouts(
        (path for files in file_groups for path in files), cancel_event, metadata=metadata,
    )
    if config.crop is not None:
        y0, y1, x0, x1 = config.crop
        for path, shape in shapes.items():
            if y1 > shape[0] or x1 > shape[1]:
                raise ValueError(f"Detector crop {config.crop} exceeds native image shape {shape} for {path}.")
        effective_shape = (y1 - y0, x1 - x0)
    else:
        effective_shape = expected
    if config.white_alignment:
        _alignment_points(config, effective_shape)
    if config.dose_normalization:
        for name in groups:
            selected = (config.dose_rois or {}).get(name, config.dose_roi)
            _dose_roi_slice(selected, effective_shape, config.crop)
    image_bytes = int(effective_shape[0]) * int(effective_shape[1]) * np.dtype(np.float32).itemsize
    planes = (1 + int(config.normalize)
              + int(config.calculate_attenuation) + int(config.denoise_method != "none"))
    budget = _radiography_memory_budget(config)
    product_bytes = image_bytes * planes * len(groups)
    # Large runs keep only the active group in the heap. Finished planes
    # have independent file mappings, released with the last viewer reference.
    heap_limit = max(64 * 1024**2, min(budget // 3, 512 * 1024**2))
    disk_backed = staged or (not preview and product_bytes > heap_limit)
    retained = image_bytes * (4 * int(config.normalize) + planes * (1 if disk_backed else len(groups)))
    if preview:
        retained = image_bytes * 6
    # Use the tighter of the live measurement and the stage's explicit
    # retained-plane accounting. The same bytes appear in both estimates.
    if stage_budget is None:
        retained += retained_extra_bytes
    else:
        budget = min(budget, max(0, stage_budget - retained_extra_bytes))

    def task_peak(files):
        decode = max(decode_peaks[path] for path in files)
        count = len(files)
        if config.merge_method == "mean" or count == 1:
            merge = 2 * image_bytes
        elif _tile_merge(config, count, image_bytes, decode):
            from neutron_imaging_tools.preparation_memory import REFERENCE_ROWS

            options = config.reference_params or {}
            halo = max(options.get("local_window", 5) // 2, options.get("edge_guard_size", 11) // 2 + 1)
            rows = min(effective_shape[0], REFERENCE_ROWS + 2 * halo)
            block = rows * effective_shape[1] * 4
            merge = image_bytes + block * (4 * count + 20)
            if config.merge_method == "mad_adaptive" and options.get("noise_factor") is None:
                # Tools calibrates a global noise factor from sampled pixel ratios.
                stride = options.get("noise_sample_stride", 8)
                merge += 48 * ((effective_shape[0]+stride-1)//stride) * ((effective_shape[1]+stride-1)//stride)
        else:
            merge = image_bytes * (3 * count + 20)
        filtering = 20 * image_bytes if _raw_filter_enabled(config) else 0
        stack_planes = 0 if config.merge_method == "mean" else count
        decoding = decode + (stack_planes + 2) * image_bytes if decode else 0
        return max(merge, filtering, decoding)

    task_peaks = sorted(map(task_peak, file_groups), reverse=True)
    normalization_peak = (24 if config.white_alignment else 12) * image_bytes if config.normalize else 0
    if _filter_enabled(config.normalized_filter):
        normalization_peak = max(normalization_peak, 20 * image_bytes)
    serial_peak = retained + max(task_peaks[0], normalization_peak)
    if serial_peak > budget:
        raise MemoryError(
            f"Radiography needs an estimated {serial_peak / 1024**3:.2f} GiB, "
            f"exceeding its {budget / 1024**3:.2f} GiB remaining application budget. "
            "Process smaller batches or use the tomography workflow for projection series. "
            "Images have not been decoded; no binning was applied."
        )
    file_count = sum(map(len, file_groups))
    lightweight = file_count * expected[0] * expected[1] * 4 <= SMALL_INPUT_BYTES
    small = file_count <= SMALL_INPUT_FILES and lightweight
    workers = 1
    if config.use_multiprocessing and not disk_backed and not (interactive and lightweight):
        from neutron_imaging_tools.resources import resolve_local_resources

        limit = resolve_local_resources({"cpus": config.process_count, "memory_gb": 1},
                                        process_cap=True)
        workers = min(limit["cpus"], len(task_peaks))
        if os.name == "nt":
            workers = min(workers, 61)  # ProcessPoolExecutor's Windows limit.
    peak = serial_peak
    while workers > 1:
        # Spawned scientific runtimes and IPC copies are additional to image
        # workspaces; completed products remain retained by the parent.
        peak = retained + max(normalization_peak,
            sum(task_peaks[:workers]) + workers * (512 * 1024**2 + 2 * image_bytes))
        if peak <= budget:
            break
        workers -= 1
    if workers == 1:
        peak = serial_peak
    sample_workers = 1
    if workers > 1 and len(groups) > 1 and config.normalize and not config.denoise_method.startswith("bm3d"):
        # Include normalization repair coordinates and denoising scratch.
        # Native BM3D owns its own Rayon pool or CUDA workspace.
        sample_workspace = 40 * image_bytes
        sample_workers = max(1, min(workers, len(groups), (budget - retained) // sample_workspace))
        if sample_workers > 1:
            peak = max(peak, retained + sample_workers * sample_workspace)
    return {"estimated_peak_memory_bytes": int(peak), "memory_budget_bytes": int(budget),
            "small_input": bool(small), "disk_backed_products": disk_backed,
            "actual_process_count": int(workers),
            "sample_workers": int(sample_workers),
            "requested_process_count": int(config.process_count if config.use_multiprocessing else 1),
            "memory_estimate_policy": "TIFF headers; retained products + stack, decode, workspace and IPC peaks against remaining application budget"}


def _reduction_step_count(config, groups):
    merge_steps = 1 + int(_raw_filter_enabled(config))
    reference_groups = int(bool(config.white_files)) + int(bool(config.dark_files))
    sample_steps = merge_steps
    if config.normalize:
        sample_steps += (1 + int(config.white_alignment is not None) + int(config.calculate_attenuation)
                         + int(_filter_enabled(config.normalized_filter))
                         + int(config.denoise_method != "none"))
    return (len(config.white_files) + len(config.dark_files) + len(config.sample_files)
            + reference_groups * merge_steps + len(groups) * sample_steps)


def _reference_denominator(white, dark):
    if white is None:
        return None, None
    if white.shape != dark.shape:
        raise ValueError(f"White and dark shapes differ: {white.shape} and {dark.shape}.")
    denominator = white - dark
    valid = np.isfinite(denominator) & (denominator > 0)
    if not np.any(valid):
        raise ValueError("White minus dark contains no usable pixels.")
    return denominator, valid


def _map_plane(image):
    # The mapping owns the OS reference after the file object closes.
    with TemporaryFile() as stream:
        image.tofile(stream)
        stream.flush()
        return np.memmap(stream, dtype=image.dtype, mode="r", shape=image.shape)


def _store_product(product):
    """Write once, then map read-only without retaining a writable heap copy."""
    for key in ("combined", "transmission", "denoised_transmission", "attenuation"):
        image = getattr(product, key)
        if image is not None:
            setattr(product, key, _map_plane(image))


def _run_reduction_serial(
    config: ReductionConfig,
    *,
    disk_backed=False,
    progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> ReductionResult:
    groups = config.sample_groups()
    total = _reduction_step_count(config, groups)
    completed = 0

    def update(stage: str, message: str, increment: int = 0) -> None:
        nonlocal completed
        _check_cancelled(cancel_event)
        completed += increment
        if progress is not None:
            progress(stage, completed, total, message)

    white = dark = None
    if config.normalize:
        white = _prepare_files(config.white_files, config, cancel_event, update, "white", "white field")
        if config.dark_files:
            dark = _prepare_files(config.dark_files, config, cancel_event, update, "dark", "dark field")
        else:
            dark = np.zeros_like(white)
            update("dark", "Dark correction omitted; normalizing sample / white")

    denominator, valid_denominator = (None, None) if config.white_alignment else _reference_denominator(white, dark)

    products: "OrderedDict[str, ImageProducts]" = OrderedDict()
    for group_name, files in groups.items():
        update("samples", f"Loading {group_name}")
        combined = _prepare_files(files, config, cancel_event, update, "samples", group_name)
        products[group_name] = _sample_product(
            group_name, files, combined, white, dark, denominator,
            valid_denominator, config, update, cancel_event=cancel_event, ncore=1,
        )

        if disk_backed:
            del combined
            _store_product(products[group_name])

    update("done", f"Finished {len(products)} sample group(s)")
    return ReductionResult(white=white, dark=dark, products=products, config=config)


_PROCESS_PROGRESS_QUEUE = None
_PROCESS_CANCEL_EVENT = None
_PROCESS_THREAD_LIMITER = None


def _initialize_reduction_process(progress_queue, process_cancel_event) -> None:
    """Configure one child process and prevent nested native-thread oversubscription."""
    global _PROCESS_PROGRESS_QUEUE, _PROCESS_CANCEL_EVENT, _PROCESS_THREAD_LIMITER
    _PROCESS_PROGRESS_QUEUE = progress_queue
    _PROCESS_CANCEL_EVENT = process_cancel_event
    from neutron_imaging_tools.resources import resource_environment

    os.environ.update(resource_environment({"cpus": 1}))
    try:
        import cv2

        cv2.setNumThreads(1)
    except (ImportError, AttributeError):
        pass
    try:
        from threadpoolctl import threadpool_limits

        _PROCESS_THREAD_LIMITER = threadpool_limits(limits=1)
    except ImportError:
        _PROCESS_THREAD_LIMITER = None


def _process_update(stage: str, message: str, increment: int = 0) -> None:
    _check_cancelled(_PROCESS_CANCEL_EVENT)
    if _PROCESS_PROGRESS_QUEUE is not None:
        _PROCESS_PROGRESS_QUEUE.put((stage, message, int(increment)))


def _prepare_files_process(stage: str, label: str, files, config: ReductionConfig):
    """Load and prepare one independent image group inside a child process."""
    _process_update(stage, f"Loading {label}")
    return _prepare_files(files, config, _PROCESS_CANCEL_EVENT, _process_update, stage, label)


def _run_reduction_parallel(
    config: ReductionConfig,
    *,
    sample_workers: int,
    progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> ReductionResult:
    """Prepare independent image groups in a bounded process pool."""
    groups = config.sample_groups()
    total = _reduction_step_count(config, groups)
    completed = 0

    def update(stage: str, message: str, increment: int = 0) -> None:
        nonlocal completed
        _check_cancelled(cancel_event)
        completed += increment
        if progress is not None:
            progress(stage, completed, total, message)

    tasks = [
        *([("white", "white field", config.white_files)] if config.normalize else []),
        *([("dark", "dark field", config.dark_files)] if config.dark_files else []),
        *[("samples", name, files) for name, files in groups.items()],
    ]
    worker_count = config.process_count
    update("processes", f"Starting {worker_count} background process(es)")

    context = multiprocessing.get_context("spawn")
    process_progress = context.Queue()
    process_cancel = context.Event()
    prepared = {}
    executor = concurrent.futures.ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=context,
        initializer=_initialize_reduction_process,
        initargs=(process_progress, process_cancel),
    )
    # Do not pickle the complete acquisition list once per group. Keep at
    # most one submitted stack per process, including during cancellation.
    settings = replace(config, sample_files=(), white_files=(), dark_files=(), dose_rois=None)
    remaining = iter(tasks)
    pending = {}

    def submit_next():
        task = next(remaining, None)
        if task is not None:
            stage, label, files = task
            future = executor.submit(_prepare_files_process, stage, label, files, settings)
            pending[future] = (stage, label)

    try:
        for _ in range(worker_count):
            submit_next()
        while pending:
            if cancel_event is not None and cancel_event.is_set():
                process_cancel.set()
            _drain_process_progress(process_progress, update)
            _check_cancelled(cancel_event)
            done, _ = concurrent.futures.wait(
                pending,
                timeout=0.05,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for future in done:
                stage, label = pending.pop(future)
                prepared[(stage, label)] = future.result()
                _check_cancelled(cancel_event)
                submit_next()
        _drain_process_progress(process_progress, update)
    except BaseException:
        process_cancel.set()
        for future in pending:
            future.cancel()
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
        _drain_process_progress(process_progress, update, check_cancel=False)
        process_progress.close()
        process_progress.join_thread()

    white = prepared.get(("white", "white field"))
    dark = prepared.get(("dark", "dark field"))
    if white is not None and dark is None:
        dark = np.zeros_like(white)
        update("dark", "Dark correction omitted; normalizing sample / white")
    denominator, valid_denominator = (None, None) if config.white_alignment else _reference_denominator(white, dark)

    from neutron_imaging_tools.workflow_runner import _ordered_parallel

    progress_lock = threading.Lock()

    def report(*args):
        with progress_lock:
            update(*args)

    def finish(group_name):
        combined = np.asarray(prepared[("samples", group_name)], dtype=np.float32)
        return _sample_product(
            group_name,
            groups[group_name],
            combined,
            white,
            dark,
            denominator,
            valid_denominator,
            config,
            report,
            cancel_event=cancel_event, ncore=1 if sample_workers > 1 else config.process_count,
        )

    if sample_workers > 1:
        update("processes", f"Finishing samples with {sample_workers} workers")
    from contextlib import nullcontext
    from threadpoolctl import threadpool_limits

    # Concurrent normalization and denoising already share the CPU budget.
    with threadpool_limits(limits=1) if sample_workers > 1 else nullcontext():
        products = OrderedDict(
            (product.name, product)
            for product in _ordered_parallel(finish, groups, sample_workers, cancel_event)
        )
    update("done", f"Finished {len(products)} sample group(s)")
    return ReductionResult(white=white, dark=dark, products=products, config=config)


def _drain_process_progress(progress_queue, update, *, check_cancel=True) -> None:
    while True:
        try:
            stage, message, increment = progress_queue.get_nowait()
        except queue.Empty:
            return
        if check_cancel:
            update(stage, message, increment)
        else:
            try:
                update(stage, message, increment)
            except ProcessingCancelled:
                pass


def _sample_product(
    group_name,
    files,
    combined,
    white,
    dark,
    denominator,
    valid_denominator,
    config,
    update,
    *, cancel_event=None, ncore=None,
):
    if not config.normalize:
        return ImageProducts(name=group_name, files=files, combined=combined,
                             transmission=None, attenuation=None)
    if config.white_alignment:
        update("alignment", f"Aligning white field for {group_name}")
        white, shift = _align_white(combined, white, config)
        denominator, valid_denominator = _reference_denominator(white, dark)
        update("alignment", f"Aligned white field for {group_name}", 1)
    transmission, dose_scale, normalization_diagnostics = _normalize_sample(
        group_name, combined, white, dark, denominator, valid_denominator, config, update,
    )
    if config.white_alignment:
        normalization_diagnostics.update(shift)
    if _filter_enabled(config.normalized_filter):
        update("normalized_filter", f"Filtering transmission for {group_name}")
        transmission = _apply_filter(transmission, config.normalized_filter, ncore=ncore)
        update("normalized_filter", f"Filtered transmission for {group_name}", 1)
    denoised_transmission = None
    denoising_diagnostics = None
    attenuation_input = transmission
    if config.denoise_method != "none":
        update("denoise", f"Denoising transmission for {group_name} with {config.denoise_method}")
        denoised_transmission, denoising_diagnostics = _denoise_transmission(transmission, config, cancel_event)
        attenuation_input = denoised_transmission
        update("denoise", f"Denoised transmission for {group_name}", 1)
    attenuation = None
    if config.calculate_attenuation:
        update("attenuation", f"Calculating attenuation for {group_name}")
        attenuation = _calculate_attenuation(attenuation_input, config.attenuation_clip_min)
        update("attenuation", f"Attenuation ready for {group_name}", 1)
    return ImageProducts(
        name=group_name,
        files=files,
        combined=np.asarray(combined, dtype=np.float32),
        transmission=transmission,
        attenuation=attenuation,
        dose_scale=dose_scale,
        normalization_diagnostics=normalization_diagnostics,
        denoised_transmission=denoised_transmission,
        denoising_diagnostics=denoising_diagnostics,
    )


def _normalize_sample(group_name, combined, white, dark, denominator, valid_denominator, config, update):
    """Apply sample/white calibration, including dose scaling before invalid-pixel handling."""
    if combined.shape != white.shape:
        raise ValueError(
            f"Sample group '{group_name}' has shape {combined.shape}; expected {white.shape}."
        )
    sample_minus_dark = combined - dark
    dose_scale = None
    if config.dose_normalization:
        selected_roi = config.dose_roi
        if config.dose_rois:
            selected_roi = config.dose_rois.get(group_name, selected_roi)
        roi = _dose_roi_slice(selected_roi, combined.shape, config.crop)
        statistic = np.mean if config.dose_statistic == "mean" else np.median
        # Estimate dose from the same usable detector pixels in both fields.
        paired_valid = valid_denominator[roi] & np.isfinite(sample_minus_dark[roi])
        if not np.any(paired_valid):
            raise DoseRegionError(f"Dose ROI is invalid for sample group '{group_name}'.")
        dose_valid_count = int(np.count_nonzero(paired_valid))
        sample_dose = float(statistic(sample_minus_dark[roi][paired_valid]))
        white_dose = float(statistic(denominator[roi][paired_valid]))
        dose_scale = sample_dose / white_dose
        if not np.isfinite(dose_scale) or dose_scale <= 0:
            raise DoseRegionError(f"Dose scale is not positive for sample group '{group_name}'.")
        sample_minus_dark = sample_minus_dark / dose_scale

    update("normalize", f"Normalizing {group_name}")
    from neutron_imaging_tools.normalization import normalize_for_processing

    transmission, normalization_diagnostics = normalize_for_processing(
        sample_minus_dark, denominator, return_diagnostics=True,
    )
    if config.dose_normalization:
        origin_y, origin_x = (config.crop[0], config.crop[2]) if config.crop else (0, 0)
        normalization_diagnostics["dose_roi_valid_pixel_count"] = dose_valid_count
        normalization_diagnostics["dose_roi_pixel_count"] = int((roi[0].stop - roi[0].start) * (roi[1].stop - roi[1].start))
        normalization_diagnostics["dose_roi_used_native"] = [
            roi[1].start + origin_x, roi[0].start + origin_y,
            roi[1].stop - roi[1].start, roi[0].stop - roi[0].start,
        ]
    update("normalize", f"Transmission ready for {group_name}", 1)
    return transmission, dose_scale, normalization_diagnostics


def _denoise_transmission(transmission, config, cancel_event, *, stage_budget=None, retained=0):
    from neutron_imaging_tools import denoising, preparation_memory

    remaining = _radiography_memory_budget(config)
    if stage_budget is not None:
        remaining = min(remaining, stage_budget - retained)
    if remaining <= 0:
        raise MemoryError("Application memory budget exhausted before denoising.")
    options = {"planned_headroom": True} if hasattr(preparation_memory, "application_headroom") else {}
    return denoising.denoise_image(
        transmission, config.denoise_method, config.denoise_params,
        return_diagnostics=True, memory_budget_mb=remaining / 1024**2, cancel_event=cancel_event, **options,
    )


def _calculate_attenuation(transmission, minimum):
    attenuation = -np.log(np.clip(transmission.astype(np.float64), minimum, None))
    return np.asarray(attenuation, dtype=np.float32)


def _prepare_files(files, config, cancel_event, update, stage, label, *, ncore=1):
    # Release the temporal stack before allocating any spatial filter buffers.
    merged = _merge_files(files, config, cancel_event, update, stage, label)
    return _filter_merged(merged, config, update, stage, label, ncore=ncore)


def _tile_merge(config, count, image_bytes, decode):
    # Only directly mappable monochrome images can be read cheaply by row.
    return (not decode and count > 1 and config.merge_method != "mean"
            and count * image_bytes > SMALL_INPUT_BYTES)


def _merge_tiles(files, config, shape, cancel_event, update, stage, label):
    from neutron_imaging_tools.workflow_runner import _merged_reference_tiles

    merged = np.empty(shape, np.float32)
    crop = config.crop or (0, shape[0], 0, shape[1])
    if update:
        update(stage, f"Merging {label} in native detector rows")
    try:
        for start, stop, tile in _merged_reference_tiles(
            files, crop, (1, 1), shape, config.merge_method, config.reference_params or {},
            cancel_event, workers=1,
        ):
            _check_cancelled(cancel_event)
            merged[start:stop] = tile
            if update and (stop % 512 == 0 or stop == shape[0]):
                update(stage, f"Merging {label} · row {stop} of {shape[0]}")
    except Exception:
        _check_cancelled(cancel_event)
        raise
    if update:
        update(stage, f"Merged {label}", len(files) + 1)
    return merged


def _merge_files(files, config, cancel_event, update, stage, label):
    """Stream means, retaining a stack only for methods that need every exposure."""
    from neutron_imaging_tools.merging import combine_images

    if not files:
        raise ValueError("Cannot load an empty exposure group.")
    mean = config.merge_method == "mean"
    if not mean and len(files) > 1:
        _, peaks, shape = _source_image_layouts(files, cancel_event)
        if config.crop is not None:
            y0, y1, x0, x1 = config.crop
            shape = y1 - y0, x1 - x0
        if _tile_merge(config, len(files), shape[0] * shape[1] * 4, max(peaks.values())):
            return _merge_tiles(files, config, shape, cancel_event, update, stage, label)
    crop = {"crop": config.crop} if config.crop is not None else {}
    for index, file_path in enumerate(files):
        _check_cancelled(cancel_event)
        image = load_image(file_path, **crop)
        if index == 0:
            shape = image.shape
            if len(files) == 1:
                merged = image
            elif mean:
                # Never mutate an input view or a memory-mapped detector file.
                merged = np.array(image, dtype=np.float32, copy=True)
            else:
                stack = np.empty((len(files), *shape), dtype=image.dtype)
                stack[0] = image
        elif image.shape != shape:
            raise ValueError(f"Image shape mismatch: {image.shape} versus {shape} for {file_path}.")
        elif mean:
            np.add(merged, image, out=merged)
        else:
            stack[index] = image
        del image
        if update is not None:
            update(stage, f"Loaded {Path(file_path).name}", 1)
    _check_cancelled(cancel_event)
    if update is not None:
        update(stage, f"Merging {label} with {config.merge_method}")
    if len(files) > 1:
        if mean:
            merged /= len(files)
        else:
            merged = combine_images(stack, method=config.merge_method, axis=0,
                                    **(config.reference_params or {}))
    if update is not None:
        update(stage, f"Merged {label}", 1)
    return np.asarray(merged, dtype=np.float32)


def _filter_merged(merged, config, update, stage, label, *, ncore=None):
    if _filter_enabled(config.raw_filter):
        if update is not None:
            update(stage, f"Filtering merged raw image for {label}")
        merged = _apply_filter(merged, config.raw_filter, ncore=ncore)
        if update is not None:
            update(stage, f"Filtered merged raw image for {label}", 1)
    if config.raw_filter is None and config.gamma_filter:
        from neutron_imaging_tools.filtering import remove_gammas

        if update is not None:
            update(stage, f"Gamma filtering {label}")
        invalid = ~np.isfinite(merged)
        merged = remove_gammas(
            merged,
            size=config.gamma_size,
            axis=0,
            ncore=ncore,
            symmetric=True,
            preserve_dtype=False,
        )
        merged[invalid] = np.nan
        if update is not None:
            update(stage, f"Gamma filtered {label}", 1)
    return np.asarray(merged, dtype=np.float32)


def _filter_enabled(options):
    return options is not None and bool(options.get("enabled", False))


def _raw_filter_enabled(config):
    return config.gamma_filter if config.raw_filter is None else _filter_enabled(config.raw_filter)


def _validate_filter_options(options):
    if options is None:
        return
    if not isinstance(options, dict):
        raise ValueError("Filter settings must be a dictionary.")
    allowed = {"enabled", "method", "backend", "size", "dif", "threshold", "threshold_mode", "symmetric"}
    if set(options) - allowed:
        raise ValueError(f"Unsupported filter settings: {sorted(set(options) - allowed)}")
    if options.get("method", "median") != "median":
        raise ValueError("Only selective median outlier filtering is supported.")
    if not _filter_enabled(options):
        return
    size = options.get("size", 5)
    if not isinstance(size, (int, np.integer)) or size < 3 or size % 2 == 0:
        raise ValueError("Filter size must be an odd integer >= 3.")
    backend = options.get("backend", "auto")
    if backend not in {"auto", "scipy", "opencv", "tomopy"}:
        raise ValueError("Unsupported filter backend.")
    if backend == "opencv" and size not in (3, 5):
        raise ValueError("OpenCV filtering requires size 3 or 5.")
    dif = options.get("dif", "auto")
    if dif != "auto" and (not isinstance(dif, (int, float)) or not np.isfinite(dif) or dif <= 0):
        raise ValueError("Filter difference must be auto or a positive finite value.")
    threshold = options.get("threshold", 8.0)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Filter sigma must be positive and finite.")
    if options.get("threshold_mode", "shared") not in {"shared", "per_image"}:
        raise ValueError("Filter threshold mode must be shared or per_image.")


def _apply_filter(image, options, *, ncore=None):
    from neutron_imaging_tools.filtering import remove_outliers

    invalid = ~np.isfinite(image)
    filtered = remove_outliers(
        image, size=options.get("size", 5), backend=options.get("backend", "auto"),
        dif=options.get("dif", "auto"), sigma_multiplier=options.get("threshold", 8.0),
        threshold_mode=options.get("threshold_mode", "shared"),
        ncore=ncore,
        symmetric=options.get("symmetric", True), preserve_dtype=False,
    )
    filtered[invalid] = np.nan
    return np.asarray(filtered, dtype=np.float32)


def _validate_crop(crop):
    if len(crop) != 4 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in crop):
        raise ValueError("Detector crop must contain four integer pixel coordinates.")
    y0, y1, x0, x1 = crop
    if y0 < 0 or x0 < 0 or y1 <= y0 or x1 <= x0:
        raise ValueError("Detector crop must have nonnegative origins and positive dimensions.")


def _dose_roi_slice(roi, shape, crop=None):
    if crop is not None and roi is not None:
        x, y, width, height = roi
        roi = (x - crop[2], y - crop[0], width, height)
    return _roi_slice(roi, shape)


def _roi_slice(roi, shape):
    if roi is None:
        raise ValueError("ROI is required.")
    _validate_roi(roi)
    x, y, width, height = (int(value) for value in roi)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(shape[1], x + width), min(shape[0], y + height)
    if x1 <= x0 or y1 <= y0:
        raise DoseRegionError("Dose ROI does not overlap the image.")
    return np.s_[y0:y1, x0:x1]


def _validate_roi(roi):
    if len(roi) != 4 or any(not isinstance(v, (int, np.integer)) for v in roi):
        raise ValueError("Dose ROI must contain four integer pixel coordinates.")
    if roi[2] <= 0 or roi[3] <= 0:
        raise ValueError("Dose ROI must have positive width and height.")


def save_reduction_checkpoint(
    result: ReductionResult, path: str | Path, *, cancel_event: threading.Event | None = None,
) -> str:
    """Commit an immutable, lossless Zarr v3 reduction with frozen provenance."""
    from neutron_imaging_tools.workflow import StageStore
    from .exporting import build_export_manifest

    if result.config is None:
        raise ValueError("A reduction configuration is required for checkpointing.")
    _check_cancelled(cancel_event)
    destination = Path(path).expanduser().resolve()
    manifest = build_export_manifest(result)
    arrays = {}
    if result.white is not None:
        arrays["white"] = np.asarray(result.white)
    if result.dark_correction_applied:
        arrays["dark"] = np.asarray(result.dark)
    products = []
    for index, (name, product) in enumerate(result.products.items()):
        prefix = f"product_{index}"
        arrays[f"{prefix}_combined"] = np.asarray(product.combined)
        if product.transmission is not None:
            arrays[f"{prefix}_transmission"] = np.asarray(product.transmission)
        if product.attenuation is not None:
            arrays[f"{prefix}_attenuation"] = np.asarray(product.attenuation)
        if product.denoised_transmission is not None:
            arrays[f"{prefix}_denoised_transmission"] = np.asarray(product.denoised_transmission)
        products.append({"name": name, "files": list(product.files), "prefix": prefix,
                         "dose_scale": product.dose_scale,
                         "normalization_diagnostics": product.normalization_diagnostics,
                         "denoising_diagnostics": product.denoising_diagnostics,
                         "has_denoised_transmission": product.denoised_transmission is not None,
                         "has_attenuation": product.attenuation is not None})
    metadata = {
        "schema": "neutron-imaging-gui/reduction-v2", "config": asdict(result.config),
        "products": products, "source_manifest": manifest,
        "processing_elapsed_seconds": result.processing_elapsed_seconds,
        "processing_started_utc": result.processing_started_utc,
        "processing_finished_utc": result.processing_finished_utc,
    }
    try:
        StageStore(destination.parent).write_stage(destination.name, arrays, metadata,
                                                  cancel_event=cancel_event)
    except InterruptedError as exc:
        raise ProcessingCancelled("Checkpoint save cancelled.") from exc
    result.source_manifest = manifest
    return str(destination)


def save_latest_reduction(
    result: ReductionResult, root: str | Path, *, cancel_event: threading.Event | None = None,
) -> str:
    """Replace the latest result after its lossless checkpoint is complete."""
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pending-", dir=root) as staging:
        pending = Path(save_reduction_checkpoint(result, Path(staging) / "latest",
                                                  cancel_event=cancel_event))
        with _latest_reduction_lock(root) as (latest, previous):
            _check_cancelled(cancel_event)
            if latest.exists():
                latest.rename(previous)
            try:
                pending.rename(latest)
            except OSError:
                if previous.exists():
                    previous.rename(latest)
                raise
            if previous.exists():
                shutil.rmtree(previous)
    return str(latest)


@contextmanager
def _latest_reduction_lock(root):
    """Serialize reopening and replacement, and recover an interrupted swap."""
    with (root / ".latest.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        latest, previous = root / "latest", root / ".previous"
        if previous.exists():
            if latest.exists():
                shutil.rmtree(previous)
            else:
                previous.rename(latest)
        yield latest, previous


def load_reduction_checkpoint(path: str | Path) -> ReductionResult:
    """Verify and restore an exact reduction independently of raw acquisitions."""
    source = Path(path).expanduser().resolve()
    if source.name == "latest" and (source.parent / ".latest.lock").is_file():
        with _latest_reduction_lock(source.parent):
            return _load_reduction_stage(source)
    return _load_reduction_stage(source)


def reduction_config_from_dict(values):
    config = dict(values)
    for key in ("white_files", "dark_files", "sample_files", "crop", "dose_roi"):
        if config.get(key) is not None:
            config[key] = tuple(config[key])
    if config.get("dose_rois") is not None:
        config["dose_rois"] = {key: tuple(value) for key, value in config["dose_rois"].items()}
    return ReductionConfig(**config)


def replay_reduction(record, *, memory_mb=None, progress=None, cancel_event=None):
    """Verify small raw inputs before recomputing under the current machine's limits."""
    from neutron_imaging_tools.resources import resource_context

    config = reduction_config_from_dict(record["config"])
    config = replace(config, use_multiprocessing=False, process_count=1, max_memory_mb=memory_mb)
    if not isinstance(record.get("sources"), dict):
        raise ValueError("Missing radiography source identity.")
    with resource_context({"cpus": 1}):
        return run_reduction(config, interactive=True, expected_sources=record["sources"],
                             progress=progress, cancel_event=cancel_event)


def _load_reduction_stage(source):
    from neutron_imaging_tools.workflow import StageStore

    store = StageStore(source.parent)
    metadata = store.manifest(source.name)["metadata"]
    if metadata.get("schema") not in {"neutron-imaging-gui/reduction-v1", "neutron-imaging-gui/reduction-v2"}:
        raise ValueError("Not a radiography reduction checkpoint.")
    group = store.open_stage(source.name, verify_data=True)
    config = reduction_config_from_dict(metadata["config"])

    def plane(key):
        # Map large restored planes one at a time, as in interactive processing.
        image = np.asarray(group[key][:])
        return _map_plane(image) if image.nbytes >= 8 * 1024**2 else image

    products = OrderedDict()
    for product in metadata["products"]:
        prefix, name = product["prefix"], product["name"]
        products[name] = ImageProducts(
            name=name, files=tuple(product["files"]),
            combined=plane(f"{prefix}_combined"),
            transmission=(plane(f"{prefix}_transmission")
                          if config.normalize else None),
            attenuation=(plane(f"{prefix}_attenuation")
                         if product["has_attenuation"] else None),
            dose_scale=product["dose_scale"],
            normalization_diagnostics=product.get("normalization_diagnostics"),
            denoised_transmission=(plane(f"{prefix}_denoised_transmission")
                                   if product.get("has_denoised_transmission", False) else None),
            denoising_diagnostics=product.get("denoising_diagnostics"),
        )
    white = dark = None
    if config.normalize:
        white = plane("white")
        dark = plane("dark") if config.dark_files else np.zeros_like(white)
    return ReductionResult(
        white=white, dark=dark,
        products=products, config=config,
        processing_elapsed_seconds=metadata.get("processing_elapsed_seconds"),
        processing_started_utc=metadata.get("processing_started_utc"),
        processing_finished_utc=metadata.get("processing_finished_utc"),
        source_manifest=metadata["source_manifest"],
    )


def _check_cancelled(cancel_event) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ProcessingCancelled("Processing cancelled.")


def _natural_key(value: str | Path):
    return [int(token) if token.isdigit() else token.lower() for token in re.split(r"(\d+)", str(value))]
