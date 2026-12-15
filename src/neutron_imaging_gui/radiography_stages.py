"""One-sample review of individual radiography operations."""

from collections import OrderedDict
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from .image_analysis import mark_replacements
from .processing import (
    ReductionConfig,
    _apply_filter,
    _calculate_attenuation,
    _check_cancelled,
    _denoise_transmission,
    _filter_enabled,
    _filter_merged,
    _align_white,
    _merge_files,
    _normalize_sample,
    _preflight_reduction_memory,
    _radiography_memory_budget,
    _raw_filter_enabled,
    _reference_denominator,
    _source_image_layouts,
    load_image,
)


RADIOGRAPHY_STAGES = (
    "crop", "merge", "raw_filter", "alignment", "normalize", "dose", "normalized_filter", "denoise", "attenuation",
)
_COUNT_STAGES = RADIOGRAPHY_STAGES[:3]
_ROLE_NAMES = {"sample": "sample", "white": "white field", "dark": "dark field"}
_PREVIEW_WIDTH = 1000
_MAX_CACHE_BYTES = 512 * 1024**2


@dataclass(frozen=True)
class _Image:
    identity: str
    array: np.ndarray
    message: str = ""


@dataclass(frozen=True)
class RadiographyStageState:
    """Cached upstream planes for a workspace preview, never an exposure stack."""

    _images: dict


@dataclass(frozen=True)
class RadiographyStageResult:
    before: np.ndarray
    after: np.ndarray
    before_title: str
    after_title: str
    message: str
    state: RadiographyStageState
    input_identity: str
    comparable: bool
    before_shape: tuple[int, int]
    after_shape: tuple[int, int]
    before_origin: tuple[int, int]
    after_origin: tuple[int, int]
    before_stride: int
    after_stride: int
    outlier_map: np.ndarray | None = None


def _identity(*value):
    from neutron_imaging_tools.workflow import canonical_json

    return sha256(canonical_json(value).encode()).hexdigest()


def _source_stamp(paths):
    entries = []
    for name in paths:
        path = Path(name)
        info = path.stat()
        entries.append((str(path.resolve()), info.st_dev, info.st_ino, info.st_size,
                        info.st_mtime_ns, info.st_ctime_ns))
    return entries


def _preview(image):
    stride = max(1, (max(image.shape) + _PREVIEW_WIDTH - 1) // _PREVIEW_WIDTH)
    # A copy prevents a small preview from retaining a detector-size allocation.
    return image[::stride, ::stride].copy(), stride


def _array_bytes(images):
    unique = {id(image): image.nbytes for image in images}
    return sum(unique.values())


def _stage_config(config, stage, files):
    normalize = stage not in _COUNT_STAGES
    if normalize and not config.normalize:
        raise ValueError("Choose normalized transmission and select white fields to use this step.")
    raw_filter = stage not in {"crop", "merge"}
    dose = config.dose_normalization and stage not in {*_COUNT_STAGES, "alignment", "normalize"}
    denoise = stage in {"denoise", "attenuation"}
    return replace(
        config,
        sample_files=files,
        normalize=normalize,
        white_alignment=config.white_alignment if normalize else None,
        use_multiprocessing=False,
        merge_method=config.merge_method if stage != "crop" else "mean",
        reference_params=config.reference_params if stage != "crop" else None,
        raw_filter=config.raw_filter if raw_filter else None,
        gamma_filter=config.gamma_filter and raw_filter,
        gamma_size=config.gamma_size if raw_filter else 5,
        dose_normalization=dose,
        dose_statistic=config.dose_statistic if dose else "median",
        normalized_filter=config.normalized_filter if stage in {"normalized_filter", "denoise", "attenuation"} else None,
        denoise_method=config.denoise_method if denoise else "none",
        denoise_params=config.denoise_params if denoise else None,
        calculate_attenuation=config.calculate_attenuation and stage == "attenuation",
        attenuation_clip_min=config.attenuation_clip_min if stage == "attenuation" else 1e-6,
    )


class _StageWork:
    def __init__(self, config, stage, sample, role, sources, state, progress, cancel_event):
        self.config = config
        self.stage = stage
        self.sample = sample
        self.role = role
        self.sources = sources
        self.stamps = {key: _source_stamp(files) for key, files in sources.items()}
        self.previous = {} if state is None else state._images
        self.images = OrderedDict(self.previous)
        self.progress = progress
        self.cancel_event = cancel_event
        self.budget = _radiography_memory_budget(config)
        self.cache_limit = min(_MAX_CACHE_BYTES, self.budget // 4)
        self.total = sum(map(len, sources.values())) + 12
        self.completed = 0
        self.origin = (0, 0) if config.crop is None else (config.crop[0], config.crop[2])

    def update(self, _stage, message, increment=0):
        _check_cancelled(self.cancel_event)
        self.completed = min(self.total - 1, self.completed + increment)
        if self.progress is not None:
            self.progress(self.stage, self.completed, self.total, message)

    def _retained_bytes(self, *live):
        return _array_bytes([*(item.array for item in self.previous.values()),
                             *(item.array for item in self.images.values()), *live])

    def _check_memory(self, scratch, *live):
        needed = self._retained_bytes(*live) + scratch
        if needed > self.budget:
            raise MemoryError(
                f"This stage needs about {needed / 1024**3:.2f} GiB with cached images, "
                f"exceeding its {self.budget / 1024**3:.2f} GiB working budget. "
                "Choose a smaller detector crop or increase the memory budget."
            )

    def _image(self, slot, identity, compute):
        cached = self.images.pop(slot, None)
        if cached is not None and cached.identity == identity:
            self.images[slot] = cached
            return cached
        array, message = compute()
        image = _Image(identity, array, message)
        if array.nbytes <= self.cache_limit:
            self.images[slot] = image
            while _array_bytes(item.array for item in self.images.values()) > self.cache_limit:
                self.images.popitem(last=False)
        return image

    def _source_identity(self, role):
        return _identity(self.stamps[role], self.config.crop)

    def _first_image(self, role, *, full=False):
        path = self.sources[role][0]
        _, peaks, shape = _source_image_layouts((path,), self.cancel_event)
        crop = None if full else self.config.crop
        if crop is not None and (crop[1] > shape[0] or crop[3] > shape[1]):
            raise ValueError(f"Detector crop {crop} exceeds native image shape {shape} for {path}.")
        rows, cols = shape if crop is None else (crop[1] - crop[0], crop[3] - crop[2])
        self._check_memory(peaks[path] + 2 * rows * cols * np.dtype(np.float32).itemsize)
        self.update("load", f"Reading {Path(path).name}")
        return load_image(path, crop=crop)

    def _merged(self, role):
        config = self.config
        files = self.sources[role]
        identity = _identity(self._source_identity(role), config.merge_method, config.reference_params or {})

        def compute():
            # Each role has one stack. Validate this stack without reading or
            # budgeting work from the other roles or later operations.
            stack_config = replace(
                config, sample_files=files, white_files=(), dark_files=(), merge_all_samples=True,
                normalize=False, white_alignment=None, dose_normalization=False, calculate_attenuation=False,
                raw_filter=None, gamma_filter=False, normalized_filter=None, denoise_method="none",
            )
            _preflight_reduction_memory(stack_config, self.cancel_event, retained_extra_bytes=self._retained_bytes())
            return _merge_files(files, config, self.cancel_event, self.update, role, _ROLE_NAMES[role]), ""

        return self._image((role, "merge"), identity, compute)

    def _filtered(self, role, prior):
        config = self.config
        if not _raw_filter_enabled(config):
            return prior
        settings = config.raw_filter if config.raw_filter is not None else {"gamma_size": config.gamma_size}
        identity = _identity(prior.identity, "raw_filter", settings)

        def compute():
            self._check_memory(20 * prior.array.nbytes, prior.array)
            return (_filter_merged(prior.array, config, self.update, role, _ROLE_NAMES[role],
                                  ncore=config.process_count), "")

        return self._image((role, "raw_filter"), identity, compute)

    def _counts(self, role):
        return self._filtered(role, self._merged(role))

    def _aligned(self, sample, white):
        identity = _identity(sample.identity, white.identity, self.config.white_alignment)

        def compute():
            self._check_memory(24 * white.array.nbytes, sample.array, white.array)
            self.update("alignment", "Aligning the white field to the sample")
            image, (dy, dx) = _align_white(sample.array, white.array, self.config)
            return image, f"White shift · Y {dy:+.3f} px · X {dx:+.3f} px"

        return self._image(("white", "alignment"), identity, compute)

    def _normalized(self, sample, white, dark, *, dose=False):
        config = self.config
        settings = (config.dose_roi, (config.dose_rois or {}).get(self.sample), config.dose_statistic) if dose else None
        identity = _identity(sample.identity, white.identity, None if dark is None else dark.identity, settings)

        def compute():
            live = [sample.array, white.array]
            if dark is not None:
                live.append(dark.array)
            self._check_memory(8 * sample.array.nbytes, *live)
            offset = np.zeros_like(white.array) if dark is None else dark.array
            denominator, valid = _reference_denominator(white.array, offset)
            transmission, scale, _ = _normalize_sample(
                self.sample, sample.array, white.array, offset, denominator, valid,
                replace(config, dose_normalization=dose), self.update,
            )
            return transmission, "" if scale is None else f"Open-beam dose scale {scale:.6g}"

        return self._image(("sample", "dose" if dose else "normalize"), identity, compute)

    def _result(self, before, after, before_title, after_title, identity, *, message="", comparable=True,
                before_origin=None):
        _check_cancelled(self.cancel_event)
        if any(_source_stamp(files) != self.stamps[role] for role, files in self.sources.items()):
            raise ValueError("A source TIFF changed during the stage. Retry once acquisition has finished.")
        before_view, before_stride = _preview(before)
        after_view, after_stride = (before_view, before_stride) if before is after else _preview(after)
        outlier_map = None
        if self.stage in {"raw_filter", "normalized_filter"} and before is not after:
            outlier_map = np.zeros(before_view.shape, np.uint8)
            changed = total = 0
            for start in range(0, len(before), 128):
                _check_cancelled(self.cancel_event)
                left, right = before[start:start + 128], after[start:start + 128]
                valid = np.isfinite(left) & np.isfinite(right)
                total += np.count_nonzero(valid)
                changed += mark_replacements(outlier_map, before_stride, start, left, right, valid)
            message += f" Replaced {changed:,} of {total:,} finite pixels."
        if self.progress is not None:
            self.progress(self.stage, self.total, self.total, f"{after_title} ready")
        return RadiographyStageResult(
            before_view, after_view, before_title, after_title, message,
            RadiographyStageState(self.images), identity, comparable,
            before.shape, after.shape, self.origin if before_origin is None else before_origin,
            self.origin, before_stride, after_stride, outlier_map,
        )

    def run(self):
        stage, role, config = self.stage, self.role, self.config
        if stage == "crop":
            before = self._first_image(role, full=True)
            crop = config.crop
            if crop is not None and (crop[1] > before.shape[0] or crop[3] > before.shape[1]):
                raise ValueError(f"Detector crop {crop} exceeds native image shape {before.shape}.")
            after = before if crop is None else before[crop[0]:crop[1], crop[2]:crop[3]]
            return self._result(
                before, after, "Full detector", "Cropped detector", _identity(self.stamps[role]),
                message="Detector crop is disabled." if crop is None else "The same crop applies to sample and reference exposures.",
                comparable=before.shape == after.shape, before_origin=(0, 0),
            )
        if stage in ("merge", "raw_filter"):
            merged = self._merged(role)
            if stage == "merge":
                method = config.merge_method.replace("_", " ")
                return self._result(
                    self._first_image(role), merged.array, "First exposure", "Merged counts",
                    self._source_identity(role),
                    message=f"{method} merge of {len(self.sources[role])} {_ROLE_NAMES[role]} exposure(s).",
                )
            filtered = self._filtered(role, merged)
            message = "Raw outlier filtering is disabled."
            if filtered is not merged:
                size = (config.raw_filter or {}).get("size", config.gamma_size)
                message = f"Selective median filtering with a {size} × {size} kernel."
            return self._result(merged.array, filtered.array, "Merged counts", "Outlier-filtered counts",
                                merged.identity, message=message)

        sample = self._counts("sample")
        white = self._counts("white")
        original = white
        if config.white_alignment:
            white = self._aligned(sample, original)
        if stage == "alignment":
            identity = _identity(sample.identity, original.identity)
            if not config.white_alignment:
                return self._result(original.array, sample.array, "White field", "Sample counts", identity,
                                    message="Click a shared detector defect on the white field to enable alignment.",
                                    comparable=False)
            return self._result(original.array, white.array, "White field", "Aligned white field",
                                identity, message=white.message)
        dark = self._counts("dark") if self.sources["dark"] else None
        # Compute the uncorrected normalization only when it is the requested
        # result or the baseline of the selected dose comparison.
        dose = config.dose_normalization and stage != "normalize"
        normalized = self._normalized(sample, white, dark) if stage in {"normalize", "dose"} or not dose else None
        if stage == "normalize":
            reference = "white and dark fields" if dark is not None else "the white field"
            return self._result(sample.array, normalized.array, "Merged sample counts", "Transmission",
                                normalized.identity, message=f"Calibrated against {reference}.", comparable=False)
        transmission = self._normalized(sample, white, dark, dose=True) if dose else normalized
        if stage == "dose":
            return self._result(normalized.array, transmission.array, "Transmission before dose", "Transmission after dose",
                                normalized.identity, message=transmission.message or "Dose correction is disabled.")

        filtered = transmission
        if _filter_enabled(config.normalized_filter):
            def filter_transmission():
                self._check_memory(20 * transmission.array.nbytes, transmission.array)
                self.update("normalized_filter", "Filtering transmission outliers")
                return _apply_filter(transmission.array, config.normalized_filter, ncore=config.process_count), ""

            filtered = self._image(
                ("sample", "normalized_filter"), _identity(transmission.identity, "normalized_filter", config.normalized_filter),
                filter_transmission,
            )
        if stage == "normalized_filter":
            message = "Transmission outlier filtering is disabled."
            if filtered is not transmission:
                size = config.normalized_filter.get("size", 5)
                message = f"Selective median filtering with a {size} × {size} kernel."
            return self._result(transmission.array, filtered.array, "Transmission", "Outlier-filtered transmission",
                                transmission.identity, message=message)

        denoised = filtered
        if config.denoise_method != "none":
            def denoise():
                self._check_memory(2 * filtered.array.nbytes, filtered.array)
                self.update("denoise", "Denoising transmission")
                runtime = replace(config, max_memory_mb=(self.budget - self._retained_bytes(filtered.array)) / 1024**2)
                array, _ = _denoise_transmission(filtered.array, runtime, self.cancel_event)
                return array, ""

            denoised = self._image(
                ("sample", "denoise"), _identity(filtered.identity, config.denoise_method, config.denoise_params or {}), denoise,
            )
        if stage == "denoise":
            message = ("Transmission denoising is disabled." if denoised is filtered else
                       f"Denoising method: {config.denoise_method.replace('_', ' ')}.")
            return self._result(filtered.array, denoised.array, "Transmission before denoising", "Denoised transmission",
                                filtered.identity, message=message)

        if not config.calculate_attenuation:
            return self._result(denoised.array, denoised.array, "Transmission", "Transmission", denoised.identity,
                                message="Attenuation is disabled.")
        self._check_memory(6 * denoised.array.nbytes, denoised.array)
        self.update("attenuation", "Calculating attenuation")
        attenuation = _calculate_attenuation(denoised.array, config.attenuation_clip_min)
        return self._result(denoised.array, attenuation, "Transmission", "Attenuation", denoised.identity,
                            message=f"Applied −log with a transmission floor of {config.attenuation_clip_min:g}.",
                            comparable=False)


def process_radiography_stage(
    config: ReductionConfig, stage, *, sample=None, comparison="sample", state=None, progress=None, cancel_event=None,
):
    """Evaluate a selected step for one sample group and return bounded before/after views."""
    if stage not in RADIOGRAPHY_STAGES:
        raise ValueError(f"Unknown radiography step: {stage}.")
    if comparison not in _ROLE_NAMES:
        raise ValueError(f"Unknown radiography input: {comparison}.")
    _check_cancelled(cancel_event)
    groups = config.sample_groups()
    sample = next(iter(groups), None) if sample is None else sample
    if sample not in groups:
        raise ValueError("Select a sample group for this step.")
    runtime = _stage_config(config, stage, groups[sample])
    runtime.validate()
    sources = {"sample": groups[sample], "white": config.white_files, "dark": config.dark_files}
    if stage == "alignment":
        sources.pop("dark")
    role = comparison if stage in _COUNT_STAGES else "sample"
    if stage in _COUNT_STAGES:
        sources = {role: sources[role]}
        if not sources[role]:
            raise ValueError(f"Select at least one {_ROLE_NAMES[role]} exposure.")
    return _StageWork(runtime, stage, sample, role, sources, state, progress, cancel_event).run()
