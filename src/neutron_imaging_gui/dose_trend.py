"""Group-wise native ROI measurements and recorded reactor-power channels."""

from dataclasses import asdict, dataclass, replace
import re

import numpy as np
import tifffile

from .processing import DoseRegionError, _check_cancelled, _dose_roi_slice
from .radiography_stages import RadiographyStageResult, _identity, _source_stamp, process_radiography_stage


@dataclass(frozen=True)
class DoseTrend:
    identity: str
    groups: tuple[str, ...]
    before: np.ndarray
    after: np.ndarray | None
    power: dict[str, np.ndarray]
    errors: dict[str, str]
    views: dict[str, RadiographyStageResult]
    channel: str = "auto"

    def cached_view(self, config, group, *, downsample=False):
        if group not in self.views:
            return None
        paths = (*config.sample_files, *config.white_files, *config.dark_files)
        if self.identity == _identity(asdict(config), downsample, _source_stamp(paths)):
            return self.views[group]
        return None


def read_power(path, channel="auto"):
    """Read labeled reactor power or a single explicitly selected numeric channel."""
    from neutron_imaging_tools.tiff_fields import selected_field, tiff_fields

    values = {}
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        if channel != "auto":
            field = selected_field(page, channel)
            fields = [field] if field else []
        else:
            fields = tiff_fields(page)
        for field in fields:
            if field.number is None:
                continue
            if channel == "auto":
                name = re.sub("[^a-z0-9]", "", field.name.lower())
                if not re.search(r"reactor(?:thermal)?(?:power|pwr)", name):
                    continue
            label = field.name + (f" ({field.unit})" if field.unit else "")
            values[label] = field.number
    return values


def projection_power(files, channel, cancel):
    """Keep every selected projection position, including unreadable or missing tags."""
    readings = {}
    failed = 0
    for i, path in enumerate(files):
        _check_cancelled(cancel)
        try:
            values = read_power(path, channel)
        except (ValueError, OSError, IndexError):
            failed += 1
            continue
        for name, value in values.items():
            if name not in readings:
                readings[name] = np.full(len(files), np.nan)
            readings[name][i] = value
    return readings, failed


def _power_means(files, cancel_event, channel):
    readings = {}
    for path in files:
        _check_cancelled(cancel_event)
        for key, value in read_power(path, channel).items():
            readings.setdefault(key, []).append(value)
    return {key: float(np.mean(values)) for key, values in readings.items()}


def _median(image, region, crop):
    bounds = _dose_roi_slice(region, image.shape, crop)
    pixels = image[bounds]
    finite = pixels[np.isfinite(pixels)]
    return float(np.median(finite)) if finite.size else np.nan


def preview_dose(config, sample, cache, previous=None, progress=None, cancel_event=None, *, advance=False, downsample=False):
    """Update every group after ROI edits. Scrubbing reuses the completed series."""
    groups = config.sample_groups()
    if sample not in groups:
        raise ValueError("Select a sample group for this step.")
    if config.dose_roi is None:
        result = process_radiography_stage(config, "dose", sample=sample, cache=cache,
                                           progress=progress, cancel_event=cancel_event, downsample=downsample)
        return result, None

    paths = (*config.sample_files, *config.white_files, *config.dark_files)
    stamps = _source_stamp(paths)
    identity = _identity(asdict(config), downsample, stamps)
    if previous and previous.identity == identity and not advance and not previous.errors:
        result = process_radiography_stage(config, "dose", sample=sample, cache=cache,
                                           progress=progress, cancel_event=cancel_event, downsample=downsample)
        return result, previous

    size = len(groups)
    before = np.full(size, np.nan)
    after = np.full(size, np.nan) if config.dose_normalization else None
    power = {}
    errors = {}
    views = {}
    # Bound the display cache at either preview resolution.
    remaining = min(112, (config.max_memory_mb or 1024) / 32) * 1024**2
    for index, (name, files) in enumerate(groups.items()):
        _check_cancelled(cancel_event)
        if progress:
            progress("dose", index, size, f"Dose · {index+1}/{size} · {name}")
        region = (config.dose_rois or {}).get(name, config.dose_roi)
        for key, value in _power_means(files, cancel_event, config.dose_channel).items():
            if key not in power:
                power[key] = np.full(size, np.nan)
            power[key][index] = value
        try:
            result = process_radiography_stage(config, "dose", sample=name, cache=cache,
                                               cancel_event=cancel_event, downsample=downsample)
            before[index] = _median(cache[name, "sample", "normalize"].array, region, config.crop)
            if after is not None:
                after[index] = _median(cache[name, "sample", "dose"].array, region, config.crop)
        except DoseRegionError as exc:
            if advance and config.dose_normalization:
                raise DoseRegionError(f"{name}: {exc}") from exc
            # Keep the uncorrected image editable even if its ROI is unusable.
            errors[name] = str(exc)
            result = process_radiography_stage(replace(config, dose_normalization=False), "dose",
                                               sample=name, cache=cache, cancel_event=cancel_event, downsample=downsample)
            result = replace(result, message=str(exc))
        size_bytes = result.before.nbytes + result.after.nbytes
        if size_bytes <= remaining:
            views[name] = replace(result, state=None)
            remaining -= size_bytes
        if name == sample:
            selected = result
    if stamps != _source_stamp(paths):
        raise ValueError("A source TIFF changed during dose processing. Please retry.")
    if progress:
        progress("dose", size, size, "Dose trend ready")
    return selected, DoseTrend(identity, tuple(groups), before, after, power, errors, views, config.dose_channel)
