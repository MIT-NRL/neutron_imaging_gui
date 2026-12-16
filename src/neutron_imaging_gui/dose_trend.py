"""Group-wise native ROI measurements and recorded reactor-power channels."""

from dataclasses import asdict, dataclass, replace
import json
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

    def cached_view(self, config, group, *, downsample=False):
        if group not in self.views:
            return None
        paths = (*config.sample_files, *config.white_files, *config.dark_files)
        if self.identity == _identity(asdict(config), downsample, _source_stamp(paths)):
            return self.views[group]
        return None


def _power_values(key, value):
    """Accept explicit power labels only, never guess from a numeric tag ID."""
    if isinstance(value, dict):
        for name, item in value.items():
            yield from _power_values(f"{key}:{name}" if key else name, item)
        return
    name = re.sub("[^a-z0-9]", "", key.lower())
    if "reactorpower" not in name and "reactorpwr" not in name:
        return
    match = re.fullmatch(r"\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)\s*([kmg]?w|%)?\s*",
                         str(value), re.I)
    if match and np.isfinite(number := float(match[1])):
        yield key.strip() + (f" ({match[2]})" if match[2] else ""), number


def read_power(path):
    """Read areaDetector Name:Value strings and JSON descriptions without pixels."""
    values = {}
    with tifffile.TiffFile(path) as tif:
        for tag in tif.pages[0].tags.values():
            if tag.dtype != tifffile.DATATYPE.ASCII:
                continue
            text = str(tag.value).strip()
            if text.startswith("{"):
                try:
                    values.update(_power_values("", json.loads(text)))
                except json.JSONDecodeError:
                    pass
            else:
                for line in text.splitlines():
                    parts = re.split(r"[:=](?=[^:=]*$)", line, maxsplit=1)
                    if len(parts) == 2:
                        values.update(_power_values(*parts))
    return values


def _power_means(files, cancel_event):
    readings = {}
    for path in files:
        _check_cancelled(cancel_event)
        for channel, value in read_power(path).items():
            readings.setdefault(channel, []).append(value)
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
        for key, value in _power_means(files, cancel_event).items():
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
    return selected, DoseTrend(identity, tuple(groups), before, after, power, errors, views)
