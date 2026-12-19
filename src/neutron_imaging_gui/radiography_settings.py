"""Portable radiography processing choices, independent of a workspace or its images."""

from copy import deepcopy
import json
from pathlib import Path

from .processing import (
    RADIOGRAPHY_OUTPUTS, _validate_crop, _validate_filter_options, _validate_roi,
    validate_reference_params, validate_white_alignment,
)

SCHEMA = "neutron-imaging-gui/radiography-settings-v1"
MERGE_METHODS = {
    "MAD adaptive": "mad_adaptive",
    "Robust median": "median",
    "MAD average": "mad",
    "Median": "median",
    "Mean": "mean",
}
_FIELDS = {
    "reference_method", "outliers", "dose", "radiography_crop", "radiography_output",
    "merge_all_samples", "combine_matching_scans", "radiography_denoise", "advanced_settings", "raw_filter",
    "normalized_filter", "radiography_alignment",
}
_EXPERT = {"reference_params", "outliers", "normalized_outliers", "denoise_params"}


def _number(value, low, high, name):
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"{name} must be a number between {low:g} and {high:g}.")


def _check_filter(options, expert):
    keys = {"enabled", "backend", "size", "dif", "threshold", "threshold_mode", "symmetric"}
    if not isinstance(options, dict) or not keys <= options.keys():
        raise ValueError("Incomplete outlier settings.")
    if any(type(options[key]) is not bool for key in ("enabled", "symmetric")):
        raise ValueError("Outlier switches must be true or false.")
    if type(options["size"]) is not int or not 3 <= options["size"] <= 99 or options["size"] % 2 == 0:
        raise ValueError("Outlier kernel size must be odd and between 3 and 99.")
    if options["backend"] not in ("auto", "scipy", "opencv", "tomopy"):
        raise ValueError("Unknown outlier backend.")
    if options["threshold_mode"] not in ("shared", "per_image"):
        raise ValueError("Unknown outlier threshold mode.")
    if options["dif"] != "auto":
        _number(options["dif"], 1e-7, 1e12, "Outlier difference")
    _number(options["threshold"], 1e-6, 1e6, "Outlier threshold")
    _validate_filter_options({**expert, **options})


def validate_alignment_controls(settings, *, draft=False):
    if not isinstance(settings, dict) or type(settings.get("enabled")) is not bool:
        raise ValueError("Check the white-field alignment switch.")
    options = dict(settings)
    enabled = options.pop("enabled")
    validate_white_alignment(options, draft=draft or not enabled)


def validate_dose_channel(channel):
    if channel != "auto":
        from neutron_imaging_tools.tiff_fields import is_selector

        if not is_selector(channel):
            raise ValueError("Choose a numeric TIFF field or automatic reactor power detection.")


def validate_dose_overrides(overrides):
    if not isinstance(overrides, dict):
        raise ValueError("Expected dose regions keyed by sample group.")
    for name, region in overrides.items():
        if (not isinstance(name, str) or not name or not isinstance(region, list)
                or any(type(v) is not int or v < 0 for v in region)):
            raise ValueError("Expected native pixel bounds for each sample group.")
        _validate_roi(region)


def _validate(settings):
    from neutron_imaging_tools.denoising import validate_denoising

    if set(settings) != {"pipeline", "dose_roi"}:
        raise ValueError("Expected a radiography pipeline and dose ROI.")
    pipe = settings["pipeline"]
    if not isinstance(pipe, dict) or set(pipe) - {"radiography_dose_rois", "dose_channel"} != _FIELDS:
        raise ValueError("Incomplete or unknown radiography settings.")
    if any(type(pipe[key]) is not bool for key in ("outliers", "dose", "merge_all_samples", "combine_matching_scans")):
        raise ValueError("Processing switches must be true or false.")
    validate_alignment_controls(pipe["radiography_alignment"])
    validate_dose_channel(pipe.get("dose_channel", "auto"))
    validate_dose_overrides(pipe.get("radiography_dose_rois", {}))
    if pipe["merge_all_samples"] and pipe["combine_matching_scans"]:
        raise ValueError("Choose one sample grouping mode.")
    if pipe["radiography_output"] not in RADIOGRAPHY_OUTPUTS:
        raise ValueError("Unknown normalization mode.")
    crop, roi = pipe["radiography_crop"], settings["dose_roi"]
    if crop is not None:
        _validate_crop(crop)
    if roi is not None:
        _validate_roi(roi)
        if any(type(x) is not int for x in roi):
            raise ValueError("ROI coordinates must be integers.")
    expert = pipe["advanced_settings"]
    if (not isinstance(expert, dict) or expert.keys() - _EXPERT
            or not all(isinstance(options, dict) for options in expert.values())):
        raise ValueError("Invalid radiography expert settings.")
    method = pipe["reference_method"]
    if method not in MERGE_METHODS:
        raise ValueError("Unknown merge method.")
    validate_reference_params(MERGE_METHODS[method], expert.get("reference_params", {}))
    _check_filter(pipe["raw_filter"], expert.get("outliers", {}))
    _check_filter(pipe["normalized_filter"], expert.get("normalized_outliers", {}))
    if pipe["raw_filter"]["enabled"] != pipe["outliers"]:
        raise ValueError("Conflicting raw outlier switches.")
    noise = pipe["radiography_denoise"]
    if not isinstance(noise, dict) or noise.keys() - {"method", "sigma", "manual_sigma", "strength"}:
        raise ValueError("Invalid denoising settings.")
    if noise.get("sigma", "auto") != "auto":
        _number(noise["sigma"], 1e-8, 1e9, "Noise sigma")
    _number(noise.get("manual_sigma", 0.01), 1e-8, 1e9, "Manual sigma")
    _number(noise.get("strength", 1), 1e-4, 1000, "Denoising strength")
    method = noise.get("method", "none")
    validate_denoising(method, expert.get("denoise_params") if method != "none" else None)


def encode_settings(snapshot):
    settings = deepcopy(snapshot)
    settings["pipeline"]["advanced_settings"].pop("ring", None)
    _validate(settings)
    return json.dumps({"schema": SCHEMA, **settings}, indent=2, allow_nan=False) + "\n"


def load_settings(path):
    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(settings, dict) or settings.pop("schema", None) != SCHEMA:
        raise ValueError("Choose radiography settings saved with File → Export processing settings.")
    _validate(settings)
    return settings
