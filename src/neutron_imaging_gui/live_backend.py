"""Small scientific adapter shared by workspace workers and headless workflows."""

from __future__ import annotations

import importlib.util
import json
import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np

from neutron_imaging_tools.workflow import (
    StageStore,
    default_recipe,
    preparation_settings as preparation_settings,
    validate_recipe,
    volume_read_array,
    RAW_FILTER_SCOPE,
    TIFF_READER as TIFF_READER,
)
from neutron_imaging_tools.workflow_runner import (
    PREPARED_ATTENUATION,
    _resamples_projections,
    attenuation_stage,
    tiff_metadata,
    prepare_recipe,
    preview_recipe,
    run_recipe,
    _atomic_json,
)


from .volume_checkpoint import (CROP_STAGE_PREFIX, POSTPROCESS_STAGE_PREFIX, WORKING_PREFIX, SAVED_PREFIX, crop_bounds,
                                is_volume_stage, save_volume_crop)
from .workspace_model import DENOISE_CODES, GPU_VO_LABEL
from .reference_weights import reference_key


def discover_dataset(folder, *, recursive=True, cancel_event=None):
    """Use the same TIFF discovery for automatic and role-specific imports."""
    from .processing import discover_tiffs

    sources = {"projections": [], "white": [], "dark": []}
    for path in discover_tiffs([folder], recursive=recursive, cancel_event=cancel_event):
        label = Path(path).name.lower()
        if any(token in label for token in ("whitefield", "white_field", "openbeam", "flatfield")):
            role = "white"
        elif any(token in label for token in ("darkfield", "dark_field")):
            role = "dark"
        else:
            role = "projections"
        sources[role].append(path)
    first = sources["projections"] or sources["white"]
    metadata = tiff_metadata(first[0]) if first else {}
    return {"sources": sources, "shape": metadata.get("shape"),
            "pixel_size_mm": (metadata.get("pixel_size_um") or 0) / 1000 or None}


def capabilities():
    from neutron_imaging_tools.advanced import advanced_capabilities
    from neutron_imaging_tools.denoising import gpu_denoising_status
    from .learned_center import available as learned_center_available

    records = {
        "leap": {
            "available": importlib.util.find_spec("leapctype") is not None,
            "methods": ["FBP", "RWLS", "RWLS + TV", "SIRT", "MLTR", "ASDPOCS"],
            "reason": "Install LEAP and configure a GPU for reconstruction",
        },
        "tomopy": {
            "available": importlib.util.find_spec("tomopy") is not None,
            "methods": ["gridrec", "fbp", "sirt"],
            "reason": "Install TomoPy; currently available for slice trials",
        },
        "tomocupy": {
            "available": False,
            "methods": ["fourierrec", "lprec", "linerec"],
            "reason": "TomoCuPy execution adapter is pending; LEAP supports detector roll now",
        },
    }
    leap_calibration = False
    if records["leap"]["available"]:
        try:
            import leapctype

            model = leapctype.tomographicModels()
            leap_calibration = all(callable(getattr(model, name, None))
                                   for name in ("find_centerCol", "conjugate_difference"))
            count = model.number_of_gpus()
            records["leap"].update(local_available=count > 0, gpu_count=count)
        except Exception as exc:
            records["leap"].update(available=False, reason=str(exc))
    return {
        "backends": records,
        "advanced": advanced_capabilities(),
        "denoising_gpu": gpu_denoising_status(),
        "geometry": {
            "consensus": True,
            "phase": True,
            "vo": importlib.util.find_spec("tomopy") is not None,
            "leap": leap_calibration,
            "learned": learned_center_available(),
        },
    }


def _apply_input_settings(recipe, session, options):
    sources = session["sources"]
    recipe["input"].update(
        projection_files=list(sources["projections"]),
        white_files=list(sources["white"]),
        dark_files=list(sources["dark"]),
    )
    recipe["loading"].update(
        binning=list(options.get("binning", [8, 8])),
        stride=options.get("projection_stride", 1),
        max_projections=options.get("max_projections") or None,
        crop=options.get("crop"),
    )
    if options.get("angle_source") == "metadata":
        recipe["input"].pop("angles_deg", None)
    if options.get("angle_source") == "saved" and session.get("saved_angles_deg") is not None:
        recipe["input"]["angles_deg"] = list(session["saved_angles_deg"])
    if options.get("angle_source") == "manual":
        manual = options.get("manual_angles", {})
        recipe["input"]["angles_deg"] = np.linspace(
            manual.get("start", 0),
            manual.get("stop", 360),
            len(sources["projections"]),
            endpoint=manual.get("endpoint", False),
        ).tolist()
    for key, default in (
        ("angle_key", "auto"),
        ("angle_scale", 1.0),
        ("angle_offset_deg", 0.0),
        ("angle_unwrap", False),
    ):
        value = options.get(key, recipe["input"].get(key, default))
        if value != default or key in recipe["input"]:
            recipe["input"][key] = value


def make_recipe(session, options):
    recipe = deepcopy(session.get("scientific_recipe") or default_recipe())
    defaults = default_recipe()["preparation"]
    preparation = recipe["preparation"]
    original_raw_filter = deepcopy(preparation["outliers"])
    original_normalized_filter = deepcopy(
        preparation.setdefault(
            "normalized_outliers", defaults.get("normalized_outliers", {"enabled": False})
        )
    )
    preparation.setdefault("reference_params", {})
    preparation.pop("bad_pixels", None)  # Retired temporary interpolation settings.
    pipe = session["pipeline"]
    if "white_alignment_enabled" in pipe:
        preparation["white_alignment"] = (
            json.loads(pipe.get("white_alignment_text", "{}"))
            if pipe["white_alignment_enabled"] else None
        )
    else:
        preparation.setdefault("white_alignment", None)
    geometry = session["geometry"]
    recipe["geometry"].pop("rigid_alignment", None)
    if geometry.get("rigid_alignment"):
        recipe["geometry"]["rigid_alignment"] = deepcopy(geometry["rigid_alignment"])
    recipe["geometry"].pop("motion_shift_px", None)
    if geometry.get("motion_shift_px"):
        recipe["geometry"]["motion_shift_px"] = list(geometry["motion_shift_px"])
    recon = session["reconstruction"]
    _apply_input_settings(recipe, session, options)
    rings = {
        "None": "none",
        "Vo · combined": "vo",
        GPU_VO_LABEL: "vo_gpu",
        "Sorting": "sorting",
        "Fourier-wavelet": "fourier_wavelet",
        "BM3D · streak": "bm3d",
        "BM3D · multiscale": "bm3d",
        "Fourier-SVD": "fourier_svd",
    }
    denoisers = DENOISE_CODES
    if pipe["denoising"] not in denoisers:
        raise ValueError(
            f"Unknown projection denoiser: {pipe['denoising']}"
        )
    reference = {
        "MAD adaptive": "mad_adaptive",
        "MAD average": "mad",
        "Robust median": "median",
        "Median": "median",
        "Mean": "mean",
    }
    if preparation["reference_method"] != reference[pipe["reference_method"]]:
        preparation["reference_params"] = {}
    recipe["preparation"].update(
        reference_method=reference[pipe["reference_method"]],
        ring_method=rings[pipe["ring_method"]],
        denoise=denoisers[pipe["denoising"]],
    )
    recipe["preparation"]["outliers"]["enabled"] = pipe["outliers"]
    if pipe["dose"]:
        roi = session["display"].get("roi")
        if not roi:
            raise ValueError("Draw an open-beam ROI before enabling dose correction")
        x, y, w, h = roi
        recipe["preparation"]["dose_roi"] = [y, y + h, x, x + w]
    else:
        recipe["preparation"]["dose_roi"] = None
    # Method-specific settings are explicit and never passed to unrelated APIs.
    if (session.get("scientific_recipe") or {}).get("preparation", {}).get("denoise") != preparation["denoise"]:
        preparation["denoise_params"] = {}
    prior_ring = (session.get("scientific_recipe") or {}).get("preparation", {}).get("ring_method")
    ring_defaults = {}
    if pipe["ring_method"] == "Vo · combined":
        ring_defaults["ncore"] = 1
    if pipe["ring_method"].startswith("BM3D"):
        ring_defaults.update(mode="streak", multiscale=pipe["ring_method"] == "BM3D · multiscale",
                             sigma_random=max(.001, float(pipe["strength"])))
    prior_params = preparation["ring"] if prior_ring == preparation["ring_method"] else {}
    preparation["ring"] = ring_defaults | prior_params
    recipe["geometry"].update(
        center=float(geometry["center"]),
        roll_deg=float(geometry["roll"]),
        correction="resample" if "Resample" in geometry.get("correction", "") else "model",
        estimator={
            "Multi-pair consensus": "consensus",
            "Phase correlation": "phase_correlation",
            "Vo Fourier consistency": "vo",
            "LEAP conjugate rays": "leap",
            "Learned center picker": "learned",
        }.get(geometry.get("estimator"), geometry.get("estimator", "consensus")),
    )
    by, bx = recipe["loading"]["binning"]
    pixel = session["display"]["pixel_size_mm"]
    # Session stores native detector pixel pitch; geometry uses loaded pixels.
    recipe["geometry"].update(
        pixel_size_mm=pixel * bx,
        pixel_height_mm=session["display"].get("pixel_height_mm", pixel) * by,
    )
    recipe["reconstruction"].update(
        backend=recon["backend"].lower(),
        method=recon["method"],
        num_iter=int(recon.get("num_iter", 20)),
        chunk_size=int(recon.get("chunk_size", 16)),
        pad_each=int(recon.get("pad_each", 4)),
    )
    recipe["reconstruction"].pop("chunk_mode", None)
    recipe["reconstruction"].pop("rwls_noise_ratio", None)
    if recon["method"].upper().startswith("RWLS") and "rwls_noise_ratio" in recon:
        if recon.get("rwls_reference_key") != reference_key(session["sources"], recipe["loading"]):
            raise ValueError("References, binning or crop changed. Reset RWLS weights in Run.")
        recipe["reconstruction"]["rwls_noise_ratio"] = recon["rwls_noise_ratio"]
    if recon["backend"].lower() == "leap" and recon["method"].upper() != "FBP":
        mode = recon.get("chunk_mode", "independent")
        if mode != "independent":
            recipe["reconstruction"]["chunk_mode"] = mode
    for key in ("preconditioner", "z_range", "xy_crop"):
        if key in recon:
            recipe["reconstruction"][key] = deepcopy(recon[key])
    for key in ("cpus", "gpus", "memory_gb", "walltime", "partition", "account", "python"):
        if key in recon:
            recipe["execution"][key] = recon[key]
    recipe["output"]["directory"] = str(options.get("output_dir", ""))
    advanced = pipe.get("advanced_settings")
    if isinstance(advanced, dict):
        advanced = {key: value for key, value in advanced.items() if key != "bad_pixels"}
    if advanced is not None:
        if not isinstance(advanced, dict) or set(advanced) - {
            "ring",
            "denoise_params",
            "outliers",
            "normalized_outliers",
            "reference_params",
        }:
            raise ValueError(
                "Advanced method settings accept ring, denoise_params, outliers, "
                "normalized_outliers and reference_params objects"
            )
        for key, value in advanced.items():
            if not isinstance(value, dict):
                raise ValueError(f"Advanced {key} must be a JSON object")
            # A method editor holds the whole configuration, including deletions.
            # Keep only the selected method's required defaults when replacing it.
            if key == "ring":
                preparation[key] = ring_defaults | deepcopy(value)
            elif key in ("denoise_params", "reference_params"):
                preparation[key] = deepcopy(value)
            else:
                preparation[key].update(value)
    for session_key, recipe_key, original in (
        ("raw_filter", "outliers", original_raw_filter),
        ("normalized_filter", "normalized_outliers", original_normalized_filter),
    ):
        config = pipe.get(session_key)
        if config is not None:
            if not isinstance(config, dict):
                raise ValueError(f"pipeline.{session_key} must be an object")
            preparation[recipe_key].update(deepcopy(config))
        if recipe_key == "outliers":
            preparation[recipe_key]["enabled"] = pipe["outliers"]
            # A saved raw filter with no threshold mode already uses shared
            # calibration. Keep its checkpoint identity when displaying it.
            if (session.get("scientific_recipe") and "threshold_mode" not in original
                    and preparation[recipe_key].get("threshold_mode") == "shared"):
                preparation[recipe_key].pop("threshold_mode")
        # Disabled settings have no numerical effect. Preserve the legacy
        # representation so reopening a workspace can reuse its checkpoints.
        if not preparation[recipe_key].get("enabled") and not original.get("enabled"):
            preparation[recipe_key] = original
    if recon.get("regularization") is not None:
        recipe["reconstruction"]["regularization"] = deepcopy(recon["regularization"])
    recipe["preparation"]["outliers"]["enabled"] = pipe["outliers"]
    return validate_recipe(recipe)


def inspect_angles(session, options, progress=None, cancel_event=None):
    """Preview every selected angle and every available rotation-motor field.

    This read-only inspector does not require references, a dose ROI, or valid
    reconstruction parameters. Missing/duplicate angles remain visible in the
    report so the user can select the correct metadata field before preparing.
    """
    from concurrent.futures import CancelledError
    from neutron_imaging_tools.workflow_runner import _selected, tiff_metadata

    recipe = default_recipe()
    saved_input = (session.get("scientific_recipe") or {}).get("input", {})
    recipe["input"].update(deepcopy(saved_input))
    _apply_input_settings(recipe, session, options)
    recipe = validate_recipe(recipe)
    files, indices = _selected(recipe)
    settings = recipe["input"]
    field = settings.get("angle_key", "auto")
    supplied = settings.get("angles_deg")
    if supplied is not None:
        if len(supplied) == len(settings["projection_files"]):
            raw_angles = [supplied[i] for i in indices]
        elif len(supplied) == len(files):
            raw_angles = list(supplied)
        else:
            raise ValueError("Explicit angle count must match the original or selected projections")
    else:
        raw_angles = []
    rows, available, used = [], set(), set()
    for position, (path, index) in enumerate(zip(files, indices)):
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("Angle inspection canceled")
        metadata = tiff_metadata(path, angle_key=field)
        fields = dict(metadata.get("angle_fields", {}))
        available.update(fields)
        if supplied is None:
            raw_angles.append(metadata.get("angle_deg"))
            if metadata.get("angle_key"):
                used.add(metadata["angle_key"])
        rows.append(
            {
                "index": index,
                "selected_index": position,
                "file": str(path),
                "angle_fields": fields,
                "raw_angle_deg": raw_angles[position],
            }
        )
        if progress is not None:
            progress(
                (position + 1) / len(files),
                f"Inspecting projection angles {position + 1}/{len(files)}",
            )
    finite = np.asarray([np.nan if value is None else value for value in raw_angles], dtype=float)
    if settings.get("angle_unwrap", False):
        # A missing measurement splits the sequence; never bridge an unknown gap.
        for segment in np.split(np.arange(len(finite)), np.flatnonzero(~np.isfinite(finite))):
            segment = segment[np.isfinite(finite[segment])]
            if segment.size:
                finite[segment] = np.rad2deg(np.unwrap(np.deg2rad(finite[segment])))
    values = finite * settings.get("angle_scale", 1.0) + settings.get("angle_offset_deg", 0.0)
    effective = [float(v) if np.isfinite(v) else None for v in values]
    for row, value in zip(rows, effective):
        row["angle_deg"] = value
    valid = values[np.isfinite(values)]
    warnings = []
    missing = int((~np.isfinite(values)).sum())
    if missing:
        warnings.append(f"{missing} selected projections are missing the chosen angle field.")
    duplicates = int(valid.size - np.unique(np.round(valid, 6)).size)
    if duplicates:
        warnings.append(
            f"{duplicates} repeated numeric angles; check the rotation stage or acquisition order."
        )
    differences = np.diff(values)
    differences = differences[np.isfinite(differences)]
    monotonic = bool(differences.size and (np.all(differences > 0) or np.all(differences < 0)))
    if differences.size and not monotonic:
        warnings.append(
            "Angles change direction or repeat. Check the field and use unwrapping for 360° crossings."
        )
    nonzero = np.abs(differences[np.abs(differences) > 1e-8])
    typical = float(np.median(nonzero)) if nonzero.size else 0.0
    jumps = int(np.count_nonzero(np.abs(differences) > max(3 * typical, 1.0)))
    if jumps:
        warnings.append(f"{jumps} large angle jumps relative to the typical step.")
    if len(used) > 1:
        warnings.append(
            "Automatic selection used different metadata fields across files; choose one explicit field."
        )
    span = float(np.ptp(valid)) if valid.size else 0.0
    if valid.size and span < 1e-6:
        warnings.append(
            "The selected rotation field is constant; it cannot describe a tomography scan."
        )
    if valid.size and span < 170:
        warnings.append(
            f"Selected angular span is only {span:.3f}°; assess whether the scan is complete."
        )
    summary = {
        "count": len(files),
        "valid_count": int(valid.size),
        "missing_count": missing,
        "duplicate_count": duplicates,
        "minimum_deg": float(valid.min()) if valid.size else None,
        "maximum_deg": float(valid.max()) if valid.size else None,
        "span_deg": span,
        "median_step_deg": float(np.median(differences)) if differences.size else None,
        "monotonic": monotonic,
        "jump_count": jumps,
        "scale": settings.get("angle_scale", 1.0),
        "offset_deg": settings.get("angle_offset_deg", 0.0),
        "unwrap": settings.get("angle_unwrap", False),
    }
    return {
        "available_fields": sorted(available),
        "selected_field": "Explicit angles"
        if supplied is not None
        else next(iter(used))
        if field == "auto" and len(used) == 1
        else field,
        "angles_deg": effective,
        "indices": indices,
        "rows": rows,
        "warnings": warnings,
        "summary": summary,
        "angle_source": options.get("angle_source", "metadata"),
    }


def prepared_shape(recipe):
    """(projections, rows, columns) after crop and binning, from one TIFF header."""
    from neutron_imaging_tools.workflow_runner import _geometry, _selected, tiff_metadata

    recipe = validate_recipe(recipe)
    files, _ = _selected(recipe)
    _, (height, width) = _geometry(recipe, tiff_metadata(files[0])["shape"])
    return len(files), height, width


def preview_for_roi(recipe, index=0):
    """Read one cropped/binned raw plane in the preparation coordinate frame."""
    from neutron_imaging_tools.workflow_runner import _geometry, _read, _selected, tiff_metadata

    recipe = validate_recipe(recipe)
    files, acquisition_indices = _selected(recipe)
    if (
        isinstance(index, bool)
        or not isinstance(index, (int, np.integer))
        or not 0 <= index < len(files)
    ):
        raise ValueError("ROI projection index is outside the selected acquisition")
    metadata = tiff_metadata(files[index])
    crop, _ = _geometry(recipe, metadata["shape"])
    # The ROI editor can outlive its source folder. Release any TIFF mapping.
    image = _read(files[index], crop, recipe["loading"]["binning"]).copy()
    return {
        "image": image,
        "pixel_size_mm": recipe["geometry"]["pixel_size_mm"],
        "loading": deepcopy(recipe["loading"]),
        "source_file": files[index],
        "index": int(index),
        "acquisition_index": acquisition_indices[index],
        "count": len(files),
        "domain": "raw_counts",
    }


def local_resources(request, *, process_cap=False):
    """Resolve the workflow budget independently of individual kernel limits."""
    from neutron_imaging_tools.resources import resolve_local_resources

    return resolve_local_resources(request, process_cap=process_cap)


def local_memory_summary(request_gib, limits=None):
    from neutron_imaging_tools.resources import detect_local_limits

    if limits is None:
        limits = detect_local_limits()
    gib = 1024**3
    available = limits.get("memory_bytes", limits["memory_gb"] * gib) / gib
    allocation = limits.get("allocation_bytes", available * gib) / gib
    from neutron_imaging_tools import preparation_memory as memory

    if not hasattr(memory, "application_headroom"):
        return (f"Allocation {allocation:.1f} GiB · available now ~{available:.1f} GiB "
                f"· requested cap {request_gib} GiB")
    used = memory.application_resident_bytes()
    remaining = memory.application_headroom(request_gib * gib, limits, used) / gib
    summary = (f"Application ~{used / gib:.1f} GiB used · {remaining:.1f} GiB remaining "
               f"under a {request_gib} GiB budget. Allocation {allocation:.1f} GiB · "
               f"available now ~{available:.1f} GiB.")
    if remaining > available:
        summary += " Using the full budget may cause swapping or memory pressure."
    elif remaining < max(0, min(request_gib, allocation) - used / gib):
        summary += " System or allocation safeguards limit new work."
    return summary


def _local_recipe(recipe):
    return {**recipe, "execution": local_resources(recipe["execution"], process_cap=True)}


def prepare_dataset(recipe, run_dir, progress=None, cancel_event=None, *, ram_source=None):
    effective = {**recipe, "execution": local_resources(recipe["execution"], process_cap=True)}
    return prepare_recipe(effective, run_dir=run_dir, progress=progress, cancel_event=cancel_event,
                          **({"ram_source": ram_source} if ram_source is not None else {}))


def complete_prepared_attenuation(recipe, run_dir, progress=None, cancel_event=None):
    """Add the native checkpoint when attaching an older prepared run."""
    request = _local_recipe(recipe)
    request["geometry"] = {**recipe["geometry"], "correction": "model"}
    request["geometry"].pop("rigid_alignment", None)
    request["geometry"].pop("motion_shift_px", None)
    return attenuation_stage(request, run_dir, progress=progress, cancel_event=cancel_event)


def checkpoint_storage_estimate(recipe, prepared_shape=None):
    """Estimate uncompressed payloads for one preparation, geometry and reconstruction."""
    from neutron_imaging_tools.workflow_runner import _geometry, _selected, tiff_metadata
    from .reconstruction_plan import GIB, deskew_bounds

    recipe = validate_recipe(recipe)
    native_shape = None
    if prepared_shape is None:
        files, _ = _selected(recipe)
        native_shape = tiff_metadata(files[0])["shape"]
        if len(native_shape) != 2:
            raise ValueError("Storage estimation requires 2-D projection TIFFs")
        _, (height, width) = _geometry(recipe, native_shape)
        count = len(files)
    else:
        count, height, width = map(int, prepared_shape)
        paths = recipe["input"]["projection_files"]
        if paths and Path(paths[0]).is_file():
            native_shape = tiff_metadata(paths[0])["shape"]
    plane = height * width * 4
    stack = count * (plane + 8)  # One float64 angle per float32 projection.
    prep = recipe["preparation"]
    preparation = {"Merged white and dark": 2 * plane}
    if prep["outliers"]["enabled"]:
        preparation["Filtered white and dark"] = 2 * plane
    if prep.get("white_alignment"):
        preparation["Aligned white and dark"] = 2 * plane
    preparation["Normalized projections"] = stack
    if prep["normalized_outliers"]["enabled"]:
        preparation["Filtered normalized projections"] = stack
    preparation["Preprocessed projections"] = stack
    preparation["Attenuation projections"] = stack
    prepare_ram = None
    stages_ram = {}
    if native_shape is not None:
        from neutron_imaging_tools.preparation_memory import preparation_working_bytes
        repeats = max(len(recipe["input"][k]) for k in ("white_files", "dark_files"))
        shape = (height, width)
        ref_params = prep.get("reference_params") or {}
        stages_ram["Merge references from TIFF"] = preparation_working_bytes(
            "references", shape, source_shape=native_shape, reference_count=repeats,
            reference_halo=max(2, int(ref_params.get("local_window", 5))),
            reference_calibration=repeats > 1 and prep["reference_method"] == "mad_adaptive")
        stages_ram["Normalize from source TIFF"] = preparation_working_bytes(
            "flat_corrected", shape, source_shape=native_shape)
        if prep["outliers"]["enabled"]:
            stages_ram["Filter raw projection"] = preparation_working_bytes("raw_filter", shape, source_shape=native_shape)
        if prep.get("white_alignment"):
            stages_ram["Align references"] = preparation_working_bytes("white_alignment", shape, source_shape=native_shape)
        if prep.get("dose_roi"):
            stages_ram["Dose from saved transmission"] = preparation_working_bytes(
                "dose_checkpoint", shape, dose_roi=prep["dose_roi"])
        if prep["normalized_outliers"]["enabled"]:
            stages_ram["Transmission outliers"] = preparation_working_bytes("transmission_filter", shape)
        if prep["ring_method"] != "none":
            stages_ram["Stripe removal · one detector row"] = preparation_working_bytes(
                "striped", shape, angle_count=count, stripe_method=prep["ring_method"], stripe_rows=1)
        stages_ram["Final preparation"] = preparation_working_bytes("preprocessed", shape, denoise_method=prep["denoise"])
        stages_ram["Attenuation"] = preparation_working_bytes("attenuation", shape)
        prepare_ram = max(stages_ram.values())
    geo = recipe["geometry"]
    out_h, out_w = height, width
    if geo["correction"] == "resample" and "rigid_alignment" not in geo:
        y0, y1, x0, x1 = deskew_bounds(
            (height, width), geo["roll_deg"], geo["pixel_size_mm"], geo.get("pixel_height_mm", geo["pixel_size_mm"])
        )
        out_h, out_w = y1 - y0, x1 - x0
        if min(out_h, out_w) == 0:
            raise ValueError("No detector area remains after deskewing.")
    reconstruction = {}
    if "rigid_alignment" in geo:
        reconstruction["Rigid-aligned attenuation"] = count * (height * width * 4 + 8)
    if _resamples_projections(recipe):
        reconstruction["Deskewed attenuation projections"] = count * (out_h * out_w * 4 + 8)
    if recipe["reconstruction"]["backend"].lower() == "leap":
        start, stop = recipe["reconstruction"]["z_range"] or (0, out_h)
        if not 0 <= start < stop <= out_h:
            raise ValueError(f"Reconstruction depth must lie within 0:{out_h}")
        volume = (stop - start) * out_w * out_w * 4
        reconstruction.update({"Resume slabs": volume, "Assembled volume": volume})
    output = Path(recipe["output"]["directory"] or ".").expanduser().resolve()
    if output.exists() and not output.is_dir():
        raise ValueError(f"The run directory is a file: {output}")
    existing = next(path for path in (output, *output.parents) if path.exists())
    return {
        "optional_raw_bytes": count * plane if prep["outliers"]["enabled"] else 0,
        "optional_flat_bytes": stack if prep.get("dose_roi") else 0,
        "optional_striped_bytes": stack if prep["ring_method"] != "none" else 0,
        "shape": (count, height, width),
        "preparation": preparation,
        "reconstruction": reconstruction,
        "output_free_bytes": shutil.disk_usage(existing).free,
        "prepare_ram_bytes": prepare_ram,
        "prepare_stage_ram": stages_ram,
        "attenuation_ram_bytes": GIB + 12 * plane,
    }


class DatasetHandle:
    """Lazy views of one committed preparation and its completed descendants."""

    def __init__(self, run_dir, reconstruction_stage=None):
        self.run_dir = Path(run_dir).expanduser().resolve()
        checkpoints = self.run_dir / "checkpoints"
        if not checkpoints.is_dir():
            raise ValueError(f"No tomography checkpoints in {self.run_dir}")
        self.store = StageStore(checkpoints)
        path = self.run_dir / "dataset.json"
        self.summary = json.loads(path.read_text()) if path.exists() else {}
        group = self.store.open_stage("preprocessed")
        shape = tuple(group["projections"].shape)
        if len(shape) != 3 or min(shape) < 1:
            raise ValueError(
                "Prepared projections must have nonempty angle, row and column dimensions"
            )
        if self.summary.get("shape") is not None and tuple(self.summary["shape"]) != shape:
            raise ValueError("Dataset summary shape disagrees with the committed projection arrays")
        self.shape = shape
        self.angles_deg = np.asarray(group["angles_deg"])
        if self.angles_deg.shape != (shape[0],) or not np.isfinite(self.angles_deg).all():
            raise ValueError("Committed angle metadata does not match the projection stack")
        self.recipe = None
        recipe_path = self.run_dir / "prepared-recipe.json"
        if recipe_path.exists():
            from neutron_imaging_tools.workflow import load_recipe

            self.recipe = load_recipe(recipe_path)
        geometry = (self.recipe or {}).get("geometry", {})
        self.pixel_size_mm = float(
            self.summary.get("pixel_size_mm", geometry.get("pixel_size_mm", 0.05))
        )
        self.pixel_height_mm = float(
            self.summary.get("pixel_height_mm", geometry.get("pixel_height_mm", self.pixel_size_mm))
        )
        if (
            not np.isfinite([self.pixel_size_mm, self.pixel_height_mm]).all()
            or min(self.pixel_size_mm, self.pixel_height_mm) <= 0
        ):
            raise ValueError("Loaded detector pitches must be positive and finite")
        self.summary.update(
            shape=list(shape),
            pixel_size_mm=self.pixel_size_mm,
            pixel_height_mm=self.pixel_height_mm,
        )
        from neutron_imaging_tools.checkpoint_retention import read_retention

        retention = read_retention(self.run_dir, self.store, self.recipe)
        self.intermediates_cleared = retention is not None
        self._archived_stages = retention["stages"] if retention else {}
        if self.intermediates_cleared:
            self._load_retained_provenance()
        else:
            self._load_preparation_provenance()
        self.volume = None
        self.reconstruction_stage = None
        self._volume_attenuation_stage = None
        self.volume_metadata = {}
        self.volume_spacing_mm = (self.pixel_height_mm, self.pixel_size_mm, self.pixel_size_mm)
        self.volume_index_origin = (0, 0, 0)
        self.volume_world_origin_mm = None
        self._load_volume(reconstruction_stage)

    def _load_volume(self, requested):
        stages = {stage["name"]: stage for stage in self.store.list_stages()}
        if requested is None:
            selected = max(
                (stage for name, stage in stages.items() if name.startswith("reconstruction-")),
                key=lambda stage: self.store.stage_mtime_ns(stage["name"]),
                default=None,
            )
            if selected is None:
                return
        elif isinstance(requested, str) and is_volume_stage(requested) and requested in stages:
            selected = stages[requested]
        else:
            raise ValueError(f"Unknown reconstructed stage: {requested}")

        current = selected
        derived = []
        visited = set()
        while current["name"].startswith((CROP_STAGE_PREFIX, POSTPROCESS_STAGE_PREFIX)):
            if current["name"] in visited:
                raise ValueError("Cyclic volume checkpoint provenance")
            visited.add(current["name"])
            cropped = current["name"].startswith(CROP_STAGE_PREFIX)
            operation = current["metadata"].get("volume_crop" if cropped else "volume_postprocessing")
            source_name = operation.get("source_stage") if isinstance(operation, dict) else None
            source = stages.get(source_name) if isinstance(source_name, str) else None
            if (
                source is None or not is_volume_stage(source["name"])
                or source["identity"] != current["parent"]
            ):
                raise ValueError("Derived volume does not match its source checkpoint")
            shape = tuple(source["arrays"].get("volume", {}).get("shape", ()))
            workflow = current["metadata"].get("volume_workflow")
            if workflow and current["name"].startswith((WORKING_PREFIX, SAVED_PREFIX)):
                if workflow["source_stage"] != source_name:
                    raise ValueError("Working volume has inconsistent source metadata.")
                for entry in workflow["history"]:
                    if "crop" in entry["steps"]:
                        box = crop_bounds(entry["steps"]["crop"], shape)
                        shape = tuple(stop - start for start, stop in box)
            elif cropped or "crop" in operation.get("steps", {}):
                bounds = crop_bounds(operation["bounds"] if cropped else operation["steps"]["crop"], shape)
                shape = tuple(stop - start for start, stop in bounds)
            group = self.store.open_stage(current["name"], parent=source["name"])
            if group["volume"].shape != shape:
                raise ValueError("Derived volume bounds disagree with its saved volume shape")
            derived.append(group)
            current = source
        attenuation = next(
            (stage for name, stage in stages.items()
             if name.startswith("attenuation-") and stage["identity"] == current["parent"]),
            None,
        )
        if attenuation is None or attenuation["parent"] != self.store.manifest("preprocessed")["identity"]:
            raise ValueError("Reconstructed volume does not descend from this prepared dataset")
        self._volume_attenuation_stage = attenuation["name"]
        self.store.open_stage(self._volume_attenuation_stage, parent="preprocessed")
        reconstructed = self.store.open_stage(current["name"], parent=self._volume_attenuation_stage)
        self.volume = volume_read_array((derived[0] if derived else reconstructed)["volume"])
        if len(self.volume.shape) != 3 or min(self.volume.shape) < 1:
            raise ValueError("Reconstructed volume must have nonempty z,y,x dimensions")

        self.volume_identity = selected["identity"]
        self.reconstruction_stage = selected["name"]
        self.volume_metadata = dict(selected["metadata"])
        fallback_geo = self.volume_metadata.get("geometry", {})
        default_spacing = (
            fallback_geo.get("pixel_height_mm", self.pixel_height_mm),
            fallback_geo.get("pixel_size_mm", self.pixel_size_mm),
            fallback_geo.get("pixel_size_mm", self.pixel_size_mm),
        )
        self.volume_spacing_mm = tuple(self.volume_metadata.get("voxel_spacing_mm", default_spacing))
        zrange = self.volume_metadata.get("reconstruction", {}).get("z_range") or [0, self.volume.shape[0]]
        self.volume_index_origin = tuple(self.volume_metadata.get("index_origin", [zrange[0], 0, 0]))
        self.volume_world_origin_mm = self.volume_metadata.get("world_origin_mm")

    def _load_preparation_provenance(self):
        shape = self.shape
        normalized_metadata = self.store.manifest("normalized")["metadata"]
        self.loading_backend = normalized_metadata.get("reader")
        self.raw_filter_scope = normalized_metadata.get("raw_filter_scope")
        reference_parent = "references"
        if self.raw_filter_scope == RAW_FILTER_SCOPE:
            reference_parent = "references_filtered"
            filtered_references = self.store.open_stage(
                reference_parent, parent="references", verify_data=True
            )
            if any(filtered_references[role].shape != shape[1:] for role in ("white", "dark")):
                raise ValueError(
                    "Filtered reference dimensions disagree with the normalized detector"
                )
        self.white_alignment = normalized_metadata.get("white_alignment")
        aligned_identity = self.store.manifest("normalized")["parent"]
        # Select the committed parent by identity, preserving older checkpoints.
        try:
            aligned_manifest = self.store.manifest("references_aligned")
        except (FileNotFoundError, KeyError, ValueError):
            aligned_manifest = None
        if aligned_manifest and aligned_manifest["identity"] == aligned_identity:
            references = self.store.open_stage("references", verify_data=True)
            if any(references[role].shape != shape[1:] for role in ("white", "dark")):
                raise ValueError("Reference dimensions disagree with the aligned detector")
            aligned = self.store.open_stage(
                "references_aligned", parent=reference_parent, verify_data=True
            )
            if any(aligned[role].shape != shape[1:] for role in ("white", "dark")):
                raise ValueError("Aligned reference dimensions disagree with the normalized detector")
            self.white_alignment = aligned_manifest.get("metadata", {})
            self.summary.setdefault("white_alignment", self.white_alignment)
            reference_parent = "references_aligned"
        normalized = self.store.open_stage("normalized", parent=reference_parent)
        self.bad_pixel_mask = None
        self.bad_pixel_info = dict(normalized.attrs["metadata"].get("bad_pixels", {}))
        # Preserve provenance when inspecting historical checkpoints; new
        # preparation never creates or applies this retired interpolation.
        self.legacy_calibration_repair = bool(self.bad_pixel_info)
        if self.bad_pixel_info:
            mask_name = self.bad_pixel_info["mask_stage"]
            mask_group = self.store.open_stage(mask_name, parent=reference_parent, verify_data=True)
            if (
                self.store.manifest(mask_name)["identity"] != self.bad_pixel_info["mask_identity"]
                or mask_group["invalid"].shape != shape[1:]
            ):
                raise ValueError("Bad-pixel mask does not match the normalized checkpoint")
            self.bad_pixel_mask = mask_group["invalid"]
            self.summary["bad_pixels"] = self.bad_pixel_info
        else:
            self.summary.pop("bad_pixels", None)
        if normalized["projections"].shape != shape or not np.array_equal(
            normalized["angles_deg"][:], self.angles_deg
        ):
            raise ValueError(
                "Normalized and preprocessed projections have inconsistent dimensions or angles"
            )
        preprocessed_parent = self.store.manifest("preprocessed")["parent"]
        if self.store.stage_path("striped").is_dir():
            striped_manifest = self.store.manifest("striped")
            if striped_manifest["identity"] == preprocessed_parent:
                striped = self.store.open_stage("striped")
                if striped["projections"].shape != shape or not np.array_equal(
                    striped["angles_deg"][:], self.angles_deg
                ):
                    raise ValueError("Striped checkpoint dimensions or angles differ from the preparation")
                preprocessed_parent = striped_manifest["parent"]
        normalized_identity = self.store.manifest("normalized")["identity"]
        if preprocessed_parent != normalized_identity:
            filtered = self.store.open_stage("filtered", parent="normalized")
            if (
                self.store.manifest("filtered")["identity"] != preprocessed_parent
                or filtered["projections"].shape != shape
            ):
                raise ValueError("Preprocessed checkpoint has an incompatible filtered parent")
            if not np.array_equal(filtered["angles_deg"][:], self.angles_deg):
                raise ValueError("Filtered projection angles differ from the preparation")

    def _load_retained_provenance(self):
        normalized_manifest = self._archived_stages["normalized"]
        normalized = normalized_manifest["metadata"]
        self.loading_backend = normalized.get("reader")
        self.raw_filter_scope = normalized.get("raw_filter_scope")
        self.white_alignment = normalized.get("white_alignment")
        aligned = self._archived_stages.get("references_aligned")
        if aligned:
            self.white_alignment = aligned["metadata"]
            self.summary.setdefault("white_alignment", self.white_alignment)
        self.bad_pixel_info = dict(normalized.get("bad_pixels", {}))
        self.bad_pixel_mask = None
        self.legacy_calibration_repair = bool(self.bad_pixel_info)
        if self.bad_pixel_info:
            self.bad_pixel_mask = self.store.open_stage(
                self.bad_pixel_info["mask_stage"], parent=normalized_manifest["parent"],
                verify_data=True,
            )["invalid"]
            if (
                self.store.manifest(self.bad_pixel_info["mask_stage"])["identity"]
                != self.bad_pixel_info["mask_identity"]
                or self.bad_pixel_mask.shape != self.shape[1:]
            ):
                raise ValueError("Bad-pixel mask does not match the retained preparation")
            self.summary["bad_pixels"] = self.bad_pixel_info
        self.summary.update(stages=self.store.list_stages(), intermediates_cleared=True)

    def has_stage(self, name):
        """Whether this checkpoint still has its array payload."""
        return name not in self._archived_stages and self.store.stage_path(name).exists()

    def stage(self, name):
        if name in self._archived_stages:
            raise KeyError(f"{name} arrays were cleared after preparation")
        if name == "reconstruction":
            if self.reconstruction_stage is None:
                raise KeyError("No reconstructed volume is available")
            name = self.reconstruction_stage
        elif name == "attenuation":
            if self._volume_attenuation_stage is not None:
                return self.store.open_stage(self._volume_attenuation_stage, parent="preprocessed")
            if self.has_stage(PREPARED_ATTENUATION):
                return self.store.open_stage(PREPARED_ATTENUATION, parent="preprocessed")
            parent = self.store.manifest("preprocessed")["identity"]
            names = [
                stage["name"]
                for stage in self.store.list_stages()
                if stage["name"].startswith("attenuation-") and stage["parent"] == parent
            ]
            if not names:
                raise KeyError(name)
            name = max(
                names,
                key=self.store.stage_mtime_ns,
            )
            return self.store.open_stage(name, parent="preprocessed")
        return self.store.open_stage(name)

    def projection(self, index=0, corrected=True):
        return np.asarray(
            self.stage("preprocessed" if corrected else "normalized")["projections"][index]
        )

    def sinogram(self, row, corrected=True, *, projection_slice=slice(None)):
        return np.asarray(
            self.stage("preprocessed" if corrected else "normalized")["projections"][projection_slice, row, :]
        )


def open_dataset(run_dir, reconstruction_stage=None):
    return DatasetHandle(run_dir, reconstruction_stage=reconstruction_stage)


def crop_reconstruction(handle, bounds, *, progress=None, cancel_event=None):
    stage = save_volume_crop(handle, bounds, progress=progress, cancel_event=cancel_event)
    return open_dataset(handle.run_dir, reconstruction_stage=stage)


def completed_volume_stage(run_dir, frozen_recipe_path):
    """Find this attempt's volume even if another reconstruction finished later."""
    from neutron_imaging_tools.workflow import load_recipe

    recipe = load_recipe(frozen_recipe_path)
    root = Path(run_dir) / "checkpoints"
    if root.is_dir():
        store = StageStore(root)
        for stage in store.list_stages():
            if not stage["name"].startswith("reconstruction-"):
                continue
            metadata = stage["metadata"]
            if all(metadata.get(k) == recipe[k] for k in ("geometry", "reconstruction")):
                return stage["name"]
    raise ValueError("Could not identify the completed volume for the submitted settings")


def estimate_dataset_geometry(run_dir, method, settings, progress=None, cancel_event=None):
    from concurrent.futures import CancelledError
    from neutron_imaging_tools.advanced import _opposite_pairs, estimate_geometry
    from neutron_imaging_tools.preparation_memory import preparation_available_bytes

    handle = open_dataset(run_dir)
    if method == "learned":
        from .learned_center import estimate

        result = estimate(handle, settings, progress, cancel_event)
        _atomic_json(Path(run_dir) / "measured-geometry.json", result)
        if progress:
            progress(1, "Learned center estimate and score curve saved")
        return result
    if method not in ("consensus", "phase", "phase_correlation", "vo", "leap"):
        raise ValueError(f"Unknown geometry estimator {method!r}")
    angles = np.asarray(handle.angles_deg, dtype=float)
    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError("Geometry estimation canceled")
    height, width = handle.shape[1:]

    def check_memory(estimated_bytes):
        if "memory_gb" in settings:
            # An explicit workspace budget includes the current process.
            available = preparation_available_bytes(settings["memory_gb"])
        else:
            # For standalone callers, limit scratch space to 1 GiB and the
            # remaining local/allocation headroom, which already excludes RSS.
            from neutron_imaging_tools.resources import detect_local_limits

            available = min(1024**3, detect_local_limits()["memory_bytes"])
        if estimated_bytes > available:
            unit, scale = ("MiB", 1024**2) if estimated_bytes < 1024**3 else ("GiB", 1024**3)
            raise MemoryError(
                f"Geometry calibration needs about {estimated_bytes / scale:.2f} {unit} of additional "
                f"working RAM with {available / scale:.2f} {unit} available. "
                "Increase binning or allocate more RAM."
            )

    options = {}
    if method == "vo":
        # Vo needs a central sinogram, not the full (angle, row, col) stack.
        # Average attenuation symmetrically about the exact prepared mid-row.
        # Even detectors have a reference row halfway between pixel centers.
        order = np.argsort(angles)
        sorted_angles = np.asarray(angles)[order]
        # Vo consumes one half turn. Drop a redundant 180-degree endpoint
        # and allow a complete acquisition to supply its first half turn.
        if len(order) > 1:
            spacing = np.median(np.diff(sorted_angles))
            order = order[sorted_angles - sorted_angles[0] < 180 - 0.1 * spacing]
        wanted = order.tolist()
        count = (9 if height % 2 else 10) if height > 10 else (1 if height % 2 else 2)
        first = (height - count) // 2
        band = range(first, first + count)
        # TomoPy holds the central sinogram and native FFT buffers for each
        # concurrent shift being evaluated by the Fourier search.
        radius = min(50, max(1, width // 4))
        workers = max(1, min(settings.get("ncore", 1), max(49, 4 * radius + 1)))
        check_memory(4 * len(angles) * width + (40 + 96 * workers) * len(wanted) * width)
        sino = np.zeros((len(wanted), width), np.float32)
        for row in band:
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("Geometry estimation canceled")
            plane = handle.sinogram(row)[wanted]
            if not np.isfinite(plane).all():
                raise ValueError("Vo requires finite central sinograms")
            sino -= np.log(np.maximum(plane, np.finfo(np.float32).tiny))
        data = (sino / count)[:, None, :]
        hint = settings.get("center")
        hint = (width - 1) / 2 if hint is None else float(hint)
        if not 0 <= hint < width:
            raise ValueError("Set a working center inside the detector before a Vo search")
        # Vo fills missing detector support while scanning. On a binned
        # detector its default ±50 px can reach almost the entire detector
        # and produce an artificial Fourier minimum near the edge.
        start = max(0, int(np.ceil(hint - radius)))
        stop = min(width - 1, int(np.floor(hint + radius)))
        options = {"input_domain": "attenuation", "vo_params": {
            "smin": start - width // 2, "smax": stop - width // 2,
            "ncore": settings.get("ncore", 1)}}
    else:
        # Use original angular spacing for the acceptance tolerance. Selecting
        # a sparse subset first would make near-opposites look more precise.
        steps = np.diff(np.unique(angles % 360))
        tolerance = float(np.clip(.51 * np.median(steps), .05, 1.0)) if steps.size else .05
        pairs = _opposite_pairs(angles, tolerance, 5 if method == "leap" else 12)
        if method == "leap":
            from .leap_geometry import estimate

            check_memory(32 * height * width)
            result = estimate(handle, angles, pairs, tolerance, settings, progress, cancel_event)
            _atomic_json(Path(run_dir) / "measured-geometry.json", result)
            return result
        if method in ("phase", "phase_correlation"):
            pairs = [min(pairs, key=lambda pair: pair[2])]
        wanted = sorted({i for a, b, _error in pairs for i in (a, b)})
        # Source stack, finite copy, per-pixel validity and one row-band's
        # support/FFT workspace coexist during opposite-pair estimation.
        check_memory((12 * len(wanted) + 16) * height * width)
        data = np.empty((len(wanted), *handle.shape[1:]), np.float32)
        for position, index in enumerate(wanted):
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("Geometry estimation canceled")
            data[position] = handle.projection(index)
        options["pair_tolerance_deg"] = tolerance
    if progress:
        progress(.1, f"Estimating geometry from {len(wanted)} selected angles")
    summary = handle.summary
    result = estimate_geometry(
        data,
        angles[wanted],
        method="phase_correlation" if method == "phase" else method,
        center_hint=settings.get("center"),
        pixel_width=handle.pixel_size_mm,
        pixel_height=summary.get("pixel_height_mm", handle.pixel_size_mm),
        cancel_event=cancel_event,
        **options,
    )
    if method == "vo":
        if not start < result["center"] < stop:
            raise ValueError(
                f"Vo found a minimum at the edge of the {start}–{stop} px search. "
                "Adjust the working center and repeat the estimate."
            )
        result.update(reference_row=(height - 1) / 2, source_shape=list(handle.shape),
                      sinogram_rows=list(band), search_columns=[start, stop])
    result["selected_projection_indices"] = wanted
    result["pair_projection_indices"] = [
        [wanted[first], wanted[second]] for first, second, _error in result["pairs"]
    ]
    if result.get("roll_deg") is None:
        result["tilt_estimated"] = False
        result["roll_deg"] = settings.get("roll", 0.0)
    _atomic_json(Path(run_dir) / "measured-geometry.json", result)
    if progress:
        progress(1, "Geometry estimate saved")
    return result


def reconstruct_preview(run_dir, recipe, rows, progress=None, cancel_event=None, *, contiguous=False):
    return preview_recipe(
        _local_recipe(recipe), run_dir, rows, progress=progress, cancel_event=cancel_event,
        contiguous=contiguous,
    )


def run_dataset(recipe, run_dir, progress=None, cancel_event=None):
    return run_recipe(_local_recipe(recipe), run_dir=run_dir, progress=progress, cancel_event=cancel_event)


def save_trial(run_dir, name, payload, *, cancel_event=None):
    store = StageStore(Path(run_dir) / "trials")
    metadata = {key: value for key, value in payload.items() if key != "images"}
    path = store.write_stage(
        name, {"slices": np.stack(payload["images"]).astype(np.float32, copy=False)},
        metadata, cancel_event=cancel_event,
    )
    return str(path)


def load_trial(path):
    path = Path(path)
    group = StageStore(path.parent).open_stage(path.name, verify_data=True)
    return {**dict(group.attrs["metadata"]), "images": list(np.asarray(group["slices"]))}
