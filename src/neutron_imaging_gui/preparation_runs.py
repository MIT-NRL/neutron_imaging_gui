"""Select a tomography preparation branch from its frozen input and preprocessing settings."""

import hashlib
import json
import os
from contextlib import contextmanager
from itertools import chain
from pathlib import Path
from subprocess import SubprocessError
from tempfile import NamedTemporaryFile


def _settings(recipe):
    from neutron_imaging_tools.workflow import preparation_settings

    return preparation_settings(recipe)


def _recorded_settings(directory):
    for name in ("prepared-recipe.json", "preparation-request.json"):
        record = directory / name
        if record.is_file():
            return _settings(json.loads(record.read_text(encoding="utf-8")))
    return None


def _matches(directory, recipe, settings, reserve):
    recorded = _recorded_settings(directory)
    if recorded is not None:
        return recorded == settings
    if not reserve:
        return True
    # Publish the first request atomically. Two workspaces can choose the same
    # empty output directory before either worker has completed a checkpoint.
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, mode="w", encoding="utf-8") as request:
        frozen = {**recipe, "output": {**recipe["output"], "directory": str(directory)}}
        json.dump(frozen, request, indent=2, allow_nan=False)
        request.flush()
        try:
            os.link(request.name, directory / "preparation-request.json")
        except FileExistsError:
            return _recorded_settings(directory) == settings
    return True


def preparation_directory(recipe, *, reserve=False):
    """Reuse the original run or a matching variant, including interrupted GUI runs."""
    requested = Path(recipe["output"]["directory"]).expanduser().resolve()
    root = requested
    if (
        requested.parent.name == "variants"
        and len(requested.name) == 16
        and all(char in "0123456789abcdef" for char in requested.name)
        and _recorded_settings(requested.parent.parent) is not None
    ):
        root = requested.parent.parent
    settings = _settings(recipe)
    if _matches(root, recipe, settings, reserve):
        return root
    identity = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    branch = root / "variants" / identity
    if not branch.exists():
        # An older writer hashed the literal settings, including an omitted
        # shared threshold mode. Reuse a compatible committed or reserved run.
        for candidate in sorted((root / "variants").glob("[0-9a-f]" * 16)):
            if _recorded_settings(candidate) == settings:
                return candidate
    if not _matches(branch, recipe, settings, reserve):
        raise ValueError(
            f"Existing preparation settings differ at {branch}. Choose another run directory."
        )
    return branch


def _stage_keys():
    reference = {"reference_method", "reference_params"}
    flat = reference | {"outliers", "white_alignment"}
    normal = flat | {"dose_roi"}
    stripe_input = normal | {"normalized_outliers"}
    striped = stripe_input | {"ring", "ring_method"}
    return {
        "references": reference,
        "references_filtered": reference | {"outliers"},
        "references_aligned": flat,
        "raw_filtered": {"outliers"},
        "flat_corrected": flat,
        "normalized": normal,
        "filtered": stripe_input,
        "striped": striped,
        "preprocessed": striped | {"denoise", "denoise_params"},
    }


def matches_stage(previous, recipe, stage):
    saved, wanted = _settings(previous), _settings(recipe)
    return (all(saved[k] == wanted[k] for k in ("input", "loading"))
            and all(saved["preparation"].get(k) == wanted["preparation"].get(k)
                    for k in _stage_keys()[stage]))


def compatible_preparation_branch(recipe, priorities, preferred=()):
    """Find the best completed input for a preview, including prior recipe variants.

    This is a lightweight navigation lookup. The scientific reader checks source
    provenance and stage identity before it uses the selected arrays.
    """
    root_or_variant = preparation_directory(recipe)
    root = (
        root_or_variant.parent.parent
        if root_or_variant.parent.name == "variants"
        else root_or_variant
    )
    keys = _stage_keys()
    wanted = _settings(recipe)
    best = root_or_variant, set()
    best_score = (False,) * len(priorities)
    visited = set()

    for directory in chain(
        (root_or_variant,),
        (Path(p) for p in preferred if p),
        (root,),
        sorted((root / "variants").glob("[0-9a-f]" * 16)),
    ):
        if directory in visited:
            continue
        visited.add(directory)
        checkpoints = directory / "checkpoints"
        if not checkpoints.is_dir():
            continue
        saved = _recorded_settings(directory)
        if not saved or any(saved[k] != wanted[k] for k in ("input", "loading")):
            continue
        completed = {
            name
            for name, options in keys.items()
            if (checkpoints / name / "complete.json").is_file()
            and all(saved["preparation"].get(k) == wanted["preparation"].get(k) for k in options)
        }
        # In a legacy dose-off run, normalized is already pre-dose transmission.
        flat_alias = (
            saved["preparation"].get("dose_roi") is None
            and (checkpoints / "normalized" / "complete.json").is_file()
            and all(saved["preparation"].get(k) == wanted["preparation"].get(k) for k in keys["flat_corrected"])
        )
        if flat_alias:
            completed.add("normalized (pre-dose)")
        score = tuple(
            stage in completed or (stage == "flat_corrected" and flat_alias) for stage in priorities
        )
        if score > best_score:
            best, best_score = (directory, completed), score
            if all(score):
                break
    return best


def has_saved_preparation(run_dir):
    """Check for a candidate result without reading projections or source TIFFs."""
    run_dir = Path(run_dir)
    return all(
        (run_dir / name).is_file()
        for name in (
            "prepared-recipe.json",
            "dataset.json",
            "checkpoints/preprocessed/complete.json",
        )
    )


@contextmanager
def preparation_action_lock(run_dir):
    """Prevent two workspaces from launching the same preparation branch together."""
    from neutron_imaging_tools.locking import lock_writer

    with (Path(run_dir) / ".prepare-action.lock").open("a+") as lock:
        try:
            lock_writer(lock)
        except BlockingIOError as exc:
            raise RuntimeError(
                "This preparation is already being checked or launched in another workspace."
            ) from exc
        yield


def validate_saved_preparation(handle, recipe, *, progress=None, cancel_event=None):
    """Verify saved result integrity and, unless retained, original source bytes."""
    from neutron_imaging_tools.workflow import RAW_FILTER_SCOPE, TIFF_READER, source_identity
    from neutron_imaging_tools.workflow_runner import _selected

    if (
        _settings(recipe) != _settings(handle.recipe)
        or handle.loading_backend != TIFF_READER
        or handle.legacy_calibration_repair
        or (
            recipe["preparation"]["outliers"]["enabled"]
            and handle.raw_filter_scope != RAW_FILTER_SCOPE
        )
    ):
        raise ValueError(
            "Saved preparation is incompatible with current processing. Choose a new output folder."
        )
    if progress:
        progress(0, "Verifying saved preparation")
    handle.store.open_stage("preprocessed", verify_data=True)
    if handle.intermediates_cleared:
        return  # This workflow explicitly chose the immutable prepared snapshot.
    expected = handle.store.manifest("normalized")["metadata"].get("sources")
    projections, _ = _selected(recipe)
    files = projections + recipe["input"]["white_files"] + recipe["input"]["dark_files"]
    if progress:
        progress(0.5, "Verifying original TIFFs against the saved preparation")
    if not expected or source_identity(files, cancel_event=cancel_event)["files"] != expected:
        raise ValueError(
            "Original TIFFs differ from the saved preparation. Choose a new output folder."
        )


def active_preparation_attempt(run_dir, jobs, is_terminal):
    """Find an active matching job from this project or another workspace."""
    from neutron_imaging_tools import execution

    run_dir = Path(run_dir)
    known = {
        job.get("record", {}).get("job_id"): job
        for job in jobs
        if job.get("stage") == "prepare" and job.get("record", {}).get("run_dir") == str(run_dir)
    }
    active = next((job["record"] for job in known.values() if not is_terminal(job["status"])), None)
    if active is not None:
        return active
    for path in sorted(run_dir.glob("attempts/slurm-*/status.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        job_id = record.get("job_id")
        if record.get("until") != "prepare" or record.get("run_dir") != str(run_dir):
            continue
        status = record.get("status", "")
        if is_terminal(status) or status == "dry_run" or job_id in known:
            continue
        if not job_id:
            # A caller interrupted inside sbatch has no verified scheduler receipt.
            # An ordinary failed submission records a terminal failure and can retry.
            if status == "submitting":
                return record
            continue
        try:
            status = execution.poll_slurm(job_id).get("state", status)
        except (OSError, SubprocessError):
            pass  # A temporary scheduler outage cannot prove a job is gone.
        if not is_terminal(status):
            return {**record, "status": status}
    return None
