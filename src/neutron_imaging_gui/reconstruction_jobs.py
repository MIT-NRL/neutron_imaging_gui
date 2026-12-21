"""Recover Slurm reconstructions submitted outside the current workspace."""

from datetime import datetime
import json
import os
import re
from pathlib import Path


def known_attempts(jobs):
    return {
        record.get("status_path")
        for job in jobs
        for record in [job.get("record", {}), *job.get("previous_attempts", [])]
    }


def reconstruction_attempts(run_dir, known):
    """Read only submitted reconstruction receipts belonging to this run."""
    root = Path(run_dir).resolve()
    found = []
    for path in root.glob("attempts/slurm-*/status.json"):
        if str(path) in known:
            continue
        try:
            if path.resolve() != path or (hasattr(os, "getuid") and path.stat().st_uid != os.getuid()):
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(record, dict) or record.get("kind") != "slurm":
                continue
            if record.get("until") != "reconstruct" or record.get("status") != "submitted":
                continue
            job_id = record.get("job_id")
            if not isinstance(job_id, str) or not job_id.isdecimal():
                continue
            if record.get("run_dir") != str(root) or record.get("status_path") != str(path):
                continue
            recipe = path.with_name("recipe.json")
            progress = path.with_name("progress.json")
            if (record.get("recipe_path") != str(recipe) or recipe.resolve() != recipe
                    or record.get("progress_path") != str(progress) or progress.resolve() != progress):
                continue
            settings = json.loads(recipe.read_text(encoding="utf-8"))
            if settings["output"]["directory"] != str(root) or not isinstance(settings["execution"], dict):
                continue
            started = datetime.fromisoformat(record["submitted"]).timestamp()
        except (OSError, ValueError, TypeError, KeyError, OverflowError, RuntimeError):
            continue
        try:
            check_id = path.with_name("recovery-job-id").read_text().strip()
            if check_id.isdecimal():
                record["recovery_job_id"] = check_id
        except (OSError, UnicodeError):
            pass
        found.append({
            "name": "Reconstruction", "target": "Cluster", "status": "submitted",
            "record": record, "settings": settings, "progress": 0, "elapsed": 0, "started": started,
            "log": [f"Slurm job {job_id}", f"Frozen recipe: {recipe}", f"Run directory: {root}"],
        })
    return sorted(found, key=lambda job: job["started"])


def walltime_seconds(value):
    """Parse the workflow's Slurm walltime format, including partially edited input."""
    if not re.fullmatch(r"(?:[0-9]{1,5}-)?[0-9]{1,3}:[0-5][0-9]:[0-5][0-9]", value):
        return None
    days, _, clock = value.rpartition("-")
    hours, minutes, seconds = map(int, clock.split(":"))
    return ((int(days or 0) * 24 + hours) * 60 + minutes) * 60 + seconds


def retry_resources(record, status, resources):
    """Adjust scheduler options without changing the reconstruction recipe."""
    options = dict(resources)
    reason = status.upper().split()[0].rstrip("+")
    if record.get("job_id"):
        options["replaces"] = record["job_id"]
    if record.get("excluded_nodes"):
        options["exclude_nodes"] = list(dict.fromkeys(
            [*options.get("exclude_nodes", []), *record["excluded_nodes"]]
        ))
    if reason == "NODE_FAIL" and record.get("node_list"):
        nodes = [*options.get("exclude_nodes", []), *record["node_list"].split(",")]
        options["exclude_nodes"] = list(dict.fromkeys(nodes))
    if reason == "TIMEOUT" and options.get("walltime"):
        duration = walltime_seconds(options["walltime"])
        if duration is None:
            raise ValueError("Invalid Slurm walltime")
        limit = {"mit_preemptable": 48, "mit_normal_gpu": 6}.get(options.get("partition"), 999) * 3600
        hours, rest = divmod(max(duration, min(duration * 2, limit)), 3600)
        if hours <= 999:
            options["walltime"] = f"{hours:02d}:{rest // 60:02d}:{rest % 60:02d}"
    return options


def claim_auto_retry(record):
    """Never issue a second automatic submission after an ambiguous sbatch failure."""
    attempt = Path(record["status_path"]).parent
    try:
        (attempt / "auto-retry.claim").touch(exist_ok=False)
    except FileExistsError as exc:
        raise ValueError("Auto-retry already attempted. Refresh jobs before resuming manually.") from exc
