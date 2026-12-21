"""Recover Slurm reconstructions submitted outside the current workspace."""

from datetime import datetime
import json
import os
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
        found.append({
            "name": "Reconstruction", "target": "Cluster", "status": "submitted",
            "record": record, "settings": settings, "progress": 0, "elapsed": 0, "started": started,
            "log": [f"Slurm job {job_id}", f"Frozen recipe: {recipe}", f"Run directory: {root}"],
        })
    return sorted(found, key=lambda job: job["started"])
