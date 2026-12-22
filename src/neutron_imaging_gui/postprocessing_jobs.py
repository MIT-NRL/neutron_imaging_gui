"""Run a frozen sequence of volume operations locally or in a Slurm allocation."""

from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess
import time

from neutron_imaging_tools import execution
from neutron_imaging_tools.resources import resource_environment
from neutron_imaging_tools.workflow import StageStore
from neutron_imaging_tools.workflow_runner import _atomic_json, _cancel, _run_lock

from .live_backend import open_dataset
from .volume_export import save_volume_export
from .working_volume import current_identity, process_working


STEPS = {"crop": "Crop", "filter": "Denoise", "rings": "Ring Removal"}


def run_plan(run_dir, plan, progress, cancel_event=None):
    """Read each input from its exact checkpoint, including on retries."""
    with _run_lock(run_dir):
        _cancel(cancel_event)
        stage = plan["source_stage"]
        handle = open_dataset(run_dir, reconstruction_stage=stage)
        try:
            if handle.store.manifest(stage)["identity"] != plan["source_identity"]:
                raise ValueError("The selected input checkpoint has changed.")
            expected = plan["working_identity"] if "working_identity" in plan else current_identity(handle)
            result = process_working(handle, [plan["steps"]], progress, cancel_event, expected=expected)
            progress(1, "Postprocessed volume ready")
            return result
        finally:
            handle.volume.store.close()


def submit_plan(run_dir, plan, resources, *, mail_user=None):
    """Submit one CPU job, keeping the plan and progress separate for each attempt."""
    root = execution._path(run_dir)
    if "working_identity" not in plan:
        handle = open_dataset(run_dir, reconstruction_stage=plan["source_stage"])
        try:
            plan = {**plan, "working_identity": current_identity(handle)}
        finally:
            handle.volume.store.close()
    options = execution._resources({**resources, "gpus": 0})
    args = ["sbatch", "--parsable", "--job-name=nit-postprocess", "--ntasks=1",
            f"--cpus-per-task={options['cpus']}", f"--mem={options['memory_gb']}G",
            f"--time={options['walltime']}", f"--output={root}/slurm-%j.out",
            f"--error={root}/slurm-%j.err"]
    for key in ("partition", "account"):
        if options[key]:
            args.append(f"--{key}={options[key]}")
    if options.get("exclude_nodes"):
        args.append("--exclude=" + ",".join(options["exclude_nodes"]))
    if mail_user:
        args.extend(["--mail-user=" + execution.validate_slurm_email(mail_user),
                     "--mail-type=BEGIN,END,FAIL"])
    attempt = execution._attempt(root, "postprocess")
    recipe = attempt / "plan.json"
    _atomic_json(recipe, plan)
    script = attempt / "job.sbatch"
    paths = [Path(__file__).resolve().parents[1], Path(execution.__file__).resolve().parents[1]]
    lines = ["#!/bin/bash", "set -euo pipefail",
             "export PYTHONPATH=" + shlex.quote(":".join(map(str, paths))) + '${PYTHONPATH:+:$PYTHONPATH}']
    lines.extend(f"export {key}={value}" for key, value in resource_environment(options).items())
    lines.append(shlex.join([options["python"], "-m", "neutron_imaging_gui.postprocessing_jobs", str(recipe)]))
    script.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        result = subprocess.run([*args, str(script)], capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip()
                               or f"sbatch exited with status {result.returncode}.")
        job_id = result.stdout.strip().split(";")[0]
        if not job_id.isdecimal():
            raise RuntimeError(f"Unexpected sbatch response: {result.stdout!r}")
    except (OSError, RuntimeError) as exc:
        message = str(exc)
        if mail_user:
            message = message.replace(mail_user, "[email]")
        _atomic_json(attempt / "submission-error.json", {"error": message, "resources": options})
        raise RuntimeError(f"{message} (details in {attempt}/submission-error.json)") from exc
    record = dict(kind="slurm", until="postprocess", run_dir=root, resources=options,
                  job_id=job_id, status="submitted", recipe_path=str(recipe), script_path=str(script),
                  status_path=str(attempt / "status.json"), progress_path=str(attempt / "progress.json"))
    _atomic_json(record["status_path"], record)
    return record


def run_attempt(recipe):
    last = 0

    def progress(fraction, message):
        nonlocal last
        now = time.monotonic()
        if fraction == 1 or now - last >= 0.5:
            _atomic_json(recipe.with_name("progress.json"), dict(fraction=fraction, message=message))
            last = now

    plan = json.loads(recipe.read_text(encoding="utf-8"))
    run_dir = recipe.parents[2]
    result_path = recipe.with_name("result.json")
    export = plan.get("export")
    if export is None:
        stage = run_plan(run_dir, plan, progress)
        _atomic_json(result_path, {"reconstruction_stage": stage})
        return

    with _run_lock(run_dir):
        if result_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if "export_path" in result and Path(result["export_path"]).is_file():
                progress(1, f"Exported postprocessed volume to {result['export_path']}")
                return
        else:
            stage = run_plan(run_dir, plan, lambda fraction, message: progress(0.9 * fraction, message))
            identity = StageStore(run_dir / "checkpoints").manifest(stage)["identity"]
            result = {"reconstruction_stage": stage, "volume_identity": identity}
            _atomic_json(result_path, result)

        result.pop("export_error", None)
        result.pop("export_path", None)
        try:
            progress(0.9, "Exporting postprocessed volume")
            handle = open_dataset(run_dir, reconstruction_stage=result["reconstruction_stage"])
            try:
                if handle.volume_identity != result["volume_identity"]:
                    raise ValueError("The postprocessed checkpoint changed before export.")
                path = save_volume_export(
                    handle, export["destination"], format_name=export["format_name"],
                    compression=export["compression"], overwrite=False,
                    progress=lambda fraction, message: progress(0.9 + 0.1 * fraction, message),
                )
            finally:
                handle.volume.store.close()
        except (OSError, RuntimeError, ValueError) as exc:
            _atomic_json(result_path, {**result, "export_error": str(exc)})
            raise
        _atomic_json(result_path, {**result, "export_path": str(path)})
        progress(1, f"Exported postprocessed volume to {path}")


if __name__ == "__main__":
    import sys

    run_attempt(Path(sys.argv[1]))
