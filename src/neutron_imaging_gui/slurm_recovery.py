"""Attach a bounded CPU-only Slurm follow-up to a trusted reconstruction submission."""

import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

from .reconstruction_jobs import claim_auto_retry, reconstruction_attempts, retry_resources


def _digest(record):
    return hashlib.sha256(Path(record["recipe_path"]).read_bytes()).hexdigest()


def attach_check(record, mail_user=None):
    """Keep the GPU submission visible even if the optional CPU submission fails."""
    try:
        record["recovery_job_id"] = schedule_check(record, mail_user=mail_user)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        record["recovery_error"] = type(exc).__name__


def schedule_check(record, remaining=2, mail_user=None):
    """Freeze submission details into Slurm's script instead of trusting a later receipt."""
    if not 1 <= remaining <= 2 or not record["job_id"].isdecimal():
        raise ValueError("Expected a numeric Slurm job and one or two retries")
    fields = ("job_id", "run_dir", "recipe_path", "status_path", "resources")
    request = {key: record[key] for key in fields}
    payload = json.dumps([request, _digest(record), remaining, mail_user])
    command = shlex.join([sys.executable, "-m", "neutron_imaging_gui.slurm_recovery", payload])
    source = shlex.quote(str(Path(__file__).resolve().parents[1]))
    script = f'#!/bin/bash\nexport PYTHONPATH={source}"${{PYTHONPATH:+:$PYTHONPATH}}"\n{command}\n'
    result = subprocess.run([
        "sbatch", "--parsable", "--partition=mit_normal", "--time=00:05:00",
        "--cpus-per-task=1", "--mem=2G", "--job-name=nit-recovery",
        "--dependency=afterany:" + record["job_id"],
        "--output=" + str(Path(record["status_path"]).with_name("recovery-%j.log")),
    ], input=script, text=True, capture_output=True, check=True, timeout=30)
    job_id = result.stdout.strip().split(";")[0]
    if not job_id.isdecimal():
        raise ValueError("Unexpected recovery job ID")
    # A reopened run can display the check without modifying the frozen receipt.
    try:
        Path(record["status_path"]).with_name("recovery-job-id").write_text(job_id)
    except OSError:
        print(f"Could not save recovery ID {job_id}", file=sys.stderr)
    return job_id


def recover(record, digest, remaining, mail_user):
    from neutron_imaging_tools import execution

    # Accounting can lag afterany, especially after node loss. Never launch
    # while Slurm still reports a live allocation or a scheduler requeue.
    deadline = time.monotonic() + 180
    while True:
        try:
            state = execution.poll_slurm(record["job_id"])
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"Scheduler query failed while checking recovery: {exc}", flush=True)
        else:
            if state["state"] not in {"UNKNOWN", "RUNNING", "COMPLETING", "CONFIGURING"}:
                break
        if time.monotonic() >= deadline:
            raise RuntimeError("Could not confirm the final Slurm state")
        time.sleep(5)
    reason = state["state"]
    print(record["job_id"], reason, flush=True)
    if reason not in {"NODE_FAIL", "TIMEOUT"} or state["source"] != "sacct":
        return
    if reason == "NODE_FAIL" and not state.get("node_list"):
        raise ValueError("Slurm did not report a failed node")
    attempts = reconstruction_attempts(record["run_dir"], set())
    if not attempts or attempts[-1]["record"]["status_path"] != record["status_path"]:
        print("Attempt missing or superseded")
        return
    if _digest(record) != digest:
        raise ValueError("Frozen recipe changed")
    options = retry_resources({**record, **state}, reason, record["resources"])
    claim_auto_retry(record)
    new = execution.submit_slurm(record["recipe_path"], record["run_dir"], options,
                                 mail_user=mail_user, resume=True)
    print("Resumed as", new["job_id"], flush=True)
    if remaining > 1:
        print("Next check", schedule_check(new, remaining - 1, mail_user))


if __name__ == "__main__":
    recover(*json.loads(sys.argv[1]))
