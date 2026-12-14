"""Run the chosen tomography preparation boundary locally and commit its arrays."""

from .preparation_runs import (
    active_preparation_attempt,
    preparation_action_lock,
    preparation_directory,
)


def process_prepare_stage(recipe, through, *, progress=None, cancel_event=None, jobs=(), is_terminal=None):
    """Reserve the full recipe's branch so later local and Slurm runs can resume."""
    from neutron_imaging_tools.workflow_runner import prepare_recipe

    from .live_backend import local_resources

    run_dir = preparation_directory(recipe, reserve=True)
    request = {
        **recipe,
        "execution": local_resources(recipe["execution"], process_cap=True),
        "output": {**recipe["output"], "directory": str(run_dir)},
    }

    def terminal(status):
        return status.partition(" ")[0].rstrip("+").casefold() in {
            "completed", "complete", "failed", "cancelled", "canceled", "timeout",
            "submission_failed", "launch_failed", "out_of_memory", "node_fail", "preempted",
            "boot_fail", "deadline", "revoked",
        }

    with preparation_action_lock(run_dir):
        if active_preparation_attempt(run_dir, jobs, is_terminal or terminal) is not None:
            raise RuntimeError("Preparation is already queued for this output branch.")
        return prepare_recipe(request, run_dir=run_dir, through=through,
                              progress=progress, cancel_event=cancel_event)
