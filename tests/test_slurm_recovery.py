from unittest.mock import Mock

import pytest

from neutron_imaging_gui import slurm_recovery as recovery
from neutron_imaging_tools import execution


def test_normal_partition_timeout_and_old_exclusions():
    result = recovery.retry_resources({"excluded_nodes": ["node2"]}, "TIMEOUT", {
        "walltime": "05:00:00", "partition": "mit_normal_gpu", "exclude_nodes": ["node1"],
    })
    assert result["walltime"] == "06:00:00"
    assert result["exclude_nodes"] == ["node1", "node2"]


@pytest.mark.parametrize("reason", ["TIMEOUT", "NODE_FAIL", "FAILED", "CANCELLED", "COMPLETED"])
def test_dependent_recovery(tmp_path, monkeypatch, reason):
    recipe = tmp_path / "recipe.json"
    recipe.write_text("{}")
    record = dict(recipe_path=str(recipe), run_dir=str(tmp_path), status_path=str(tmp_path / "status.json"),
                  resources={"walltime": "03:00:00"}, job_id="123")
    monkeypatch.setattr(execution, "poll_slurm", Mock(return_value=dict(
        source="sacct", state=reason, node_list="node5")))
    submit = Mock(return_value={"job_id": "456"})
    monkeypatch.setattr(execution, "submit_slurm", submit)
    check = Mock()
    monkeypatch.setattr(recovery, "schedule_check", check)
    attempts = [{"record": record}]
    monkeypatch.setattr(recovery, "reconstruction_attempts", lambda *_: attempts)
    args = record, recovery._digest(record), 2, None
    attempts.append({"record": {"status_path": "later"}})
    recovery.recover(*args)
    submit.assert_not_called()
    attempts.pop()
    recovery.recover(*args)
    if reason in {"TIMEOUT", "NODE_FAIL"}:
        check.assert_called_once_with(submit.return_value, 1, None)
        if reason == "NODE_FAIL":
            assert submit.call_args.args[2]["exclude_nodes"] == ["node5"]
        else:
            assert submit.call_args.args[2]["walltime"] == "06:00:00"
        with pytest.raises(ValueError, match="already attempted"):
            recovery.recover(*args)
        submit.assert_called_once()
    else:
        submit.assert_not_called()


def test_recovery_submission_is_cpu_only_and_failure_keeps_gpu_receipt(tmp_path, monkeypatch):
    import subprocess

    recipe = tmp_path / "recipe.json"
    recipe.write_text("{}")
    record = dict(recipe_path=str(recipe), status_path=str(tmp_path / "status.json"),
                  run_dir=str(tmp_path), job_id="567", resources={})
    runner = Mock(return_value=subprocess.CompletedProcess([], 0, "678;cluster\n", ""))
    monkeypatch.setattr(recovery.subprocess, "run", runner)
    assert recovery.schedule_check(record) == "678"
    assert "--dependency=afterany:567" in runner.call_args.args[0]
    assert "--partition=mit_normal" in runner.call_args.args[0]
    assert "neutron_imaging_gui.slurm_recovery" in runner.call_args.kwargs["input"]
    runner.side_effect = subprocess.CalledProcessError(1, "sbatch")
    recovery.attach_check(record)
    assert record["job_id"] == "567"
    assert record["recovery_error"] == "CalledProcessError"
