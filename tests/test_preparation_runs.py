from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from neutron_imaging_gui.preparation_runs import active_preparation_attempt, has_saved_preparation, preparation_directory


class PreparationDirectoryTests(unittest.TestCase):
    def test_cross_workspace_attempt_discovery_retries_failed_jobs(self):
        with TemporaryDirectory() as folder:
            run = Path(folder)
            attempt = run / "attempts" / "slurm-example"
            attempt.mkdir(parents=True)
            record = {"kind": "slurm", "status": "submitted", "job_id": "123",
                      "run_dir": str(run), "until": "prepare"}
            (attempt / "status.json").write_text(json.dumps(record))
            terminal = lambda state: state.lower() in ("completed", "failed", "submission_failed")
            with patch("neutron_imaging_tools.execution.poll_slurm", return_value={"state": "PENDING"}):
                self.assertEqual(active_preparation_attempt(run, [], terminal)["status"], "PENDING")
            with patch("neutron_imaging_tools.execution.poll_slurm", return_value={"state": "FAILED"}):
                self.assertIsNone(active_preparation_attempt(run, [], terminal))
            with patch("neutron_imaging_tools.execution.poll_slurm", side_effect=OSError("unavailable")):
                self.assertEqual(active_preparation_attempt(run, [], terminal)["job_id"], "123")

    def test_unpublished_stage_is_not_a_saved_preparation(self):
        with TemporaryDirectory() as folder:
            run = Path(folder)
            for name in ("prepared-recipe.json", "dataset.json"):
                (run / name).touch()
            stage = run / "checkpoints" / "preprocessed"
            stage.mkdir(parents=True)
            self.assertFalse(has_saved_preparation(run))
            (stage / "complete.json").touch()
            self.assertTrue(has_saved_preparation(run))

    def test_equivalent_threshold_default_reuses_legacy_variant(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            recipe = {"input": {}, "loading": {}, "preparation": {"outliers": {"enabled": False}},
                      "output": {"directory": folder}}
            preparation_directory(recipe, reserve=True)
            recipe["preparation"]["outliers"]["enabled"] = True
            old = root / "variants" / "aabb001122334455"
            old.mkdir(parents=True)
            (old / "prepared-recipe.json").write_text(json.dumps(recipe))
            recipe["preparation"]["outliers"]["threshold_mode"] = "shared"
            self.assertEqual(preparation_directory(recipe, reserve=True), old)
            recipe["preparation"]["outliers"]["threshold_mode"] = "per_image"
            self.assertNotEqual(preparation_directory(recipe), old)

    def test_concurrent_requests_remain_reusable_after_interruption(self):
        with TemporaryDirectory() as folder:
            root = Path(folder) / "runs"
            first = {
                "input": {"projection_files": ["1.tif", "2.tif"]},
                "loading": {"binning": [1, 1]},
                "preparation": {"ring_method": "none"},
                "output": {"directory": str(root)},
            }
            second = deepcopy(first)
            second["preparation"]["ring_method"] = "sorting"
            self.assertEqual(preparation_directory(first), root)
            self.assertFalse(root.exists())
            with ThreadPoolExecutor(max_workers=2) as pool:
                runs = list(pool.map(lambda r: preparation_directory(r, reserve=True), [first, second]))
            self.assertIn(root, runs)
            self.assertNotEqual(*runs)
            for recipe, run in zip((first, second), runs):
                record = json.loads((run / "preparation-request.json").read_text())
                self.assertEqual(record["output"]["directory"], str(run))
                self.assertEqual(record["preparation"], recipe["preparation"])
            for requested in runs:
                for recipe, expected in zip((first, second), runs):
                    recipe["output"]["directory"] = str(requested)
                    self.assertEqual(preparation_directory(recipe, reserve=True), expected)
            # A user-selected directory outside the prior tree starts its own run.
            next_root = Path(folder) / "new-output"
            first["output"]["directory"] = str(next_root)
            self.assertEqual(preparation_directory(first, reserve=True), next_root)


def test_preview_discovers_compatible_sibling_after_roi_change(tmp_path):
    from copy import deepcopy
    from neutron_imaging_gui.preparation_runs import compatible_preparation_branch
    from neutron_imaging_tools.workflow import default_recipe

    original = default_recipe()
    original["output"]["directory"] = str(tmp_path / "run")
    first = preparation_directory(original, reserve=True)
    ref = first / "checkpoints/references"
    ref.mkdir(parents=True)
    (ref / "complete.json").write_text("{}")
    stage_recipe = deepcopy(original)
    stage_recipe["preparation"]["dose_roi"] = [0, 3, 0, 3]
    branch = preparation_directory(stage_recipe, reserve=True)
    flat = branch / "checkpoints/flat_corrected"
    flat.mkdir(parents=True)
    (flat / "complete.json").write_text("{}")
    edited = deepcopy(stage_recipe)
    edited["preparation"]["dose_roi"] = [1, 4, 1, 4]
    path, saved = compatible_preparation_branch(edited, ["normalized", "flat_corrected", "references"])
    assert path == branch and "flat_corrected" in saved
    edited["preparation"]["reference_method"] = "mean"
    _, incompatible = compatible_preparation_branch(edited, ["flat_corrected"])
    assert not incompatible


def test_existing_dose_off_normalized_checkpoint_is_a_flat_source(tmp_path):
    from neutron_imaging_gui.preparation_runs import compatible_preparation_branch
    from neutron_imaging_tools.workflow import default_recipe

    recipe = default_recipe()
    recipe["output"]["directory"] = str(tmp_path / "run")
    root = preparation_directory(recipe, reserve=True)
    stage = root / "checkpoints/normalized"
    stage.mkdir(parents=True)
    (stage / "complete.json").write_text("{}")
    recipe["preparation"]["dose_roi"] = [0, 1, 0, 2]
    path, saved = compatible_preparation_branch(recipe, ["flat_corrected"])
    assert path == root and "normalized (pre-dose)" in saved
    assert "normalized" not in saved
