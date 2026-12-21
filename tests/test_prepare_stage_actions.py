from copy import deepcopy
from pathlib import Path
import shlex

import numpy as np
import pytest
import tifffile

from neutron_imaging_gui.live_backend import open_dataset
from neutron_imaging_gui.prepare_stage_actions import process_prepare_stage
from neutron_imaging_gui.preparation_storage import keep_final_preparation, preparation_storage
from neutron_imaging_tools import workflow_runner
from neutron_imaging_tools.workflow import StageStore, default_recipe, save_recipe


@pytest.fixture
def recipe(tmp_path):
    result = default_recipe()
    shape = (8, 12)
    for role, value in (("white", 110), ("dark", 10)):
        path = tmp_path / f"{role}.tif"
        tifffile.imwrite(path, np.full(shape, value, dtype=np.uint16))
        result["input"][f"{role}_files"] = [str(path)]
    for i, angle in enumerate((0, 60, 120, 180, 240, 300)):
        path = tmp_path / f"projection-{i}.tif"
        raw = np.full(shape, 60 + i, dtype=np.uint16)
        raw[:, 5] += 12
        tifffile.imwrite(path, raw, description=f"RotationAngle: {angle}")
        result["input"]["projection_files"].append(str(path))
    result["output"]["directory"] = str(tmp_path / "run")
    return result


def test_merge_then_filter_references_without_caching_projections(recipe, monkeypatch):
    recipe["preparation"]["outliers"].update(enabled=True, dif=90, size=3, backend="scipy")
    merged = process_prepare_stage(recipe, "merged")
    assert [stage["name"] for stage in merged["stages"]] == ["references"]

    def unexpected_merge(*args, **kwargs):
        pytest.fail("Filtering references should reuse the merge")

    monkeypatch.setattr(workflow_runner, "_merged_reference_tiles", unexpected_merge)
    filtered = process_prepare_stage(recipe, "references")
    store = StageStore(Path(filtered["run_dir"]) / "checkpoints")
    store.open_stage("references_filtered", parent="references", verify_data=True)
    assert not store.stage_path("raw_filtered").exists()


def test_stop_at_references_reads_no_projection_payloads_or_angles(recipe, monkeypatch):
    def unexpected_angles(*args, **kwargs):
        pytest.fail("Reference merging must not inspect projection angles without alignment")

    hash_sources = workflow_runner.source_identity
    hashed = []

    def references_only(files, **kwargs):
        hashed.extend(files)
        return hash_sources(files, **kwargs)

    monkeypatch.setattr(workflow_runner, "_angles", unexpected_angles)
    monkeypatch.setattr(workflow_runner, "source_identity", references_only)
    result = process_prepare_stage(recipe, "references")
    assert hashed == recipe["input"]["white_files"] + recipe["input"]["dark_files"]
    assert result["completed_stage"] == "references"
    assert [stage["name"] for stage in result["stages"]] == ["references"]
    assert not (Path(result["run_dir"]) / "prepared-recipe.json").exists()


def test_processing_boundaries_resume_and_reopen_both_final_preparation_layouts(recipe, monkeypatch):
    from neutron_imaging_tools import advanced

    recipe["preparation"].update(ring_method="sorting", ring={"size": 3}, denoise="bilateral")
    recipe["preparation"]["normalized_outliers"].update(enabled=True, dif=0.2, backend="scipy")
    for requested in ("normalized", "filtered", "striped"):
        result = process_prepare_stage(recipe, requested)
        assert result["completed_stage"] == requested
        assert "preprocessed" not in {stage["name"] for stage in result["stages"]}
    directory = Path(result["run_dir"])
    store = StageStore(directory / "checkpoints")

    real_preprocessing = advanced.preprocess_projections
    with monkeypatch.context() as patch:
        def fail_if_stripings_are_recomputed(data, settings, **options):
            assert settings["ring_method"] == "none"
            return real_preprocessing(data, settings, **options)

        patch.setattr(advanced, "preprocess_projections", fail_if_stripings_are_recomputed)
        workflow_runner.run_recipe(recipe, run_dir=directory, until="prepare")
    assert store.manifest("preprocessed")["parent"] == store.manifest("striped")["identity"]
    incremental = open_dataset(directory).projection(0)
    merged_dir = directory.parent / "one-pass"
    workflow_runner.run_recipe(recipe, run_dir=merged_dir, until="prepare")
    np.testing.assert_array_equal(incremental, open_dataset(merged_dir).projection(0))
    assert keep_final_preparation(directory)["cleared"]
    np.testing.assert_array_equal(incremental, open_dataset(directory).projection(0))


def test_branch_shares_compatible_upstream_when_denoiser_changes(recipe):
    recipe["preparation"].update(ring_method="sorting", ring={"size": 3})
    first = process_prepare_stage(recipe, "striped")
    changed = deepcopy(recipe)
    changed["preparation"]["denoise"] = "bilateral"
    second = process_prepare_stage(changed, "preprocessed")
    first_root, second_root = Path(first["run_dir"]), Path(second["run_dir"])
    assert first_root != second_root
    for stage in ("normalized", "striped"):
        original = first_root / "checkpoints" / stage / "complete.json"
        reused = second_root / "checkpoints" / stage / "complete.json"
        assert original.samefile(reused)
    usage = preparation_storage(second_root)
    assert usage["intermediate_bytes"] > usage["reclaimable_bytes"]
    assert usage["clearable"] and keep_final_preparation(second_root)["cleared"]
    assert (first_root / "checkpoints" / "striped" / "complete.json").is_file()


def test_scan_cleanup_reclaims_shared_caches_and_preserves_completed_variants(recipe, tmp_path):
    import os
    from neutron_imaging_gui.preparation_storage import keep_final_scan, scan_preparation_storage
    from neutron_imaging_tools.checkpoint_retention import _INTERMEDIATES

    recipe["preparation"].update(ring_method="sorting", ring={"size": 3})
    partial = Path(process_prepare_stage(recipe, "striped")["run_dir"])
    changed = deepcopy(recipe)
    changed["preparation"]["denoise"] = "bilateral"
    complete = Path(process_prepare_stage(changed, "preprocessed")["run_dir"])
    alternate = deepcopy(recipe)
    alternate["preparation"]["denoise"] = "median"
    other = Path(process_prepare_stage(alternate, "preprocessed")["run_dir"])
    outputs = {folder: open_dataset(folder).projection(0).copy() for folder in (complete, other)}
    # Saved trial payloads and an external hard link must survive scan cleanup.
    trial = StageStore(complete / "trials")
    trial.write_stage("trial", {"slices": np.ones((1, 12, 12), np.float32)}, {})
    shared = partial / "checkpoints/striped/complete.json"
    outside = tmp_path / "external-link.json"
    os.link(shared, outside)
    assert shared.samefile(complete / "checkpoints/striped/complete.json")
    branch_report = preparation_storage(complete)
    scan = scan_preparation_storage(complete)["scan"]
    assert set(scan["branches"]) == {str(partial), str(complete), str(other)}
    assert scan["reclaimable_bytes"] > branch_report["reclaimable_bytes"]
    assert scan["intermediate_bytes"] > scan["reclaimable_bytes"] > 0

    # The old current-folder action may already have been used. The scan action
    # still discovers the shared earlier checkpoints in the other folders.
    keep_final_preparation(complete)
    after_branch_clear = scan_preparation_storage(complete)
    assert not after_branch_clear["clearable"]
    assert after_branch_clear["scan"]["clearable"]
    assert set(after_branch_clear["scan"]["branches"]) == {str(partial), str(other)}

    # A different acquisition using the same output tree remains outside the
    # cleanup scope. Its references could still share an inode with this scan.
    unrelated_recipe = deepcopy(recipe)
    unrelated_recipe["input"]["projection_files"] = list(reversed(recipe["input"]["projection_files"]))
    unrelated = Path(process_prepare_stage(unrelated_recipe, "merged")["run_dir"])
    unrelated_reference = unrelated / "checkpoints/references/complete.json"
    assert unrelated_reference.is_file()

    report = keep_final_scan(complete)
    assert not report["scan"]["clearable"]
    assert report["scan"]["intermediate_bytes"] == report["scan"]["reclaimable_bytes"] == 0
    for folder in (partial, complete, other):
        assert not any((folder / "checkpoints" / name).exists() for name in _INTERMEDIATES)
    for folder, expected in outputs.items():
        np.testing.assert_array_equal(open_dataset(folder).projection(0), expected)
        assert (folder / "retained-preparation.json").is_file()
    assert outside.exists() and outside.stat().st_nlink == 1
    assert unrelated_reference.is_file()
    assert trial.open_stage("trial")["slices"].shape == (1, 12, 12)
    # The retained dataset reopens unchanged; the old incomplete recipe can be
    # reprocessed later from the source TIFFs.
    assert not keep_final_scan(complete)["scan"]["clearable"]
    assert process_prepare_stage(recipe, "striped")["run_dir"] == str(partial)
    assert (partial / "checkpoints/striped/complete.json").exists()


def test_moving_a_tiff_between_reference_roles_cannot_reuse_old_merge(recipe, tmp_path):
    reference = tmp_path / "second-white.tif"
    tifffile.imwrite(reference, np.full((8, 12), 90, dtype=np.uint16))
    recipe["input"]["white_files"].append(str(reference))
    recipe["preparation"]["reference_method"] = "mean"
    before = process_prepare_stage(recipe, "references")
    original = StageStore(Path(before["run_dir"]) / "checkpoints").open_stage("references")
    assert original["white"][0, 0] == 100
    assert original["dark"][0, 0] == 10

    # The concatenation of white + dark paths remains identical.
    recipe["input"]["dark_files"].insert(0, recipe["input"]["white_files"].pop())
    changed = process_prepare_stage(recipe, "references")
    updated = StageStore(Path(changed["run_dir"]) / "checkpoints").open_stage("references")
    assert updated["white"][0, 0] == 110
    assert updated["dark"][0, 0] == 50


def test_explicit_raw_and_pre_dose_stacks_feed_later_steps_and_cluster_recipe(recipe, monkeypatch):
    from neutron_imaging_tools import advanced, cli, execution

    first = recipe["input"]["projection_files"][0]
    raw = tifffile.imread(first)
    raw[6, 8] = 600
    tifffile.imwrite(first, raw, description="RotationAngle: 0")
    prep = recipe["preparation"]
    prep.update(dose_roi=[0, 3, 0, 3], ring_method="sorting", ring={"size": 3}, denoise="bilateral")
    prep["outliers"].update(enabled=True, dif=90, size=3, backend="scipy")
    prep["normalized_outliers"].update(enabled=True, dif=0.2, backend="scipy")

    result = process_prepare_stage(recipe, "raw_filtered")
    assert result["completed_stage"] == "raw_filtered"
    assert result["angles_deg"] == []
    run_dir = Path(result["run_dir"])
    store = StageStore(run_dir / "checkpoints")
    raw_stage = store.open_stage("raw_filtered", verify_data=True)
    assert raw_stage["projections"][0, 6, 8] == 60
    assert not store.stage_path("flat_corrected").exists()

    def fail_decode(*args, **kwargs):
        pytest.fail("A staged handoff decoded original TIFF payloads")

    with monkeypatch.context() as patch:
        patch.setattr(workflow_runner, "_read", fail_decode)
        patch.setattr(workflow_runner, "_filter_frame", lambda *args, **kwargs: pytest.fail("Repeated raw filter"))
        assert process_prepare_stage(recipe, "flat_corrected")["completed_stage"] == "flat_corrected"
    flat = store.open_stage("flat_corrected", parent="references_filtered", verify_data=True)
    assert flat["projections"][0, 6, 8] == pytest.approx(0.5)
    assert flat.attrs["metadata"]["raw_filter_checkpoint"] == raw_stage.attrs["identity"]
    assert "dose_roi_median" not in flat.attrs["metadata"]["normalization_diagnostics"][0]

    # Change only the dose ROI and reopen via the saved branch selection.
    changed = deepcopy(recipe)
    changed["preparation"]["dose_roi"] = [0, 3, 5, 6]
    with monkeypatch.context() as patch:
        patch.setattr(workflow_runner, "_read", fail_decode)
        patch.setattr(workflow_runner, "_reference_normalized_frame", lambda *args, **kwargs: pytest.fail("Repeated flat correction"))
        result = process_prepare_stage(changed, "normalized")
        changed_dir = Path(result["run_dir"])
        assert changed_dir != run_dir
        changed_store = StageStore(changed_dir / "checkpoints")
        flat_record = "flat_corrected/complete.json"
        assert (store.root / flat_record).samefile(changed_store.root / flat_record)
        normalized = changed_store.open_stage("normalized", verify_data=True)
        assert normalized.attrs["metadata"]["flat_correction_checkpoint"] == flat.attrs["identity"]
        assert normalized.attrs["metadata"]["normalization_diagnostics"][0]["dose_roi_median"] == pytest.approx(0.62)
        assert normalized["projections"][0, 6, 8] == pytest.approx(0.5 / 0.62)

        for stage, parent in (("filtered", "normalized"), ("striped", "filtered")):
            assert process_prepare_stage(changed, stage)["completed_stage"] == stage
            changed_store.open_stage(stage, parent=parent, verify_data=True)

        # Dry-run Slurm, then run its frozen worker arguments locally in-process.
        request = save_recipe(changed, changed_dir / "cluster-recipe.json")
        submitted = execution.submit_slurm(request, changed_dir, dry_run=True, until="prepare")
        assert submitted["job_id"] is None
        command = shlex.split(Path(submitted["script_path"]).read_text().splitlines()[-1])
        assert command[1:4] == ["-m", "neutron_imaging_tools.cli", "run"]
        preprocess = advanced.preprocess_projections

        def denoise_only(data, settings, **options):
            assert settings["ring_method"] == "none"
            assert settings["denoise_method"] == "bilateral"
            return preprocess(data, settings, **options)

        patch.setattr(advanced, "preprocess_projections", denoise_only)
        assert cli.main(command[3:]) == 0

    final = changed_store.open_stage("preprocessed", parent="striped", verify_data=True)
    prepared = open_dataset(changed_dir).projection(0)
    np.testing.assert_array_equal(prepared, final["projections"][0])
    fused_dir = run_dir.parent / "fused"
    workflow_runner.run_recipe(changed, run_dir=fused_dir, until="prepare")
    fused = StageStore(fused_dir / "checkpoints")
    assert not fused.stage_path("raw_filtered").exists()
    assert not fused.stage_path("flat_corrected").exists()
    np.testing.assert_array_equal(final["projections"][:], fused.open_stage("preprocessed")["projections"][:])
    assert keep_final_preparation(changed_dir)["cleared"]
    np.testing.assert_array_equal(prepared, open_dataset(changed_dir).projection(0))
    assert store.stage_path("raw_filtered").is_dir()
    assert store.stage_path("flat_corrected").is_dir()


def test_enabling_dose_reuses_normalized_transmission_from_undosed_branch(recipe, monkeypatch):
    original = process_prepare_stage(recipe, "normalized")
    root = Path(original["run_dir"])
    original_stage = StageStore(root / "checkpoints").open_stage("normalized")
    recipe["preparation"]["dose_roi"] = [0, 3, 5, 6]
    with monkeypatch.context() as patch:
        def fail_repeat(*args, **kwargs):
            pytest.fail("A compatible undosed checkpoint must supply the transmission")

        patch.setattr(workflow_runner, "_reference_normalized_frame", fail_repeat)
        patch.setattr(workflow_runner, "_read", fail_repeat)
        updated = process_prepare_stage(recipe, "normalized")
    store = StageStore(Path(updated["run_dir"]) / "checkpoints")
    dose = store.open_stage("normalized", verify_data=True)
    assert dose.attrs["metadata"]["undosed_normalization_checkpoint"] == original_stage.attrs["identity"]
    assert not store.stage_path("flat_corrected").exists()
    assert dose["projections"][0, 3, 3] == pytest.approx(0.5 / 0.62)
