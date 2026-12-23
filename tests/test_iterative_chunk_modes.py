"""Shared iterative solve settings, memory planning, and volume recipes."""

import pytest
import test_live_workspace as workspace_tests

from neutron_imaging_gui.reconstruction_plan import GIB, plan_reconstruction
from neutron_imaging_gui.tomography_settings import (
    encode_tomography_settings,
    load_tomography_settings,
)


@pytest.fixture
def workspace():
    case = workspace_tests.LiveWorkspaceTests()
    case.setUpClass()
    case.setUp()
    try:
        case.dataset()
        yield case
    finally:
        case.tearDown()
        case.doCleanups()


def test_shared_modes_plan_host_solve_depth_and_gpu_batch_separately():
    kwargs = {
        "depth": 200,
        "slices": 12,
        "padding": 4,
        "method": "RWLS",
        "model_roll": 0,
        "pixel_aspect": 1,
        "ram_bytes": 256 * GIB,
        "vram_bytes": 40 * GIB,
    }

    def plan(mode, **changes):
        return plan_reconstruction((961, 800, 1600), chunk_mode=mode, **(kwargs | changes))

    independent = plan("independent")
    grouped = plan("grouped")
    global_plan = plan("global")
    assert (independent.solve_slices, independent.blocks) == (12, 17)
    assert (grouped.solve_slices, grouped.blocks) == (48, 5)
    assert (global_plan.solve_slices, global_plan.blocks) == (200, 1)
    assert independent.ram_bytes < grouped.ram_bytes < global_plan.ram_bytes
    assert independent.vram_bytes == grouped.vram_bytes == global_plan.vram_bytes
    assert global_plan.ram_bytes == plan("global", slices=2).ram_bytes
    assert global_plan.vram_bytes > plan("global", slices=2).vram_bytes
    assert plan("global", ram_bytes=grouped.ram_bytes).suggested_slices is None
    assert plan("global", method="FBP") == plan("independent", method="FBP")


def test_iterative_mode_controls_recipe_and_workspace_roundtrip(workspace):
    w = workspace.window
    w.target_combo.setCurrentText("Cluster")
    w.set_stage("Run", "Tomography")
    w.backend_combo.setCurrentText("LEAP")
    w.method_combo.setCurrentText("RWLS")
    w.chunk_spin.setValue(4)
    assert w.chunk_mode_combo.currentData() == "independent"
    assert "chunk_mode" not in w._recipe()["reconstruction"]
    assert "6 chunks" in w.chunk_summary.text()

    for method in ("RWLS", "SIRT", "MLTR", "ASDPOCS"):
        w.method_combo.setCurrentText(method)
        assert not w.chunk_mode_combo.isHidden()
    w.chunk_mode_combo.setCurrentText("Grouped")
    assert w._recipe()["reconstruction"]["chunk_mode"] == "grouped"
    assert "2 solves" in w.chunk_summary.text()
    assert "16 ×" in w.chunk_summary.text()
    assert "GPU projector batch" in w.chunk_size_label.text()
    w.chunk_mode_combo.setCurrentText("Global")
    assert w._recipe()["reconstruction"]["chunk_mode"] == "global"
    assert "1 solve" in w.chunk_summary.text()
    assert "24 ×" in w.chunk_summary.text()

    # Portable settings and an actual workspace save preserve the selection.
    settings_path = workspace.root / "settings.json"
    settings_path.write_text(encode_tomography_settings(w._recipe()), encoding="utf-8")
    assert load_tomography_settings(settings_path)["reconstruction"]["chunk_mode"] == "global"
    w.session_path = workspace.root / "global.json"
    assert w.save_workspace()
    w.chunk_mode_combo.setCurrentText("Independent")
    assert "chunk_mode" not in w._recipe()["reconstruction"]
    # Discard the deliberate unsaved edit instead of autosaving it on reopen.
    w.dirty = False
    assert w.open_session_path(w.session_path)
    workspace.wait_for_task()
    assert w.stage == "Run"
    assert w._dataset.shape == (12, 24, 32)
    assert w.chunk_mode_combo.currentData() == "global"
    assert w.chunk_spin.value() == 4
    assert w._recipe()["reconstruction"]["chunk_mode"] == "global"

    w.method_combo.setCurrentText("FBP")
    assert w.chunk_mode_combo.isHidden()
    assert "chunk_mode" not in w._recipe()["reconstruction"]
    assert w.chunk_size_label.text() == "Slices per chunk"


def test_reference_weights_opt_in_and_selection_guard(workspace):
    import numpy as np
    import tifffile

    w = workspace.window
    w.set_stage("Run", "Tomography")
    w.method_combo.setCurrentText("RWLS")
    assert not w.reference_weights.isHidden()
    assert "rwls_noise_ratio" not in w._recipe()["reconstruction"]
    w.reference_weights.click()
    workspace.wait_for_task()
    assert not w.reference_weights.isChecked()
    rng = np.random.default_rng(311)
    for role, offset, sigma in [("dark", 10, 1), ("white", 110, 8)]:
        paths = []
        for i in range(6):
            path = workspace.root / f"noise-{role}-{i}.tif"
            tifffile.imwrite(path, rng.normal(offset, sigma, (48, 64)).astype("f"))
            paths.append(str(path))
        w.session["sources"][role] = paths
    w.reference_weights.click()
    workspace.wait_for_task()
    assert w.reference_weights.isChecked(), w.live_status.text()
    assert 0 < w._recipe()["reconstruction"]["rwls_noise_ratio"] < 0.1
    w.method_combo.setCurrentText("SIRT")
    assert "rwls_noise_ratio" not in w._recipe()["reconstruction"]
    w.method_combo.setCurrentText("RWLS")
    w.session["sources"]["dark"].pop()
    with pytest.raises(ValueError, match="RWLS weights"):
        w._recipe()
    w.reference_weights.click()
    assert "rwls_noise_ratio" not in w._recipe()["reconstruction"]
