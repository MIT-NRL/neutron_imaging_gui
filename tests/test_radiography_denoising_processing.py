"""Scientific ordering, preserved baselines, and denoising provenance."""
from dataclasses import replace

import numpy as np
import pytest
import tifffile

from neutron_imaging_gui.processing import (
    ReductionConfig, run_reduction, save_reduction_checkpoint, load_reduction_checkpoint,
)
from neutron_imaging_gui.exporting import export_reduction_batch, read_tiff_metadata


def make_config(tmp_path, method="tv"):
    clean = np.full((64, 64), .3, np.float32)
    clean[:, 32:] = .7
    noisy = clean + np.random.default_rng(281).normal(0, .025, clean.shape).astype(np.float32)
    paths = {}
    for name, data in [("white", np.full_like(clean, 100)), ("sample_0000", noisy*100)]:
        path = tmp_path / f"{name}.tif"
        tifffile.imwrite(path, data)
        paths[name] = str(path)
    return ReductionConfig(white_files=(paths["white"],), dark_files=(),
        sample_files=(paths["sample_0000"],), merge_method="mean", gamma_filter=False,
        denoise_method=method,
        denoise_params={"sigma":.025} if method != "none" else None), clean


@pytest.mark.parametrize("method", ["tv", "wavelet", "nlm", "bilateral", "bm3d_cpu"])
def test_denoising_preserves_original_and_precedes_attenuation(tmp_path, method):
    config, clean = make_config(tmp_path, method)
    baseline = run_reduction(replace(config, denoise_method="none", denoise_params=None))
    result = run_reduction(config)
    before = baseline.products["sample"]
    product = result.products["sample"]
    np.testing.assert_array_equal(product.transmission, before.transmission)
    assert product.denoised_transmission.shape == clean.shape
    assert np.mean((product.denoised_transmission-clean)**2) < np.mean((product.transmission-clean)**2)
    np.testing.assert_allclose(product.attenuation,
        -np.log(np.maximum(product.denoised_transmission, config.attenuation_clip_min)), rtol=1e-6)
    assert product.denoising_diagnostics["method"] == method
    assert result.source_manifest["processing_order"][-2:] == ["denoise_transmission", "attenuation"]


def test_denoised_checkpoint_and_exports_preserve_both_scientific_products(tmp_path):
    config, _ = make_config(tmp_path)
    result = run_reduction(config)
    path = save_reduction_checkpoint(result, tmp_path / "checkpoint")
    restored = load_reduction_checkpoint(path)
    before, after = result.products["sample"], restored.products["sample"]
    assert restored.config.denoise_method == "tv"
    np.testing.assert_array_equal(after.transmission, before.transmission)
    np.testing.assert_array_equal(after.denoised_transmission, before.denoised_transmission)
    assert after.denoising_diagnostics == before.denoising_diagnostics
    output = tmp_path / "export"
    exported = export_reduction_batch(restored, output,
        categories=["transmission", "denoised_transmission", "denoising_difference", "attenuation"])
    assert len(exported["files"]) == 4
    difference = output / "denoising_difference/sample_denoising_difference.tif"
    np.testing.assert_array_equal(tifffile.imread(difference), after.denoised_transmission-after.transmission)
    metadata = read_tiff_metadata(difference)
    assert metadata["shape"] == list(after.transmission.shape)


def test_none_preserves_old_product_layout_and_invalid_settings_fail_before_loading(tmp_path):
    config, _ = make_config(tmp_path, "none")
    product = run_reduction(config).products["sample"]
    assert product.denoised_transmission is None
    assert product.denoising_diagnostics is None
    with pytest.raises(ValueError, match="Unsupported"):
        replace(config, denoise_method="bm3d_gpu", denoise_params={"imaginary":1}).validate()


@pytest.mark.parametrize("method", ["bm3d_cpu", "nlm"])
def test_denoising_uses_tighter_of_live_and_retained_checks(tmp_path, monkeypatch, method):
    from neutron_imaging_tools import denoising
    from neutron_imaging_gui import processing

    config, image = make_config(tmp_path, method)
    mib = 1024**2
    monkeypatch.setattr(denoising, "denoise_image", lambda *args, **kw: kw)
    monkeypatch.setattr(processing, "_radiography_memory_budget", lambda cfg: 6144 * mib)
    for retained, expected in [(2048, 6144), (4096, 4096), (512, 6144)]:
        params = processing._denoise_transmission(
            image, config, None, stage_budget=8192 * mib, retained=retained * mib)
        assert params["memory_budget_mb"] == expected
        assert params["planned_headroom"]
    with pytest.raises(MemoryError):
        processing._denoise_transmission(image, config, None, stage_budget=mib, retained=mib)
