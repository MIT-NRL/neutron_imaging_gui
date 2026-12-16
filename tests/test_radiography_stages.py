"""Reviewing one step uses the same calibrated products as the full reduction."""

from dataclasses import replace
from threading import Event

import numpy as np
import pytest
import tifffile

from neutron_imaging_gui import radiography_stages as stages
from neutron_imaging_gui.processing import ProcessingCancelled, ReductionConfig, run_reduction


def _write(path, data):
    tifffile.imwrite(path, np.asarray(data, dtype=np.float32))
    return str(path)


def test_stage_science_matches_full_reduction_and_only_requests_its_prefix(tmp_path):
    y, x = np.indices((48, 48), dtype=np.float32)
    signal = 20 + .2 * x + .1 * y
    signal[:8, :8] = 55
    signal[26, 25] = 500
    config = ReductionConfig(
        white_files=(_write(tmp_path / "white.tif", 120 + .3 * x),),
        dark_files=(_write(tmp_path / "dark.tif", 10 + .1 * y),),
        sample_files=tuple(_write(tmp_path / f"specimen_{i:04d}.tif", signal + i) for i in range(2)),
        crop=(2, 46, 3, 45), merge_method="mean", gamma_filter=False,
        raw_filter={"enabled": True, "size": 3, "dif": 50, "backend": "scipy"},
        normalized_filter={"enabled": True, "size": 3, "dif": 0.2, "backend": "scipy"},
        dose_normalization=True, dose_roi=(3, 2, 4, 4), denoise_method="tv",
        denoise_params={"sigma": .035},
    )
    reductions = {
        "normalize": run_reduction(replace(config, dose_normalization=False, normalized_filter=None,
                                           denoise_method="none", denoise_params=None)).products["specimen"],
        "dose": run_reduction(replace(config, normalized_filter=None, denoise_method="none",
                                      denoise_params=None)).products["specimen"],
        "full": run_reduction(config).products["specimen"],
    }
    state = None
    outputs = {}
    for stage in stages.RADIOGRAPHY_STAGES:
        events = []
        result = stages.process_radiography_stage(config, stage, sample="specimen", state=state,
                                                   progress=lambda *event: events.append(event))
        assert events[-1][1] == events[-1][2]
        assert result.after_origin == (2, 3)
        outputs[stage] = result
        state = result.state
    np.testing.assert_array_equal(outputs["crop"].after, signal[2:46, 3:45])
    merged = np.mean(np.stack((signal, signal + 1)), axis=0)
    np.testing.assert_array_equal(outputs["merge"].after, merged[2:46, 3:45])
    np.testing.assert_array_equal(outputs["raw_filter"].after, reductions["full"].combined)
    np.testing.assert_array_equal(outputs["normalize"].after, reductions["normalize"].transmission)
    np.testing.assert_array_equal(outputs["dose"].after, reductions["dose"].transmission)
    np.testing.assert_array_equal(outputs["normalized_filter"].after, reductions["full"].transmission)
    np.testing.assert_array_equal(outputs["denoise"].after, reductions["full"].denoised_transmission)
    np.testing.assert_array_equal(outputs["attenuation"].after, reductions["full"].attenuation)
    assert not any(outputs[key].comparable for key in ("crop", "normalize", "attenuation"))
    assert all(outputs[key].comparable for key in ("merge", "raw_filter", "dose", "normalized_filter", "denoise"))


def test_native_preview_keeps_an_outlier_between_sampled_pixels(tmp_path):
    sample = np.full((12, 1100), 10, np.float32)
    sample[3, 5] = 300
    config = ReductionConfig(
        white_files=(), dark_files=(), sample_files=(_write(tmp_path / "test_0001.tif", sample),),
        merge_method="mean", raw_filter={"enabled": True, "size": 3, "dif": 50, "backend": "scipy"},
    )
    native = stages.process_radiography_stage(config, "raw_filter")
    assert native.before[3, 5] == 300 and native.after[3, 5] == 10
    assert native.outlier_map[3, 5] == 1
    small = stages.process_radiography_stage(config, "raw_filter", state=native.state, downsample=True)
    np.testing.assert_array_equal(small.before, small.after)
    assert small.outlier_map[1, 2] == 1


def test_stage_cache_reuses_upstream_merge_and_notices_rewritten_tiff(tmp_path, monkeypatch):
    sample = np.full((12, 13), 10, np.float32)
    sample[3, 4] = 300
    path = _write(tmp_path / "test_0001.tif", sample)
    config = ReductionConfig(
        white_files=("missing-white.tif",), dark_files=(), sample_files=(path,),
        merge_method="mean", raw_filter={"enabled": True, "size": 3, "dif": 50, "backend": "scipy"},
        dose_normalization=True, denoise_method="unavailable-later-method",
    )
    merged = stages.process_radiography_stage(config, "merge")
    loader = stages._merge_files
    reads = []

    def counted(*args, **kwargs):
        reads.append(args[0])
        return loader(*args, **kwargs)

    monkeypatch.setattr(stages, "_merge_files", counted)
    filtered = stages.process_radiography_stage(config, "raw_filter", state=merged.state)
    retested = stages.process_radiography_stage(
        replace(config, raw_filter={**config.raw_filter, "dif": 1000}),
        "raw_filter", state=filtered.state,
    )
    assert not reads
    assert filtered.input_identity == retested.input_identity
    assert filtered.after[3, 4] == 10
    assert filtered.outlier_map[3, 4] == 1
    assert "Replaced 1 of 156" in filtered.message
    assert retested.after[3, 4] == 300

    _write(tmp_path / "test_0001.tif", sample + 1)
    changed = stages.process_radiography_stage(config, "raw_filter", state=retested.state)
    assert reads == [(path,)]
    assert changed.input_identity != filtered.input_identity
    assert changed.after[3, 4] == 11


def test_reference_and_detector_preview_keep_the_native_grid_and_respect_cancellation(tmp_path):
    data = np.arange(8 * 1100, dtype=np.float32).reshape(8, 1100)
    config = ReductionConfig(
        white_files=(_write(tmp_path / "white.tif", data),),
        dark_files=(), sample_files=("unneeded-sample_0000.tif",),
        merge_method="mean", crop=(1, 7, 4, 1084), gamma_filter=False,
    )
    result = stages.process_radiography_stage(config, "crop", comparison="white")
    assert result.before_shape == (8, 1100) and result.after_shape == (6, 1080)
    assert result.before_origin == (0, 0) and result.after_origin == (1, 4)
    assert result.before_stride == result.after_stride == 1
    np.testing.assert_array_equal(result.before, data)
    np.testing.assert_array_equal(result.after, data[1:7, 4:1084])
    result = stages.process_radiography_stage(config, "crop", comparison="white", downsample=True)
    assert result.before_stride == result.after_stride == 2
    np.testing.assert_array_equal(result.after, data[1:7:2, 4:1084:2])
    cancellation = Event()
    cancellation.set()
    with pytest.raises(ProcessingCancelled):
        stages.process_radiography_stage(config, "merge", comparison="white", cancel_event=cancellation)

@pytest.mark.parametrize("parallel", [False, True])
def test_align_each_group_before_normalization_with_native_detector_spots(tmp_path, parallel):
    from neutron_imaging_gui.processing import RadiographyRoiPreview

    y, x = np.indices((56, 72))
    white = (100 - 40 * np.exp(-((y - 30)**2 + (x - 40)**2) / 10)).astype(np.float32)
    shifts = {"a": (2, -3), "b": (-1, 2)}
    files = tuple(_write(tmp_path / f"{name}_ab123456_{i:04}.tif",
                         np.roll(white, shift, (0, 1)) * (0.45 + i * .1))
                  for name, shift in shifts.items() for i in range(2))
    config = ReductionConfig(
        white_files=(_write(tmp_path / "white.tif", white),), dark_files=(), sample_files=files,
        combine_matching_scans=True, crop=(8, 48, 10, 62), merge_method="mean", gamma_filter=False,
        white_alignment={"points_yx": [[30, 40]], "half": 9, "smooth_sigma": 1., "subpixel": False},
        use_multiprocessing=parallel, process_count=2,
    )
    progress = []
    full = run_reduction(config, progress=lambda *args: progress.append(args))
    assert progress[-1][1] == progress[-1][2]
    assert sum(stage == "alignment" for stage, *_ in progress) == 4
    assert full.source_manifest["processing_order"][2:4] == ["align_white_per_sample", "normalize"]
    roi = RadiographyRoiPreview(config)
    state = None
    for i, (name, shift) in enumerate(shifts.items()):
        product = full.products[name]
        assert product.normalization_diagnostics["white_shift_yx_pixels"] == list(shift)
        np.testing.assert_allclose(product.transmission, .5, atol=1e-6)
        np.testing.assert_allclose(roi.transmission(i)["image"], product.transmission)
        aligned = stages.process_radiography_stage(config, "alignment", sample=name, state=state)
        np.testing.assert_array_equal(aligned.before, full.white)
        np.testing.assert_allclose(aligned.after, 2 * product.combined, atol=2e-5)
        normalized = stages.process_radiography_stage(config, "normalize", sample=name, state=aligned.state)
        np.testing.assert_array_equal(normalized.after, product.transmission)
        state = normalized.state
    with pytest.raises(ValueError, match="outside the detector crop"):
        run_reduction(replace(config, crop=(0, 10, 0, 20)))


def test_all_groups_reuse_and_invalidation(tmp_path, monkeypatch):
    y, x = np.indices((66, 80))
    white = 200 - 50 * np.exp(-((y-24)**2 + (x-20)**2) / 8)
    config = ReductionConfig(
        (_write(tmp_path / "white.tif", white),),
        (_write(tmp_path / "dark.tif", np.full_like(white, 10)),),
        tuple(_write(tmp_path / f"{name}_{i}.tif", np.roll(white, shift, axis=0) / 2 + i)
              for name, shift in (("a", 2), ("b", -3)) for i in range(2)),
        merge_method="mean", gamma_filter=False, crop=(1, 62, 3, 74),
        white_alignment={"points_yx": [[24, 20]], "half": 8, "smooth_sigma": 1., "subpixel": False},
        dose_normalization=True, dose_roi=(5, 4, 6, 6), denoise_method="tv",
        denoise_params={"sigma": .025}, normalized_filter={"enabled": True, "size": 3, "dif": .1},
    )
    expected = run_reduction(config)
    cache = {}
    stages.process_all_groups(config, "merge", cache)
    assert len(cache) == 4
    assert all(isinstance(v.array, np.memmap) for v in cache.values())
    monkeypatch.setattr(stages, "_merge_files", lambda *a, **kw: pytest.fail("repeat merge"))
    for step in stages.RADIOGRAPHY_STAGES[2:]:
        stages.process_all_groups(config, step, cache)
    actual = run_reduction(config, stage_cache=cache)
    for name, product in expected.products.items():
        result = actual.products[name]
        for key in ("combined", "transmission", "denoised_transmission", "attenuation"):
            np.testing.assert_allclose(getattr(result, key), getattr(product, key))
        assert result.dose_scale == product.dose_scale
        assert result.normalization_diagnostics == product.normalization_diagnostics
        assert result.attenuation is cache[name, "sample", "attenuation"].array
    changed = run_reduction(replace(config, normalized_filter=None), stage_cache=cache)
    assert actual.products["a"].combined is changed.products["a"].combined
    assert actual.products["a"].attenuation is not changed.products["a"].attenuation


@pytest.mark.parametrize("method", ["median", "mad", "mad_adaptive"])
def test_tile_merge_matches_full_image(tmp_path, method, monkeypatch):
    import neutron_imaging_gui.processing as processing

    rng = np.random.default_rng(7)
    files = tuple(_write(tmp_path / f"sample_{i}.tif", rng.normal(100, 10, (133, 99)))
                  for i in range(5))
    config = ReductionConfig((), (), files, normalize=False, crop=(7, 131, 2, 93),
                             merge_method=method, gamma_filter=False)
    expected = run_reduction(config).products["sample"].combined
    monkeypatch.setattr(processing, "SMALL_INPUT_BYTES", 1)
    actual = run_reduction(config).products["sample"].combined
    np.testing.assert_allclose(actual, expected, rtol=1e-6)


def test_counts_steps_ignore_unused_references(tmp_path):
    sample = np.arange(100, dtype=np.float32).reshape(10, 10)
    config = ReductionConfig(
        ("missing-white.tif",), ("missing-dark.tif",),
        (_write(tmp_path / "sample.tif", sample),),
        normalize=False, gamma_filter=False, crop=(2, 8, 3, 7),
    )
    cache = {}
    for stage in ("crop", "merge", "raw_filter"):
        stages.process_all_groups(config, stage, cache)
    result = run_reduction(config, stage_cache=cache)
    np.testing.assert_array_equal(result.products["sample"].combined, sample[2:8, 3:7])
    assert result.white is None and result.dark is None


def test_tab_inputs_stop_before_selected_step_and_match_merged_data(tmp_path):
    def frame(name, value):
        return _write(tmp_path / name, np.full((24, 32), value))

    config = ReductionConfig(
        white_files=(frame("white.tif", 100),), dark_files=(),
        sample_files=(frame("part_0000.tif", 20), frame("part_0001.tif", 60)),
        merge_method="mean", gamma_filter=False, dose_normalization=True, dose_roi=(1, 2, 5, 5),
        normalized_filter={"enabled": True, "size": 3, "dif": .2, "backend": "scipy"},
        denoise_method="tv", denoise_params={"sigma": .035},
    )
    cache = {}
    for stage, expected, absent in (
        ("merge", 20, "merge"), ("raw_filter", 40, "raw_filter"), ("normalize", 40, "normalize"),
        ("dose", .4, "dose"), ("normalized_filter", 1., "normalized_filter"),
        ("denoise", 1., "denoise"), ("attenuation", 1., "attenuation"),
    ):
        result = stages.process_radiography_stage(config, stage, input_only=True, cache=cache)
        assert result.input_only
        np.testing.assert_allclose(result.before, expected)
        assert ("part", "sample", absent) not in cache
    product = run_reduction(config, stage_cache=cache).products["part"]
    np.testing.assert_array_equal(product.combined, cache["part", "sample", "merge"].array)
    np.testing.assert_array_equal(product.transmission, cache["part", "sample", "normalized_filter"].array)
