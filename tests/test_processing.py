from pathlib import Path
from dataclasses import replace
import threading
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from neutron_imaging_gui.processing import (
    ProcessingCancelled,
    ReductionConfig,
    group_repeated_files,
    load_image,
    load_reduction_checkpoint,
    RadiographyRoiPreview,
    save_latest_reduction,
    save_reduction_checkpoint,
    run_reduction,
)


def _write(path: Path, value):
    tifffile.imwrite(path, np.asarray(value, dtype=np.float32))
    return str(path)


class ProcessingTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.temp_path = Path(self._temp.name)

    def tearDown(self):
        self._temp.cleanup()

    def test_group_repeated_files_keeps_uid_and_removes_exposure_index(self):
        paths = [
            self.temp_path / "sample_ab12cd34_0001.tif",
            self.temp_path / "sample_ab12cd34_0000.tif",
            self.temp_path / "other_0000.tif",
        ]
        groups = group_repeated_files(paths)
        self.assertEqual(list(groups), ["other", "sample_ab12cd34"])
        self.assertEqual(
            [Path(item).name for item in groups["sample_ab12cd34"]],
            ["sample_ab12cd34_0000.tif", "sample_ab12cd34_0001.tif"],
        )

    def test_combine_scans_merges_matching_sample_uids(self):
        paths = [
            self.temp_path / "sample_ab12cd34_0000.tif",
            self.temp_path / "sample_ab12cd34_0001.tif",
            self.temp_path / "sample_12ef5678_0000.tif",
        ]
        separate = group_repeated_files(paths)
        combined = group_repeated_files(paths, combine_scans=True)
        self.assertEqual(list(separate), ["sample_12ef5678", "sample_ab12cd34"])
        self.assertEqual(list(combined), ["sample"])
        self.assertEqual(len(combined["sample"]), 3)

    def test_acquisition_grouping_keeps_sample_labels_and_normalizes_uids(self):
        paths = ["run_1_aBCD1234_0000.tif", "run_1_abcd1234_0001.tif",
                 "run_1_12345678_0001.tif", "run_2_abcd1234_0000.tif"]
        self.assertEqual(list(group_repeated_files(paths)),
                         ["run_1_12345678", "run_1_abcd1234", "run_2_abcd1234"])
        groups = group_repeated_files(paths, combine_scans=True)
        self.assertEqual({k: len(v) for k, v in groups.items()}, {"run_1": 3, "run_2": 1})

    @patch("neutron_imaging_tools.preparation_memory.application_resident_bytes", return_value=0)
    def test_streaming_mean_uses_bounded_memory_and_preserves_sources(self, _empty_baseline):
        files = tuple(_write(self.temp_path / f"sample_{i:04d}.tif",
                             np.full((64, 64), i, np.float32)) for i in range(32))
        config = ReductionConfig(white_files=(), dark_files=(), sample_files=files,
                                 normalize=False, merge_method="mean", gamma_filter=False,
                                 max_memory_mb=1)
        result = run_reduction(config)
        np.testing.assert_array_equal(result.products["sample"].combined, 15.5)
        np.testing.assert_array_equal(load_image(files[0]), 0)
        with self.assertRaises(MemoryError):
            run_reduction(replace(config, merge_method="median"))

    def test_counts_only_merging_filtering_checkpoint_and_export(self):
        from neutron_imaging_gui.exporting import export_reduction_batch

        image = np.full((12, 13), 10, dtype=np.float32)
        image[4, 6] = 500
        paths = tuple(_write(self.temp_path / (name + ".tif"), image + offset)
                      for name, offset in (("first", 0), ("repeat", 2), ("other", 4)))
        config = ReductionConfig(
            white_files=("unused-white.tif",), dark_files=("unused-dark.tif",), sample_files=paths,
            normalize=False, merge_all_samples=True, merge_method="mean", gamma_filter=False,
            raw_filter={"enabled": True, "backend": "scipy", "size": 3, "dif": 100},
            crop=(1, 10, 2, 12),
        )
        updates = []
        result = run_reduction(config, progress=lambda *args: updates.append(args))
        self.assertEqual(updates[-1][1], updates[-1][2])
        self.assertIsNone(result.white)
        self.assertIsNone(result.dark)
        product = result.products["merged_sample"]
        self.assertIsNone(product.transmission)
        self.assertIsNone(product.attenuation)
        expected = np.full((9, 10), 12, dtype=np.float32)
        np.testing.assert_array_equal(product.combined, expected)
        manifest = result.source_manifest
        self.assertEqual(manifest["inputs"]["white"], [])
        self.assertEqual(manifest["inputs"]["dark"], [])
        self.assertIsNone(manifest["processing"]["normalization_formula"])
        self.assertEqual(manifest["processing_order"], ["crop_sample", "merge_sample", "filter_merged_sample"])
        path = save_reduction_checkpoint(result, self.temp_path / "checkpoint")
        restored = load_reduction_checkpoint(path)
        self.assertIsNone(restored.products["merged_sample"].transmission)
        self.assertIsNone(restored.white)
        self.assertIsNone(restored.dark)
        exported = export_reduction_batch(restored, self.temp_path / "out",
                                          categories=["combined", "transmission", "attenuation", "background"])
        self.assertEqual(len(exported["files"]), 1)
        np.testing.assert_array_equal(tifffile.imread(exported["files"][0]), expected)

    def test_reopens_legacy_normalized_checkpoint_without_original_tiffs(self):
        from neutron_imaging_tools.workflow import StageStore

        image = np.full((3, 4), 2, dtype=np.float32)
        metadata = {
            "schema": "neutron-imaging-gui/reduction-v1",
            "config": {"sample_files": ["sample.tif"], "white_files": ["white.tif"], "dark_files": []},
            "products": [{"prefix": "product_0", "name": "sample", "files": ["sample.tif"],
                          "has_attenuation": False, "dose_scale": None}],
            "source_manifest": {"legacy": True},
        }
        StageStore(self.temp_path).write_stage("legacy", {
            "white": image * 2, "dark": np.zeros_like(image), "product_0_combined": image,
            "product_0_transmission": image / 4,
        }, metadata)
        result = load_reduction_checkpoint(self.temp_path / "legacy")
        self.assertTrue(result.config.normalize)
        self.assertFalse(result.dark_correction_applied)
        self.assertEqual(result.source_manifest, {"legacy": True})
        np.testing.assert_array_equal(result.products["sample"].transmission, .5)

    def test_counts_only_independent_groups_parallel(self):
        paths = tuple(_write(self.temp_path / (name + ".tif"), np.full((8, 9), value))
                      for name, value in (("a_1", 10), ("a_2", 12), ("b_1", 50)))
        config = ReductionConfig((), (), paths, normalize=False, gamma_filter=False, merge_method="mean",
                                 use_multiprocessing=True, process_count=2)
        updates = []
        with patch("neutron_imaging_gui.processing._radiography_memory_budget", return_value=4 * 1024**3):
            result = run_reduction(config, progress=lambda *args: updates.append(args))
        self.assertEqual(result.source_manifest["execution"]["actual_process_count"], 2)
        self.assertEqual(updates[-1][1], updates[-1][2])
        self.assertEqual(list(result.products), ["a", "b"])
        np.testing.assert_array_equal(result.products["a"].combined, 11)
        np.testing.assert_array_equal(result.products["b"].combined, 50)
        self.assertIsNone(result.products["b"].transmission)

    def test_basic_transmission_and_attenuation(self):
        shape = (8, 9)
        white = [
            _write(self.temp_path / f"white_{i}.tif", np.full(shape, 110.0))
            for i in range(2)
        ]
        dark = [
            _write(self.temp_path / f"dark_{i}.tif", np.full(shape, 10.0))
            for i in range(2)
        ]
        samples = [
            _write(self.temp_path / f"sample_uid12345_{i:04d}.tif", np.full(shape, 60.0))
            for i in range(2)
        ]
        config = ReductionConfig(
            white_files=tuple(white),
            dark_files=tuple(dark),
            sample_files=tuple(samples),
            merge_method="median",
            gamma_filter=False,
        )
        result = run_reduction(config)
        product = result.products["sample_uid12345"]
        np.testing.assert_allclose(product.transmission, 0.5)
        np.testing.assert_allclose(product.attenuation, -np.log(0.5), rtol=1e-6)
        self.assertIsNotNone(result.processing_started_utc)
        self.assertIsNotNone(result.processing_finished_utc)
        self.assertGreaterEqual(result.processing_elapsed_seconds, 0.0)

    def test_dose_normalization_matches_open_beam_roi(self):
        shape = (6, 6)
        white_image = np.full(shape, 110.0)
        dark_image = np.full(shape, 10.0)
        sample_image = np.full(shape, 60.0)
        sample_image[:2, :2] = 90.0
        config = ReductionConfig(
            white_files=(_write(self.temp_path / "white.tif", white_image),),
            dark_files=(_write(self.temp_path / "dark.tif", dark_image),),
            sample_files=(_write(self.temp_path / "sample_0000.tif", sample_image),),
            merge_method="median",
            gamma_filter=False,
            dose_normalization=True,
            dose_roi=(0, 0, 2, 2),
        )
        product = run_reduction(config).products["sample"]
        self.assertAlmostEqual(product.dose_scale, 0.8)
        np.testing.assert_allclose(product.transmission[:2, :2], 1.0)

    def test_omitted_dark_matches_explicit_zero_in_serial_and_parallel(self):
        shape = (9, 11)
        white = _write(self.temp_path / "white.tif", np.full(shape, 120.0))
        zero = _write(self.temp_path / "dark.tif", np.zeros(shape))
        samples = tuple(
            _write(self.temp_path / f"sample_{index:04d}.tif", np.full(shape, value))
            for index, value in enumerate((59.0, 60.0, 61.0))
        )
        for gamma_filter in (False, True):
            with self.subTest(gamma_filter=gamma_filter):
                config = ReductionConfig(
                    white_files=(white,), dark_files=(), sample_files=samples,
                    gamma_filter=gamma_filter,
                )
                self.assertEqual(config.merge_method, "mad_adaptive")
                acquired = run_reduction(replace(config, dark_files=(zero,)))
                self.assertTrue(acquired.dark_correction_applied)
                for parallel in (False, True):
                    with self.subTest(parallel=parallel):
                        updates = []
                        omitted = run_reduction(
                            replace(config, use_multiprocessing=parallel, process_count=2),
                            progress=lambda *args, updates=updates: updates.append(args),
                        )
                        self.assertFalse(omitted.dark_correction_applied)
                        self.assertEqual(omitted.config.dark_files, ())
                        np.testing.assert_array_equal(omitted.dark, np.zeros(shape))
                        np.testing.assert_allclose(omitted.products["sample"].transmission, 0.5)
                        np.testing.assert_allclose(
                            omitted.products["sample"].attenuation,
                            acquired.products["sample"].attenuation,
                        )
                        self.assertEqual(updates[-1][1], updates[-1][2])
                        self.assertTrue(all(0 <= item[1] <= item[2] for item in updates))
                        self.assertEqual(
                            len([item for item in updates if item[3].startswith("Loaded ")]),
                            4,
                        )
                        self.assertTrue(any("Dark correction omitted" in item[3] for item in updates))

    def test_dose_normalization_without_dark(self):
        shape = (6, 6)
        sample = np.full(shape, 40.0)
        sample[:2, :2] = 80.0
        config = ReductionConfig(
            white_files=(_write(self.temp_path / "white.tif", np.full(shape, 100.0)),),
            dark_files=(),
            sample_files=(_write(self.temp_path / "sample_0000.tif", sample),),
            gamma_filter=False,
            dose_normalization=True,
            dose_roi=(0, 0, 2, 2),
        )
        result = run_reduction(config)
        self.assertAlmostEqual(result.products["sample"].dose_scale, 0.8)
        np.testing.assert_allclose(result.products["sample"].transmission[:2, :2], 1.0)
        np.testing.assert_allclose(result.products["sample"].transmission[2:, 2:], 0.5)

    def test_tomography_accepts_white_only(self):
        from neutron_imaging_gui.tomography import TomographyInput

        path = _write(self.temp_path / "image.tif", np.ones((5, 5)))
        files = TomographyInput(
            mode="files", projection_files=(path,), white_files=(path,), dark_files=(),
        ).resolve_files()
        self.assertEqual(files["dark"], ())

    def test_per_group_dose_rois_are_applied(self):
        shape = (6, 6)
        white = np.full(shape, 110.0)
        dark = np.full(shape, 10.0)
        sample_a = np.full(shape, 60.0)
        sample_b = np.full(shape, 60.0)
        sample_a[:2, :2] = 90.0
        sample_b[-2:, -2:] = 80.0
        config = ReductionConfig(
            white_files=(_write(self.temp_path / "white.tif", white),),
            dark_files=(_write(self.temp_path / "dark.tif", dark),),
            sample_files=(
                _write(self.temp_path / "sample_a_0000.tif", sample_a),
                _write(self.temp_path / "sample_b_0000.tif", sample_b),
            ),
            merge_method="median",
            gamma_filter=False,
            dose_normalization=True,
            dose_roi=(0, 0, 2, 2),
            dose_rois={"sample_a": (0, 0, 2, 2), "sample_b": (4, 4, 2, 2)},
        )
        result = run_reduction(config)
        self.assertAlmostEqual(result.products["sample_a"].dose_scale, 0.8)
        self.assertAlmostEqual(result.products["sample_b"].dose_scale, 0.7)

    def test_cancelled_before_start(self):
        event = threading.Event()
        event.set()
        config = ReductionConfig(
            white_files=("white.tif",),
            dark_files=("dark.tif",),
            sample_files=("sample.tif",),
        )
        with self.assertRaises(ProcessingCancelled):
            run_reduction(config, cancel_event=event)

    def test_progress_counts_loading_and_processing_stages(self):
        shape = (5, 5)
        config = ReductionConfig(
            white_files=(_write(self.temp_path / "white.tif", np.full(shape, 100.0)),),
            dark_files=(_write(self.temp_path / "dark.tif", np.zeros(shape)),),
            sample_files=(_write(self.temp_path / "sample_0000.tif", np.full(shape, 50.0)),),
            merge_method="median",
            gamma_filter=False,
        )
        updates = []
        run_reduction(config, progress=lambda *args: updates.append(args))
        self.assertEqual(updates[-1][0], "done")
        self.assertEqual(updates[-1][1], updates[-1][2])
        messages = [update[3] for update in updates]
        self.assertIn("Loaded white.tif", messages)
        self.assertIn("Merged white field", messages)
        self.assertIn("Transmission ready for sample", messages)

    def test_multiprocessing_matches_serial_and_reports_image_progress(self):
        shape = (12, 13)
        white = tuple(
            _write(self.temp_path / f"white_{i}.tif", np.full(shape, 110.0 + i))
            for i in range(2)
        )
        dark = tuple(
            _write(self.temp_path / f"dark_{i}.tif", np.full(shape, 10.0 + i))
            for i in range(2)
        )
        samples = tuple(
            _write(self.temp_path / f"sample_{name}_{i:04d}.tif", np.full(shape, value + i))
            for name, value in (("a", 60.0), ("b", 35.0))
            for i in range(2)
        )
        base = dict(
            white_files=white,
            dark_files=dark,
            sample_files=samples,
            merge_method="median",
            gamma_filter=False,
        )
        serial = run_reduction(ReductionConfig(**base))
        updates = []
        parallel = run_reduction(
            ReductionConfig(**base, use_multiprocessing=True, process_count=2),
            progress=lambda *args: updates.append(args),
        )
        self.assertEqual(list(parallel.products), ["sample_a", "sample_b"])
        for name in serial.products:
            np.testing.assert_allclose(
                parallel.products[name].attenuation,
                serial.products[name].attenuation,
            )
        self.assertTrue(any("Starting 2 background process" in item[3] for item in updates))
        self.assertTrue(any("Finishing samples with 2 workers" in item[3] for item in updates))
        self.assertEqual(parallel.source_manifest["execution"]["sample_workers"], 2)
        loaded = [item for item in updates if item[3].startswith("Loaded ")]
        self.assertEqual(len(loaded), 8)
        self.assertEqual(updates[-1][1], updates[-1][2])

    def test_singleton_detector_dimensions_survive_tiff_loading(self):
        for shape in ((1, 9), (9, 1), (1, 1)):
            with self.subTest(shape=shape):
                path = _write(self.temp_path / "singleton.tif", np.ones(shape))
                self.assertEqual(load_image(path).shape, shape)

    def test_tiff_page_stack_cannot_be_mistaken_for_rgb_by_width(self):
        path = self.temp_path / "stack.tif"
        tifffile.imwrite(path, np.ones((2, 8, 3), np.float32), photometric="minisblack")
        with self.assertRaisesRegex(ValueError, "2D TIFF"):
            load_image(path)
        rgb = np.full((6, 8, 3), 12, dtype=np.uint8)
        tifffile.imwrite(path, rgb, photometric="rgb")
        np.testing.assert_array_equal(load_image(path), np.full((6, 8), 12))

    def test_rgb_singleton_page_uses_first_three_channels(self):
        path = self.temp_path / "rgba_page.tif"
        rgba = np.empty((1, 4, 6, 4), dtype=np.uint8)
        rgba[...] = [2, 9, 5, 255]
        tifffile.imwrite(path, rgba, photometric="rgb")
        loaded = load_image(path)
        self.assertEqual(loaded.shape, (4, 6))
        self.assertEqual(loaded.dtype, np.float32)
        np.testing.assert_array_equal(loaded, np.full((4, 6), 5))

    def test_invalid_denominators_and_samples_repaired_before_filtering(self):
        white = np.full((9, 11), 100., dtype=np.float32)
        white[1, 1], white[1, 2], white[1, 3], white[1, 4] = 0, -1, np.inf, np.nan
        sample = np.full(white.shape, 50., dtype=np.float32)
        sample[3, 3] = np.inf
        config = ReductionConfig(
            white_files=(_write(self.temp_path / "white.tif", white),), dark_files=(),
            sample_files=(_write(self.temp_path / "sample_0000.tif", sample),),
            gamma_filter=False,
            normalized_filter={"enabled": True, "backend": "scipy", "size": 3, "dif": .1},
        )
        result = run_reduction(config).products["sample"]
        np.testing.assert_array_equal(result.transmission, .5)
        np.testing.assert_allclose(result.attenuation, -np.log(.5))
        self.assertEqual(result.normalization_diagnostics["invalid_reference_pixels"], 4)
        self.assertEqual(result.normalization_diagnostics["repaired_nonfinite_pixels"], 5)
        self.assertEqual(result.transmission[6, 6], .5)

    def test_unsupported_missing_reference_region_fails(self):
        white = np.full((11, 11), 100., dtype=np.float32)
        white[2:9, 2:9] = 0
        config = ReductionConfig(
            white_files=(_write(self.temp_path / "white.tif", white),), dark_files=(),
            sample_files=(_write(self.temp_path / "sample_0000.tif", np.full(white.shape, 50.)),),
            gamma_filter=False,
        )
        with self.assertRaisesRegex(ValueError, "no finite support"):
            run_reduction(config)

    def test_raw_filter_applies_after_mean_merge_to_all_roles(self):
        shape = (9, 11)
        files = {}
        for role, baseline, spike_pixel in (
            ("sample", 60., (3, 3)), ("white", 110., (4, 4)), ("dark", 10., (5, 5)),
        ):
            images = [np.full(shape, baseline, np.float32) for _ in range(2)]
            # The first spike survives after merging (100 < 150); the second
            # is still removed (200 > 150). Filtering exposures would remove both.
            images[0][spike_pixel] += 200
            images[0][6, 6] += 400
            files[role] = tuple(_write(self.temp_path / f"{role}_{i:04d}.tif", image)
                                for i, image in enumerate(images))
        base = ReductionConfig(
            white_files=files["white"], dark_files=files["dark"], sample_files=files["sample"],
            merge_method="mean", gamma_filter=False,
        )
        raw = {"enabled": True, "backend": "scipy", "size": 3, "dif": 150.}
        normalized = {"enabled": True, "backend": "scipy", "size": 3, "dif": .5}
        for parallel in (False, True):
            with self.subTest(parallel=parallel):
                updates = []
                result = run_reduction(replace(base, raw_filter=raw,
                    use_multiprocessing=parallel, process_count=2),
                    progress=lambda *args: updates.append(args))
                product = result.products["sample"]
                self.assertEqual(result.source_manifest["processing_order"], [
                    "merge_sample_white_dark", "filter_merged_sample_white_dark",
                    "normalize", "attenuation",
                ])
                self.assertEqual(product.combined[3, 3], 160.)
                self.assertEqual(result.white[4, 4], 210.)
                self.assertEqual(result.dark[5, 5], 110.)
                self.assertEqual(product.combined[6, 6], 60.)
                self.assertEqual(result.white[6, 6], 110.)
                self.assertEqual(result.dark[6, 6], 10.)
                self.assertEqual(product.transmission[3, 3], 1.5)
                self.assertEqual(product.transmission[4, 4], .25)
                self.assertEqual(product.transmission[6, 6], .5)
                self.assertEqual(updates[-1][1], updates[-1][2])
                filtered = run_reduction(replace(base, raw_filter=raw,
                    normalized_filter=normalized,
                    use_multiprocessing=parallel, process_count=2)).products["sample"]
                self.assertEqual(filtered.combined[3, 3], 160.)
                self.assertEqual(filtered.transmission[3, 3], .5)
                self.assertAlmostEqual(filtered.attenuation[3, 3], -np.log(.5), places=6)

    def test_per_group_only_rois_and_paired_finite_dose_pixels(self):
        white = np.full((6, 6), 110., dtype=np.float32)
        sample = np.full((6, 6), 50., dtype=np.float32)
        white[:2, :2] = [[110, 210], [np.nan, 0]]
        sample[:2, :2] = [[60, 110], [999, 999]]
        dark = np.full((6, 6), 10., dtype=np.float32)
        config = ReductionConfig(
            white_files=(_write(self.temp_path / "white.tif", white),),
            dark_files=(_write(self.temp_path / "dark.tif", dark),),
            sample_files=(_write(self.temp_path / "sample_0000.tif", sample),),
            gamma_filter=False, dose_normalization=True, dose_statistic="mean",
            dose_rois={"sample": (0, 0, 2, 2)},
        )
        result = run_reduction(config).products["sample"]
        self.assertEqual(result.dose_scale, .5)
        np.testing.assert_allclose(result.transmission[0, :2], 1.)
        with self.assertRaisesRegex(ValueError, "every sample group"):
            replace(config, dose_rois={"other": (0, 0, 2, 2)}).validate()

    def test_reference_merge_parameters_control_matched_sample_preparation(self):
        shape = (9, 11)
        config = ReductionConfig(
            white_files=(_write(self.temp_path / "white.tif", np.full(shape, 500.)),),
            dark_files=(), sample_files=tuple(
                _write(self.temp_path / f"sample_{i:04d}.tif", np.full(shape, value))
                for i, value in enumerate((50, 100, 450))),
            gamma_filter=False, merge_method="mad", reference_params={"clip_sigma": .1},
        )
        strict = run_reduction(config).products["sample"]
        permissive = run_reduction(replace(config, reference_params={"clip_sigma": 100.},
            use_multiprocessing=True, process_count=2)).products["sample"]
        np.testing.assert_allclose(strict.combined, 100.)
        np.testing.assert_allclose(permissive.combined, 200.)
        with self.assertRaisesRegex(ValueError, "merge parameter"):
            replace(config, reference_params={"local_window": 2}).validate()

    def test_small_interactive_rerun_checks_sources_and_avoids_spawn(self):
        from neutron_imaging_gui.processing import replay_reduction

        shape = (12, 20)
        config = ReductionConfig(
            white_files=(_write(self.temp_path / "white.tif", np.full(shape, 100)),),
            dark_files=(), sample_files=(_write(self.temp_path / "sample.tif", np.full(shape, 35)),),
            crop=(1, 9, 2, 12), gamma_filter=False, use_multiprocessing=True, process_count=3,
        )
        with patch("neutron_imaging_gui.processing._run_reduction_parallel") as parallel:
            result = run_reduction(config, interactive=True)
            parallel.assert_not_called()
        self.assertEqual(result.source_manifest["execution"]["actual_process_count"], 1)
        restored = replay_reduction(result.replay)
        np.testing.assert_array_equal(restored.products["sample"].transmission,
                                      result.products["sample"].transmission)
        with patch("neutron_imaging_gui.processing.SMALL_INPUT_BYTES", 512):
            large = run_reduction(replace(config, use_multiprocessing=False), interactive=True)
            self.assertIsNone(large.replay)
        _write(self.temp_path / "white.tif", np.full(shape, 120))
        with patch("neutron_imaging_gui.processing.load_image") as decode:
            with self.assertRaisesRegex(ValueError, "Source TIFFs changed"):
                replay_reduction(result.replay)
            decode.assert_not_called()

    def test_mid_run_cancellation_serial_and_parallel(self):
        shape = (9, 11)
        config = ReductionConfig(
            white_files=(_write(self.temp_path / "white.tif", np.full(shape, 100.)),),
            dark_files=(), sample_files=tuple(
                _write(self.temp_path / f"sample_{i:04d}.tif", np.full(shape, 50.))
                for i in range(4)), gamma_filter=False,
        )
        for parallel in (False, True):
            event = threading.Event()
            updates = []
            def progress(*args):
                updates.append(args)
                if args[3].startswith("Loaded "):
                    event.set()
            with self.subTest(parallel=parallel), self.assertRaises(ProcessingCancelled):
                run_reduction(replace(config, use_multiprocessing=parallel, process_count=2),
                              cancel_event=event, progress=progress)
            self.assertFalse(any(update[0] == "done" for update in updates))

    def test_zarr_checkpoint_restores_exact_products_and_frozen_source_metadata(self):
        from neutron_imaging_gui.exporting import build_export_manifest

        shape = (5, 6)
        config = ReductionConfig(
            white_files=(_write(self.temp_path / "white.tif", np.full(shape, 100.)),),
            dark_files=(), sample_files=(_write(self.temp_path / "sample_0000.tif", np.full(shape, 50.)),),
            gamma_filter=False, raw_filter={"enabled": False}, reference_params={},
        )
        white = np.full(shape, 100., dtype=np.float32)
        white[2, 2] = 0
        _write(Path(config.white_files[0]), white)
        original = run_reduction(config)
        diagnostics = original.products["sample"].normalization_diagnostics
        self.assertEqual(diagnostics["repaired_nonfinite_pixels"], 1)
        self.assertEqual(diagnostics["frames"][0]["repaired_positions"], [[2, 2]])
        self.assertEqual(original.source_manifest["products"]["sample"]["normalization_diagnostics"], diagnostics)
        self.assertEqual(original.source_manifest["processing"]["normalization_policy"]["repair_size"], 5)
        # Include exact special-value bit patterns in the scientific cache.
        original.products["sample"].transmission[0, :3] = [np.nan, -0., np.inf]
        path = save_reduction_checkpoint(original, self.temp_path / "cached.zarr")
        for source in (*config.white_files, *config.sample_files):
            Path(source).unlink()
        restored = load_reduction_checkpoint(path)
        self.assertEqual(restored.products["sample"].normalization_diagnostics, diagnostics)
        self.assertEqual(restored.config, original.config)
        self.assertEqual(restored.processing_elapsed_seconds, original.processing_elapsed_seconds)
        self.assertEqual(restored.products["sample"].transmission.tobytes(),
                         original.products["sample"].transmission.tobytes())
        self.assertEqual(build_export_manifest(restored), original.source_manifest)
        self.assertFalse(restored.dark_correction_applied)
        with self.assertRaises(FileExistsError):
            save_reduction_checkpoint(restored, path)
        cancelled = threading.Event()
        cancelled.set()
        aborted_path = self.temp_path / "aborted.zarr"
        with self.assertRaises(ProcessingCancelled):
            save_reduction_checkpoint(restored, aborted_path, cancel_event=cancelled)
        self.assertFalse(aborted_path.exists())

    def test_memory_guard_rejects_before_pixel_decode_or_process_launch(self):
        config = ReductionConfig(
            white_files=(_write(self.temp_path / "white.tif", np.full((8, 9), 100.)),),
            dark_files=(), sample_files=(_write(self.temp_path / "sample_0000.tif", np.full((8, 9), 50.)),),
            use_multiprocessing=True, process_count=4, max_memory_mb=.001,
        )
        with patch("neutron_imaging_gui.processing.load_image") as decode, \
             patch("neutron_imaging_gui.processing.concurrent.futures.ProcessPoolExecutor") as pool:
            with self.assertRaisesRegex(MemoryError, "smaller batches"):
                run_reduction(config)
            with self.assertRaisesRegex(MemoryError, "smaller batches"):
                RadiographyRoiPreview(config)
            decode.assert_not_called()
            pool.assert_not_called()

    def test_latest_reduction_replaces_result_and_recovers_failed_swap(self):
        sample = self.temp_path / "sample.tif"
        config = ReductionConfig(white_files=(), dark_files=(), normalize=False,
                                 sample_files=(_write(sample, np.full((5, 6), 10)),))
        root = self.temp_path / "reductions"
        first = run_reduction(config)
        latest = Path(save_latest_reduction(first, root))
        legacy = Path(save_reduction_checkpoint(first, root / ("a" * 32)))
        _write(sample, np.full((5, 6), 20))
        second = run_reduction(config)
        rename = Path.rename

        def fail_to_publish(path, target):
            if path.parent.name.startswith(".pending-"):
                raise OSError("Cannot publish checkpoint")
            return rename(path, target)

        with patch.object(Path, "rename", fail_to_publish):
            with self.assertRaisesRegex(OSError, "Cannot publish checkpoint"):
                save_latest_reduction(second, root)
        np.testing.assert_array_equal(load_reduction_checkpoint(latest).products["sample"].combined, 10)
        latest.rename(root / ".previous")
        np.testing.assert_array_equal(load_reduction_checkpoint(latest).products["sample"].combined, 10)
        self.assertEqual(Path(save_latest_reduction(second, root)), latest)
        sample.unlink()
        np.testing.assert_array_equal(load_reduction_checkpoint(latest).products["sample"].combined, 20)
        np.testing.assert_array_equal(load_reduction_checkpoint(legacy).products["sample"].combined, 10)
        self.assertEqual({path.name for path in root.iterdir() if path.is_dir()},
                         {"latest", legacy.name})

    def test_memory_guard_accounts_for_retained_products_across_all_groups(self):
        config = ReductionConfig(
            white_files=(_write(self.temp_path / "white.tif", np.full((2, 2), 100.)),),
            dark_files=(), sample_files=tuple(
                _write(self.temp_path / f"sample_{name}_0000.tif", np.full((2, 2), 50.))
                for name in range(20)), gamma_filter=False,
        )
        with patch("neutron_imaging_gui.processing._radiography_memory_budget", return_value=1200), \
             patch("neutron_imaging_gui.processing.load_image") as decode:
            with self.assertRaises(MemoryError):
                run_reduction(config)
            decode.assert_not_called()

    def test_memory_guard_reduces_workers_when_serial_fits_and_records_actual_count(self):
        config = ReductionConfig(
            white_files=(_write(self.temp_path / "white.tif", np.full((8, 9), 100.)),),
            dark_files=(), sample_files=(_write(self.temp_path / "sample_0000.tif", np.full((8, 9), 50.)),),
            use_multiprocessing=True, process_count=4, gamma_filter=False,
        )
        with patch("neutron_imaging_gui.processing._radiography_memory_budget", return_value=1024**2), \
             patch("neutron_imaging_gui.processing._run_reduction_parallel") as parallel:
            result = run_reduction(config)
        parallel.assert_not_called()
        np.testing.assert_allclose(result.products["sample"].transmission, .5)
        self.assertEqual(result.config.process_count, 4)
        plan = result.source_manifest["execution"]
        self.assertEqual(plan["actual_process_count"], 1)
        self.assertEqual(plan["requested_process_count"], 4)
        self.assertLessEqual(plan["estimated_peak_memory_bytes"], plan["memory_budget_bytes"])

    def test_budget_counts_application_including_workers_before_preflight(self):
        from neutron_imaging_gui.processing import _radiography_memory_budget

        gib = 1024**3
        config = ReductionConfig(white_files=("white",), dark_files=(), sample_files=("sample",),
                                 max_memory_mb=13 * 1024)
        limits = dict(memory_bytes=4 * gib, allocation_bytes=16 * gib, cpus=10)
        with patch.dict("os.environ", {}, clear=True), patch(
            "neutron_imaging_tools.resources.detect_local_limits", return_value=limits
        ), patch("neutron_imaging_tools.preparation_memory.application_resident_bytes", return_value=5 * gib):
            self.assertEqual(_radiography_memory_budget(config), 8 * gib)
            self.assertEqual(_radiography_memory_budget(replace(config, max_memory_mb=None)), 8 * gib)
            self.assertEqual(_radiography_memory_budget(replace(config, max_memory_mb=4096)), 0)
            limits["memory_bytes"] = gib // 2
            self.assertEqual(_radiography_memory_budget(config), gib // 4)

    def test_explicit_memory_cap_cannot_exceed_slurm_allocation(self):
        from neutron_imaging_gui.processing import _radiography_memory_budget

        config = ReductionConfig(white_files=("white",), dark_files=(), sample_files=("sample",),
                                 max_memory_mb=1024.)
        with patch.dict("os.environ", {"SLURM_MEM_PER_NODE": "1"}):
            budget = _radiography_memory_budget(config)
        self.assertLessEqual(budget, int(.8 * 1024**2))

    def test_cgroup_file_cache_is_reclaimable_but_anonymous_usage_is_not(self):
        config = ReductionConfig(
            white_files=(_write(self.temp_path / "white.tif", np.full((8, 9), 100.)),),
            dark_files=(), sample_files=(_write(self.temp_path / "sample_0000.tif", np.full((8, 9), 50.)),),
            gamma_filter=False,
        )
        limit = 1024**3
        # Both hierarchies occur on supported Slurm nodes. A nearly full
        # cgroup can still admit this reduction if its usage is file cache.
        for version in (1, 2):
            for inactive in (700 * 1024**2, 0):
                base = "/sys/fs/cgroup/memory/job" if version == 1 else "/sys/fs/cgroup/job"
                contents = {
                    "/proc/self/cgroup": "4:memory:/job" if version == 1 else "0::/job",
                    f"{base}/memory.limit_in_bytes" if version == 1 else f"{base}/memory.max": str(limit),
                    f"{base}/memory.usage_in_bytes" if version == 1 else f"{base}/memory.current": str(limit - 1024),
                    f"{base}/memory.stat": f"{'total_inactive_file' if version == 1 else 'inactive_file'} {inactive}\n",
                }
                def read_text(path, *args, **kwargs):
                    # The simulated Slurm filesystem uses POSIX paths on every test host.
                    if path.as_posix() in contents:
                        return contents[path.as_posix()]
                    raise FileNotFoundError(str(path))
                with self.subTest(version=version, inactive=inactive), \
                     patch("pathlib.Path.read_text", read_text), \
                     patch.dict("os.environ", {"SLURM_JOB_ID": "", "SLURM_CPUS_PER_TASK": "",
                                               "SLURM_MEM_PER_NODE": "", "SLURM_MEM_PER_CPU": ""}):
                    if inactive:
                        result = run_reduction(config)
                        np.testing.assert_allclose(result.products["sample"].transmission, .5)
                    else:
                        with patch("neutron_imaging_gui.processing.load_image") as decode:
                            with self.assertRaises(MemoryError):
                                run_reduction(config)
                            decode.assert_not_called()


if __name__ == "__main__":
    unittest.main()
