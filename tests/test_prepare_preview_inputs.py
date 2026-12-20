"""Previews must agree with the committed preparation arrays."""
from concurrent.futures import CancelledError
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from threading import Barrier, Event
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from neutron_imaging_gui import prepare_preview_inputs
from neutron_imaging_gui.prepare_preview_inputs import PreparePreviewInputs, _FieldComparison
from neutron_imaging_tools.workflow import StageStore, default_recipe
from neutron_imaging_tools.workflow_runner import prepare_recipe


class PreparePreviewInputsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.recipe = default_recipe()
        grid = np.arange(24 * 28, dtype=np.uint16).reshape(24, 28)
        white, dark = 1000 + grid % 47, 20 + grid % 5
        angles = [0.0, 60.0, 120.0, 180.0, 240.0, 300.0]
        for role, frames in (
            ("white", [white, white + 10]),
            ("dark", [dark, dark + 2]),
            ("projection", [((0.5 + 0.04 * i) * white + dark).astype(np.uint16)
                            for i in range(len(angles))]),
        ):
            paths = []
            for i, frame in enumerate(frames):
                frame = frame.copy()
                frame[12:14, 10:12] += 700
                path = self.root / f"{role}-{i}.tiff"
                tifffile.imwrite(path, frame)
                paths.append(str(path))
            self.recipe["input"][f"{role}_files"] = paths
        self.recipe["input"]["angles_deg"] = angles
        self.recipe["loading"].update({"crop": [2, 24, 2, 28], "binning": [2, 2]})
        self.recipe["execution"].update({"cpus": 2, "memory_gb": 4})
        self.recipe["preparation"].update({
            "reference_method": "mean", "dose_roi": [0, 4, 0, 3],
            "outliers": {"enabled": True, "dif": 50.0, "size": 3, "backend": "scipy"},
        })

    def test_white_only_preview_matches_saved_dose_and_sinogram(self):
        self.recipe["input"]["dark_files"] = []
        source = PreparePreviewInputs(self.recipe)
        frame = source.compare("normalization", 2)["after"]
        rows = source.sinogram_rows(2, 5)
        prepare_recipe(self.recipe, run_dir=self.root / "full")
        group = StageStore(self.root / "full" / "checkpoints").open_stage("normalized")
        np.testing.assert_allclose(frame, group["projections"][2])
        np.testing.assert_allclose(rows, group["projections"][:, 2:5])

    def test_ram_stripe_progress_reserves_time_for_correction(self):
        from neutron_imaging_gui.processing_resources import ram_stage
        from neutron_imaging_tools.advanced import _stripe_rows

        self.recipe["preparation"].update(ring_method="sorting", ring={"size": 3})
        events = []
        result, _ = ram_stage(self.recipe, "stripe", ("Full scan", 0, 0, 1),
                              lambda f, msg: events.append((f, msg)), Event())
        expected = PreparePreviewInputs(self.recipe).sinogram_rows(0, 11)
        _stripe_rows(expected, "sorting", {"size": 3})
        np.testing.assert_allclose(result["projections"], expected)
        steps = [(f, msg) for f, msg in events if msg.startswith("Stripe correction")]
        self.assertIn("0/11 detector rows", steps[0][1])
        self.assertIn("11/11 detector rows", steps[-1][1])
        self.assertLess(steps[0][0], steps[5][0])
        self.assertLess(steps[5][0], steps[-1][0])
        self.assertLess(steps[-1][0], events[-1][0])
        fractions = [f for f, _ in events]
        self.assertEqual(fractions, sorted(fractions))

    def test_ram_subset_equivalence_and_transfer(self):
        from neutron_imaging_gui.processing_resources import ram_stage
        from neutron_imaging_gui.portable_trial import manifest, verify
        recipe = deepcopy(self.recipe)
        recipe["preparation"]["ring_method"] = "none"
        source = PreparePreviewInputs(recipe)
        def progress(*args):
            pass
        cancel = Event()
        data, _ = ram_stage(recipe,"normalized_outliers",("Detector rows",0,2,5),progress,cancel)
        np.testing.assert_allclose(data["projections"],source.sinogram_rows(2,5))
        data, _ = ram_stage(recipe,"dose",("Selected projection",2,0,1),progress,cancel)
        np.testing.assert_allclose(data["projections"][0],source.compare("normalization",2)["after"])
        root, entries = manifest(recipe,progress,cancel)
        bundle = dict(version=1,recipe=recipe,sources=entries)
        args = bundle,root,recipe["execution"],str(self.root/"out"),progress,cancel
        verified = verify(*args)
        self.assertEqual(verified["input"]["angles_deg"], recipe["input"]["angles_deg"])
        Path(recipe["input"]["projection_files"][0]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            verify(*args)

    def test_live_previews_match_full_storage_and_checkpoint_reopens(self):
        recipe = self.recipe
        prep = recipe["preparation"]
        prep["normalized_outliers"] = {
            "enabled": True, "dif": 0.1, "size": 3, "backend": "scipy",
        }
        prep["ring_method"] = "sorting"
        prep["ring"] = {"size": 3}
        prep["denoise"] = "nlm"
        prepare_recipe(recipe, run_dir=self.root / "full")
        store = StageStore(self.root / "full" / "checkpoints")
        source = PreparePreviewInputs(recipe)
        filtered = store.open_stage("filtered")
        np.testing.assert_array_equal(source.sinogram_rows(4, 8), filtered["projections"][:, 4:8])
        with patch.object(source, "_dose_trace", side_effect=AssertionError("unexpected acquisition scan")):
            selected = source.compare("normalization", 0)
        self.assertEqual(selected["trace"]["projection_index"], [0])
        self.assertFalse(selected["trace"]["full_acquisition"])
        compared = source.compare("normalization", 0, full_dose_trace=True)
        np.testing.assert_array_equal(
            compared["after"], store.open_stage("normalized")["projections"][0],
        )
        np.testing.assert_array_equal(compared["trace"]["angles_deg"], recipe["input"]["angles_deg"])
        self.assertAlmostEqual(compared["trace"]["roi_median"][0],
                               np.median(compared["before"][:4, :3]), places=7)
        outliers = source.compare("raw", role="projection")
        self.assertGreater(outliers["metrics"]["Bright samples replaced"], 0)
        self.assertEqual(outliers["metrics"]["Remaining candidates at the same threshold"], 0)
        denoised = source.compare("denoise", 0)
        self.assertIn("tested in isolation", denoised["note"])
        np.testing.assert_array_equal(denoised["before"], filtered["projections"][0])
        rebound = source.with_methods(recipe)
        self.assertIs(rebound.sinogram_rows(4, 8), source.sinogram_rows(4, 8))
        different = deepcopy(recipe)
        different["preparation"]["dose_roi"] = None
        with self.assertRaises(ValueError):
            source.with_methods(different)

        Path(recipe["input"]["projection_files"][0]).rename(self.root / "temporarily_unavailable.tiff")
        reopened = PreparePreviewInputs(recipe, self.root / "full")
        np.testing.assert_array_equal(reopened.sinogram_rows(4, 8), filtered["projections"][:, 4:8])

    def test_both_outlier_previews_classify_replacements_by_original_brightness(self):
        self.recipe["loading"].update(crop=None, binning=[1, 1])
        prep = self.recipe["preparation"]
        prep["dose_roi"] = None
        prep["normalized_outliers"].update(enabled=True, dif=0.1, size=3, backend="scipy")
        frame = np.full((24, 28), 520, np.uint16)
        frame[4, 4], frame[9, 12] = 800, 100
        tifffile.imwrite(self.recipe["input"]["projection_files"][0], frame)
        for role, counts in (("white", 1020), ("dark", 20)):
            for path in self.recipe["input"][f"{role}_files"]:
                tifffile.imwrite(path, np.full(frame.shape, counts, np.uint16))

        expected = np.zeros_like(frame, dtype=np.uint8)
        expected[4, 4], expected[9, 12] = 1, 2
        raw = PreparePreviewInputs(self.recipe).compare("raw")
        prep["outliers"]["enabled"] = False
        normalized = PreparePreviewInputs(self.recipe).compare("normalized_outliers")
        for result in (raw, normalized):
            np.testing.assert_array_equal(result["outlier_map"], expected)
            self.assertEqual(result["changed_pixels"], 2)

    def test_outlier_map_keeps_both_signs_across_display_block_and_tile_boundaries(self):
        before = np.full((3, 1537), 10, np.float32)
        after = before.copy()
        after[0, 1], after[1, 0], after[1, 3], after[2, -1] = 5, 15, 5, 15
        comparison = _FieldComparison(before.shape, map_outliers=True)
        comparison.add(0, before[:1], after[:1])
        comparison.add(1, before[1:], after[1:])
        mask = comparison.result("Before", "After")["outlier_map"]
        expected = np.zeros((2, 769), np.uint8)
        expected[0, 0], expected[0, 1], expected[1, -1] = 3, 1, 2
        np.testing.assert_array_equal(mask, expected)

    def test_fresh_window_matches_production_with_dose(self):
        prepare_recipe(self.recipe, run_dir=self.root / "full")
        expected = StageStore(self.root / "full" / "checkpoints").open_stage("normalized")
        source = PreparePreviewInputs(self.recipe)
        for start, stop in ((0, 1), (4, 8), (10, 11)):
            np.testing.assert_array_equal(
                source.sinogram_rows(start, stop), expected["projections"][:, start:stop],
            )

    def test_fresh_stripe_input_reads_views_in_parallel(self):
        self.recipe["preparation"]["dose_roi"] = None
        source = PreparePreviewInputs(self.recipe)
        original = source._raw_transmission_windows
        rendezvous = Barrier(2, timeout=10)

        def overlapping(*args, **kwargs):
            rendezvous.wait()
            return original(*args, **kwargs)

        with (
            patch.object(prepare_preview_inputs, "detect_local_limits",
                         return_value={"cpus": 2, "memory_bytes": 4 * 1024**3}),
            patch.object(source, "_raw_transmission_windows", side_effect=overlapping),
        ):
            rows = source.sinogram_rows(4, 8)
        prepare_recipe(self.recipe, run_dir=self.root / "full")
        full = StageStore(self.root / "full" / "checkpoints").open_stage("normalized")
        np.testing.assert_array_equal(rows, full["projections"][:, 4:8])

    def test_stripe_input_with_per_view_outlier_calibration_uses_view_workers(self):
        self.recipe["preparation"]["normalized_outliers"].update(
            enabled=True, backend="scipy", dif="auto", threshold_mode="per_image",
        )
        source = PreparePreviewInputs(self.recipe)
        original = source._raw_transmission_windows
        rendezvous = Barrier(2, timeout=10)

        def overlapping(*args, **kwargs):
            rendezvous.wait()
            return original(*args, **kwargs)

        with (
            patch.object(prepare_preview_inputs, "detect_local_limits",
                         return_value={"cpus": 2, "memory_bytes": 4 * 1024**3}),
            patch.object(source, "_raw_transmission_windows", side_effect=overlapping),
        ):
            rows = source.sinogram_rows(4, 8)
        prepare_recipe(self.recipe, run_dir=self.root / "full")
        full = StageStore(self.root / "full" / "checkpoints").open_stage("filtered")
        np.testing.assert_array_equal(rows, full["projections"][:, 4:8])

    def test_dose_sinogram_after_references_only_filters_bounded_windows(self):
        recipe = self.recipe
        run = self.root / "partial"
        prepare_recipe(recipe, run_dir=run, through="references")
        (run / "preparation-request.json").write_text(json.dumps(recipe), encoding="utf-8")
        source = PreparePreviewInputs(recipe, run)
        with (
            patch.object(source, "_reference", side_effect=AssertionError("unexpected remerge")),
            patch.object(prepare_preview_inputs, "_read", wraps=prepare_preview_inputs._read) as read,
        ):
            result = source.dose_sinogram(8)
        self.assertEqual(read.call_count, len(source.files) * 2)
        self.assertTrue(all(len(call.args) == 4 and call.kwargs["col_slice"] for call in read.call_args_list))
        self.assertEqual(result["detector_row"], 8)
        self.assertEqual(result["before"].shape, (len(source.files), source.frame_shape[1]))
        self.assertEqual(result["display_stride"], (1, 1))
        np.testing.assert_array_equal(result["trace"]["row_before_median"], np.median(result["before"][:, :3], axis=1))
        np.testing.assert_array_equal(result["trace"]["row_after_median"], np.median(result["after"][:, :3], axis=1))

        prepare_recipe(recipe, run_dir=run, through="normalized")
        expected = StageStore(run / "checkpoints").open_stage("normalized")
        diagnostics = expected.attrs["metadata"]["normalization_diagnostics"]
        np.testing.assert_array_equal(result["after"], expected["projections"][:, 8, :])
        np.testing.assert_array_equal(
            result["trace"]["roi_median"], [info["dose_roi_median"] for info in diagnostics],
        )
        reopened = PreparePreviewInputs(recipe, run)
        with patch.object(prepare_preview_inputs, "_read", side_effect=AssertionError("unexpected TIFF read")):
            saved = reopened.dose_sinogram(8)
            trace = reopened._dose_trace(None, None)
        np.testing.assert_array_equal(saved["after"], result["after"])
        np.testing.assert_array_equal(trace["roi_median"], result["trace"]["roi_median"])
        np.testing.assert_array_max_ulp(saved["before"], result["before"], maxulp=1)
        self.assertIn("reconstructed from the saved float32", saved["note"])

    def test_dose_windows_preserve_full_frame_filter_calibration_and_repair(self):
        recipe = self.recipe
        recipe["loading"].update(crop=None, binning=[1, 1])
        recipe["preparation"]["dose_roi"] = [6, 11, 8, 12]
        rng = np.random.default_rng(25)
        shape = (48, 50)
        dark = np.full(shape, 20, np.float32)
        white = np.full(shape, 820, np.float32)
        white[7, 10] = dark[7, 10]
        for role, image in (("white", white), ("dark", dark)):
            for path in recipe["input"][f"{role}_files"]:
                tifffile.imwrite(path, image)
        for index, path in enumerate(recipe["input"]["projection_files"]):
            projection = rng.normal(450 + index * 10, 4 + index, size=shape).astype(np.float32)
            projection[9, 8] = np.nan
            projection[7, 11] = 8000
            tifffile.imwrite(path, projection)
        for mode in ("shared", "per_image"):
            with self.subTest(mode=mode):
                recipe["preparation"]["outliers"].update(dif="auto", threshold_mode=mode)
                source = PreparePreviewInputs(recipe)
                exact = [source._preview_normalized_frame(index, None, None, apply_dose=False)[1]
                         for index in range(len(source.files))]
                result = source.dose_sinogram(7)
                np.testing.assert_array_equal(result["before"], [plane[7] for plane in exact])
                np.testing.assert_array_equal(
                    result["trace"]["roi_median"], [np.median(plane[6:11, 8:12]) for plane in exact],
                )

    def test_dose_preview_stops_scheduling_when_cancelled(self):
        source = PreparePreviewInputs(self.recipe)
        event = Event()
        references = source._normalization_references(None, None)

        def progress(fraction, _message):
            if fraction > 0:
                event.set()

        with (
            patch.object(source, "_normalization_references", return_value=references),
            patch.object(prepare_preview_inputs, "_read", wraps=prepare_preview_inputs._read) as read,
            self.assertRaises(CancelledError),
        ):
            source.dose_sinogram(8, progress=progress, cancel_event=event)
        self.assertLessEqual(read.call_count, source.ncore * 2)

    def test_normalize_and_dose_use_committed_raw_and_flat_correction(self):
        run = self.root / "handoff"
        recipe = self.recipe
        prepare_recipe(recipe, run_dir=run, through="raw_filtered")
        (run / "preparation-request.json").write_text(json.dumps(recipe), encoding="utf-8")
        source = PreparePreviewInputs(recipe, run)
        with (
            patch.object(prepare_preview_inputs, "_read", side_effect=AssertionError("unexpected TIFF read")),
            patch.object(prepare_preview_inputs, "_filter_frame", side_effect=AssertionError("unexpected filtering")),
        ):
            counts = source.step_input("normalization", 2, "projection", -1, None, Event())[0]
            normalization = source.compare("normalization_only", index=2)
            np.testing.assert_array_equal(counts, normalization["before"])
            from_raw = source.dose_sinogram(8)
        self.assertEqual(normalization["after_label"], "Normalized transmission")
        self.assertNotIn("trace", normalization)

        prepare_recipe(recipe, run_dir=run, through="flat_corrected")
        source = PreparePreviewInputs(recipe, run)
        with (
            patch.object(source, "_normalization_references", side_effect=AssertionError("unexpected reference read")),
            patch.object(prepare_preview_inputs, "_read", side_effect=AssertionError("unexpected TIFF read")),
        ):
            dose_input = source.step_input("dose", 2, "sinogram", 8, None, Event())
            self.assertTrue(dose_input[2])
            from_flat = source.dose_sinogram(8)
            np.testing.assert_array_equal(dose_input[0], from_flat["before"])
        np.testing.assert_array_equal(from_flat["before"], from_raw["before"])
        np.testing.assert_array_equal(from_flat["after"], from_raw["after"])
        np.testing.assert_array_equal(from_flat["trace"]["roi_median"], from_raw["trace"]["roi_median"])
        flat = StageStore(run / "checkpoints").open_stage("flat_corrected")
        np.testing.assert_array_equal(normalization["after"], flat["projections"][2])

    def test_ram_stripes_feed_denoise_preview_until_method_changes(self):
        from neutron_imaging_gui.processing_resources import full_ram_stage

        recipe = deepcopy(self.recipe)
        recipe["preparation"].update(ring_method="sorting", ring={"size": 3}, denoise="median")
        group, _, store = full_ram_stage(recipe, "striped", None, None, Event())
        source = PreparePreviewInputs(recipe, ram_checkpoint=(store, recipe))
        with patch.object(source, "_normalized_preview_input",
                          side_effect=AssertionError("Repeated upstream processing")):
            result = source.compare("denoise", index=4)
            np.testing.assert_array_equal(result["before"], group["projections"][4])
        edited = deepcopy(recipe)
        edited["preparation"]["ring"]["size"] = 5
        changed = source.with_methods(edited)
        image, note = changed._before_denoising(4, None, Event())
        self.assertIn("before stripe correction", note)
        np.testing.assert_array_equal(image, store.open_stage("normalized")["projections"][4])

    def test_selected_dose_and_denoise_reuse_partial_preparation(self):
        recipe = deepcopy(self.recipe)
        recipe["preparation"].update(ring_method="sorting", ring={"size": 3}, denoise="nlm")
        run = self.root / "partial"
        prepare_recipe(recipe, run_dir=run, through="references")
        (run / "preparation-request.json").write_text(json.dumps(recipe), encoding="utf-8")
        source = PreparePreviewInputs(recipe, run)
        with (
            patch.object(source, "_reference", side_effect=AssertionError("unexpected remerge")),
            patch.object(source, "_dose_trace", side_effect=AssertionError("unexpected acquisition scan")),
        ):
            result = source.compare("normalization", index=4)
        self.assertEqual(result["trace"]["projection_index"], [4])
        self.assertFalse(result["trace"]["full_acquisition"])

        prepare_recipe(recipe, run_dir=run, through="striped")
        source = PreparePreviewInputs(recipe, run)
        with patch.object(source, "_normalized_preview_input",
                          side_effect=AssertionError("unexpected read before stripes")):
            denoise_input = source.step_input("denoise", 4, "projection", -1, None, Event())
            denoised = source.compare("denoise", index=4)
            np.testing.assert_array_equal(denoise_input[0], denoised["before"])
        striped = StageStore(run / "checkpoints").open_stage("striped")
        np.testing.assert_array_equal(denoised["before"], striped["projections"][4])
        self.assertIn("includes the saved stripe correction", denoised["note"])

    def test_before_reads_saved_stripe_row_or_selected_ram_input(self):
        run = self.root / "before"
        recipe = self.recipe
        prepare_recipe(recipe, run_dir=run)
        source = PreparePreviewInputs(recipe, run)
        with patch.object(source, "_raw", side_effect=AssertionError("unexpected raw read")):
            row, _, sinogram, _ = source.step_input("stripe", 2, "sinogram", 3, None, Event())
            self.assertTrue(sinogram)
            cached = source.sinogram_rows(3, 4)[:, 0]
            self.assertTrue(np.shares_memory(row, cached))
            np.testing.assert_array_equal(row, cached)
            ram = {"indices": [1, 4], "projections": np.full((2, *source.frame_shape), .123),
                   "row_offset": 0}
            image, label, _, _ = source.step_input("normalized_outliers", 4, "projection", -1,
                                                   None, Event(), ram=ram)
            self.assertIn("RAM", label)
            np.testing.assert_array_equal(image, ram["projections"][1])

    def test_missing_transmission_repair_crosses_internal_preview_tile_boundary(self):
        from neutron_imaging_tools.workflow_runner import _normalized_frame

        recipe = self.recipe
        recipe["loading"].update(crop=None, binning=[1, 1])
        recipe["preparation"]["outliers"]["enabled"] = False
        blank = np.full((260, 20), 100, np.float32)
        white = blank * 8
        white[126:130, 9] = blank[126:130, 9]
        projection = np.arange(260 * 20, dtype=np.float32).reshape(260, 20) / 25 + 300
        for role, image in (("white", white), ("dark", blank), ("projection", projection)):
            for path in recipe["input"][f"{role}_files"]:
                tifffile.imwrite(path, image)
        output = PreparePreviewInputs(recipe).compare("normalization")
        expected, _ = _normalized_frame(projection, white, blank, recipe["preparation"]["dose_roi"])
        np.testing.assert_array_equal(output["after"], expected)
        self.assertEqual(output["metrics"]["Locally repaired samples"], 4)

    def test_raw_strip_preserves_full_field_threshold_and_full_filter_interior(self):
        recipe = self.recipe
        recipe["loading"].update({"crop": None, "binning": [1, 1]})
        recipe["preparation"]["outliers"]["dif"] = "auto"
        recipe["preparation"]["outliers"]["size"] = 5
        recipe["preparation"]["dose_roi"] = None
        recipe["execution"]["memory_gb"] = 1
        rng = np.random.default_rng(42)
        rows, cols = 645, 1540
        for role in ("white", "dark", "projection"):
            for path in recipe["input"][f"{role}_files"]:
                array = rng.integers(40, 52, size=(rows, cols), dtype=np.uint16)
                array[255, 11] = 16384
                tifffile.imwrite(path, array)

        for mode in ("shared", "per_image"):
            with self.subTest(mode=mode):
                recipe["preparation"]["outliers"]["threshold_mode"] = mode
                source = PreparePreviewInputs(recipe)
                for role in ("projection", "white", "dark"):
                    result = source.compare("raw", role=role, row=256)
                    self.assertEqual(result["frame_shape"], (rows, cols))
                    self.assertEqual(result["display_extent"], (0, 0, cols, rows))
                    self.assertEqual(result["display_stride"], (2, 2))
                    self.assertGreater(result["metrics"]["Bright samples replaced"], 0)
                    before, info = (
                        source._filtered_projection(0, None, None) if role == "projection"
                        else source._filtered_reference(role, None, None)
                    )
                    self.assertEqual(result["metrics"]["Threshold"], info["dif"])
                    np.testing.assert_array_equal(result["after"], before[::2, ::2])

    def test_raw_preview_uses_headroom_without_counting_existing_gui_rss_again(self):
        self.recipe["execution"]["memory_gb"] = 1
        source = PreparePreviewInputs(self.recipe)
        detector = "neutron_imaging_gui.prepare_preview_inputs.detect_local_limits"
        with patch(detector, return_value={"memory_bytes": 512 * 1024**2}), patch(
            "psutil.Process"
        ) as process:
            process.return_value.memory_info.return_value.rss = 2 * 1024**3
            preview = source.compare("raw")
            self.assertEqual(preview["after"].shape, source.frame_shape)
            process.assert_not_called()

        with patch(detector, return_value={"memory_bytes": 64 * 1024**2}):
            with self.assertRaisesRegex(MemoryError, "allow 64 MiB"):
                source.compare("raw")

    def test_prepare_preview_process_cap_bounds_remaining_working_memory(self):
        self.recipe["execution"]["memory_gb"] = 1
        source = PreparePreviewInputs(self.recipe, process_cap=True)
        with patch("neutron_imaging_tools.preparation_memory.application_resident_bytes", return_value=1000 * 1024**2):
            self.assertEqual(source._preview_available_bytes({"memory_bytes": 512 * 1024**2}), 24 * 1024**2)
            with self.assertRaisesRegex(MemoryError, "allow 24 MiB"):
                source.compare("raw")

    def test_trial_uses_tighter_of_reserved_output_and_live_budget(self):
        source = PreparePreviewInputs(self.recipe, process_cap=True)
        source.trial_headroom = 500
        with patch.object(prepare_preview_inputs, "preparation_available_bytes", side_effect=[700, 500, 400]):
            self.assertEqual([source._preview_available_bytes() for _ in range(3)], [500, 500, 400])

    def test_selected_preview_only_reads_one_angle_from_tiff_metadata(self):
        self.recipe["input"]["angles_deg"] = None
        self.recipe["input"].update(angle_scale=2.0, angle_offset_deg=1.0)
        with (
            patch.object(prepare_preview_inputs, "tiff_metadata",
                         side_effect=[{"shape": (24, 28)}, {"angle_deg": 30.0}]) as header,
            patch.object(prepare_preview_inputs, "_angles", side_effect=AssertionError("unexpected full angle read")),
        ):
            source = PreparePreviewInputs(self.recipe)
            self.assertEqual(source.projection_angle(2), 61.0)
            self.assertEqual(source.projection_angle(2), 61.0)
        self.assertEqual(header.call_count, 2)
        self.assertEqual(header.call_args.args[0], source.files[2])

    def test_projection_bm3d_matches_production(self):
        from neutron_imaging_tools.denoising import denoising_capabilities
        if not denoising_capabilities()["bm3d_cpu"]["available"]:
            self.skipTest("Native BM3D package not available.")
        self.recipe["preparation"].update(denoise="bm3d_cpu", denoise_params={"sigma": 0.03})
        source = PreparePreviewInputs(self.recipe)
        prepare_recipe(self.recipe, run_dir=self.root / "full")
        expected = StageStore(self.root / "full" / "checkpoints").open_stage("preprocessed")
        np.testing.assert_array_equal(source.compare("denoise", 3)["after"], expected["projections"][3])
