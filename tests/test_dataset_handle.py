"""Completed dataset views retain their scientific lineage and selected volume."""

import json
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from concurrent.futures import CancelledError, ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

from neutron_imaging_tools.workflow import StageStore, default_recipe, save_recipe
from neutron_imaging_gui.live_backend import completed_volume_stage, crop_reconstruction, open_dataset
from neutron_imaging_gui.preparation_storage import keep_final_preparation, preparation_storage
from neutron_imaging_gui.volume_checkpoint import delete_volume_checkpoint


class DatasetHandleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = StageStore(self.root / "checkpoints")
        angles = np.array([0.0, 90.0, 180.0])
        projections = np.ones((3, 4, 6), np.float32)
        self.store.write_stage(
            "references",
            {"white": np.ones((4, 6), np.float32), "dark": np.zeros((4, 6), np.float32)},
            {},
        )
        self.store.write_stage(
            "normalized",
            {"projections": projections, "angles_deg": angles},
            {},
            parent="references",
        )
        self.store.write_stage(
            "preprocessed",
            {"projections": projections, "angles_deg": angles},
            {},
            parent="normalized",
        )
        self.store.write_stage(
            "attenuation-test",
            {"projections": projections, "angles_deg": angles},
            {},
            parent="preprocessed",
        )
        metadata = {
            "geometry": {"pixel_size_mm": 0.2, "pixel_height_mm": 0.5},
            "reconstruction": {"z_range": [1, 3]},
            "voxel_spacing_mm": [0.5, 0.2, 0.2],
            "index_origin": [1, 0, 0],
            "world_origin_mm": [-0.25, -0.5, -0.5],
        }
        self.store.write_stage(
            "reconstruction-first",
            {"volume": np.ones((2, 6, 6), np.float32)},
            metadata,
            parent="attenuation-test",
        )
        self.store.write_stage(
            "reconstruction-second",
            {"volume": np.full((1, 6, 6), 2.0, np.float32)},
            {**metadata, "reconstruction": {"z_range": [0, 1]}, "index_origin": [0, 0, 0]},
            parent="attenuation-test",
        )
        (self.root / "dataset.json").write_text(
            json.dumps({"shape": [3, 4, 6], "pixel_size_mm": 0.2, "pixel_height_mm": 0.5})
        )
        recipe = default_recipe()
        recipe["geometry"].update(pixel_size_mm=0.2, pixel_height_mm=0.5)
        save_recipe(recipe, self.root / "prepared-recipe.json")

    def test_aligned_references_preserve_committed_lineage(self):
        arrays = {"white": np.ones((4, 6), np.float32), "dark": np.zeros((4, 6), np.float32)}
        self.store.write_stage("references_aligned", arrays,
                               {"shift_yx_loaded": [1., -2.]}, parent="references")
        normalized = self.store.open_stage("normalized")
        arrays_normalized = {key: normalized[key][:] for key in ("projections", "angles_deg")}
        shutil.rmtree(self.store.stage_path("normalized"))
        shutil.rmtree(self.store.stage_path("preprocessed"))
        self.store.write_stage("normalized", arrays_normalized,
                               {}, parent="references_aligned")
        self.store.write_stage("preprocessed", {"projections": np.ones((3, 4, 6), np.float32),
                                                "angles_deg": np.array([0., 90., 180.])},
                               {}, parent="normalized")
        for stage in ("attenuation-test", "reconstruction-first", "reconstruction-second"):
            shutil.rmtree(self.store.stage_path(stage))
        handle = open_dataset(self.root)
        self.assertEqual(handle.summary["white_alignment"]["shift_yx_loaded"], [1., -2.])


    def tearDown(self):
        self.temp.cleanup()

    def test_calibration_defect_mask_is_required_and_bound_to_normalization(self):
        root = self.root / "masked-run"
        store = StageStore(root / "checkpoints")
        mask = np.zeros((4, 6), bool)
        mask[1, 2] = True
        store.write_stage("references", {"white": np.ones((4, 6), np.float32)}, {})
        store.write_stage("detector_mask", {"invalid": mask}, {}, parent="references")
        info = {
            "count": 1,
            "method": "interpolate",
            "mask_stage": "detector_mask",
            "mask_identity": store.manifest("detector_mask")["identity"],
        }
        arrays = {
            "projections": np.ones((3, 4, 6), np.float32),
            "angles_deg": np.array([0.0, 90.0, 180.0]),
        }
        store.write_stage("normalized", arrays, {"bad_pixels": info}, parent="references")
        store.write_stage("preprocessed", arrays, {}, parent="normalized")
        (root / "dataset.json").write_text(json.dumps({"bad_pixels": {"count": 999}}))
        handle = open_dataset(root)
        self.assertEqual(handle.summary["bad_pixels"]["count"], 1)
        np.testing.assert_array_equal(handle.bad_pixel_mask[:], mask)
        # A different sealed mask must not silently reinterpret prepared data.
        mask[2, 3] = True
        shutil.rmtree(store.stage_path("detector_mask"))
        store.write_stage("detector_mask", {"invalid": mask}, {}, parent="references")
        with self.assertRaisesRegex(ValueError, "mask does not match"):
            open_dataset(root)

    def test_named_reconstruction_uses_its_own_source_and_coordinate_metadata(self):
        handle = open_dataset(self.root, reconstruction_stage="reconstruction-first")
        self.assertEqual(handle.reconstruction_stage, "reconstruction-first")
        np.testing.assert_array_equal(handle.volume, np.ones((2, 6, 6), np.float32))
        self.assertEqual(handle.volume_spacing_mm, (0.5, 0.2, 0.2))
        self.assertEqual(handle.volume_index_origin, (1, 0, 0))
        self.assertEqual(handle.volume_world_origin_mm, [-0.25, -0.5, -0.5])
        self.assertEqual(
            handle.stage("reconstruction").attrs["metadata"]["reconstruction"]["z_range"], [1, 3]
        )

    def test_keep_final_reopens_after_interrupted_clear_and_preserves_other_data(self):
        variants = self.root / "variants" / "other"
        variants.mkdir(parents=True)
        other = variants / "separate-input.tif"
        other.write_bytes(b"other run")
        trials = self.root / "trials"
        trials.mkdir()
        trial = trials / "saved-slice.json"
        trial.write_text("{}")
        before = preparation_storage(self.root)
        self.assertTrue(before["clearable"])
        self.assertGreater(before["reclaimable_bytes"], 0)
        final = self.store.manifest("preprocessed")
        cancel = threading.Event()

        def after_first_clear(fraction, _):
            if fraction > 0:
                cancel.set()

        with self.assertRaises(CancelledError):
            keep_final_preparation(self.root, progress=after_first_clear, cancel_event=cancel)
        opened = open_dataset(self.root, reconstruction_stage="reconstruction-first")
        self.assertTrue(opened.intermediates_cleared)
        self.assertFalse(opened.has_stage("normalized"))
        np.testing.assert_array_equal(opened.projection(0), np.ones((4, 6)))
        np.testing.assert_array_equal(opened.volume, np.ones((2, 6, 6)))
        with self.assertRaisesRegex(KeyError, "were cleared"):
            opened.projection(0, corrected=False)
        after = keep_final_preparation(self.root)
        self.assertTrue(after["cleared"])
        self.assertEqual(after["reclaimable_bytes"], 0)
        self.assertFalse(self.store.stage_path("normalized").exists())
        self.assertEqual(self.store.manifest("preprocessed"), final)
        self.assertEqual(other.read_bytes(), b"other run")
        self.assertEqual(trial.read_text(), "{}")

    def test_keep_final_retries_when_deletion_was_interrupted(self):
        with patch("neutron_imaging_tools.checkpoint_retention.shutil.rmtree", side_effect=OSError("interrupted")):
            with self.assertRaisesRegex(OSError, "interrupted"):
                keep_final_preparation(self.root)
        pending = preparation_storage(self.root)
        self.assertGreater(pending["pending_bytes"], 0)
        self.assertTrue(pending["clearable"])
        self.assertTrue(open_dataset(self.root).intermediates_cleared)
        self.assertTrue(keep_final_preparation(self.root)["cleared"])

    def test_keep_final_never_moves_payloads_if_verification_fails(self):
        with patch.object(StageStore, "open_stage", side_effect=ValueError("final verification failed")):
            with self.assertRaisesRegex(ValueError, "final verification failed"):
                keep_final_preparation(self.root)
        self.assertTrue(self.store.stage_path("normalized").is_dir())
        self.assertFalse((self.root / "retained-preparation.json").exists())

    def test_keep_final_respects_the_run_lock(self):
        from neutron_imaging_tools.workflow_runner import _run_lock

        with ThreadPoolExecutor(1) as executor, _run_lock(self.root):
            future = executor.submit(keep_final_preparation, self.root)
            with self.assertRaisesRegex(RuntimeError, "Another workflow is writing"):
                future.result(timeout=5)
        self.assertTrue(self.store.stage_path("normalized").is_dir())

    def test_keep_final_protects_unrelated_files_in_stage_root(self):
        note = self.store.stage_path("normalized") / "preview.png"
        note.write_bytes(b"preview")
        with self.assertRaisesRegex(ValueError, "unrelated files"):
            keep_final_preparation(self.root)
        self.assertEqual(note.read_bytes(), b"preview")
        self.assertFalse((self.root / "retained-preparation.json").exists())

    def test_latest_volume_and_unknown_selection_are_distinct(self):
        handle = open_dataset(self.root)
        self.assertEqual(handle.reconstruction_stage, "reconstruction-second")
        np.testing.assert_array_equal(handle.volume, np.full((1, 6, 6), 2.0, np.float32))
        with self.assertRaisesRegex(ValueError, "Unknown reconstructed stage"):
            open_dataset(self.root, reconstruction_stage="reconstruction-absent")

    def test_volume_crop_keeps_parent_grid_and_reuses_checkpoint(self):
        handle = open_dataset(self.root, reconstruction_stage="reconstruction-first")
        bounds = [[1, 2], [2, 5], [1, 4]]
        crop = crop_reconstruction(handle, bounds)
        self.assertTrue(crop.reconstruction_stage.startswith("volume-crop-"))
        self.assertEqual(crop.volume.shape, (1, 3, 3))
        self.assertEqual(crop.volume_index_origin, (2, 2, 1))
        self.assertEqual(crop.volume_spacing_mm, (0.5, 0.2, 0.2))
        np.testing.assert_allclose(crop.volume_world_origin_mm, [0.25, -0.1, -0.3])
        self.assertEqual(crop.volume_metadata["volume_crop"], {
            "source_stage": "reconstruction-first", "bounds": bounds,
        })
        self.assertEqual(
            self.store.manifest(crop.reconstruction_stage)["parent"],
            self.store.manifest("reconstruction-first")["identity"],
        )
        self.assertEqual(crop_reconstruction(handle, bounds).reconstruction_stage, crop.reconstruction_stage)
        self.assertEqual(open_dataset(self.root).reconstruction_stage, "reconstruction-second")
        self.assertEqual(crop.stage("attenuation").attrs["identity"],
                         self.store.manifest("attenuation-test")["identity"])
        nested = crop_reconstruction(crop, [[0, 1], [1, 3], [1, 2]])
        self.assertEqual(nested.volume_index_origin, (2, 3, 2))
        np.testing.assert_allclose(nested.volume_world_origin_mm, [0.25, 0.1, -0.1])

    def test_volume_crop_validates_bounds_and_cancellation_leaves_no_crop(self):
        handle = open_dataset(self.root, reconstruction_stage="reconstruction-first")
        with self.assertRaisesRegex(ValueError, "Crop X bounds"):
            crop_reconstruction(handle, [[0, 1], [0, 1], [1, 7]])
        with self.assertRaisesRegex(ValueError, "smaller"):
            crop_reconstruction(handle, [[0, 2], [0, 6], [0, 6]])
        cancel = threading.Event()
        with self.assertRaises((CancelledError, InterruptedError)):
            crop_reconstruction(
                handle, [[0, 2], [1, 5], [0, 6]],
                progress=lambda _f, _m: cancel.set(), cancel_event=cancel,
            )
        self.assertFalse(any("volume-crop-" in path.name for path in self.store.root.iterdir()))

    def test_delete_saved_volume_protects_derivatives_and_unrelated_files(self):
        source = open_dataset(self.root, reconstruction_stage="reconstruction-first")
        crop = crop_reconstruction(source, [[0, 1], [0, 4], [0, 4]])
        with self.assertRaisesRegex(ValueError, "dependent"):
            delete_volume_checkpoint(source, source.reconstruction_stage)
        target = self.store.stage_path(crop.reconstruction_stage)
        self.assertTrue(target.name.endswith(".zarr.zip"))
        delete_volume_checkpoint(crop, crop.reconstruction_stage)
        self.assertFalse(target.exists())
        note = self.store.stage_path(source.reconstruction_stage) / "keep.txt"
        note.write_text("user data")
        with self.assertRaisesRegex(ValueError, "unrelated files"):
            delete_volume_checkpoint(source, source.reconstruction_stage)
        self.assertEqual(note.read_text(), "user data")
        self.assertTrue(self.store.stage_path(source.reconstruction_stage).is_dir())

    def test_completed_job_opens_its_frozen_volume_after_a_second_job(self):
        recipe = default_recipe()
        snapshot = self.root / "job.json"
        save_recipe(recipe, snapshot)
        for name, center in (("submitted", None), ("later", 2.5)):
            self.store.write_stage(
                "reconstruction-" + name, {"volume": np.zeros((1, 6, 6), np.float32)},
                {"geometry": {**recipe["geometry"], "center": center},
                 "reconstruction": recipe["reconstruction"]}, parent="attenuation-test"
            )
        self.assertEqual(completed_volume_stage(self.root, snapshot), "reconstruction-submitted")

    def test_corrupt_summary_dimensions_do_not_silently_change_navigation(self):
        (self.root / "dataset.json").write_text(
            json.dumps({"shape": [3, 4, 999], "pixel_size_mm": 0.2})
        )
        with self.assertRaisesRegex(ValueError, "summary shape"):
            open_dataset(self.root)

    def test_reconstruction_from_another_preparation_is_rejected(self):
        self.store.write_stage("unrelated", {"array": np.ones(2, np.float32)}, {})
        self.store.write_stage(
            "attenuation-other", {"array": np.ones(2, np.float32)}, {}, parent="unrelated"
        )
        self.store.write_stage(
            "reconstruction-other",
            {"volume": np.ones((1, 6, 6), np.float32)},
            {},
            parent="attenuation-other",
        )
        with self.assertRaisesRegex(ValueError, "does not descend"):
            open_dataset(self.root, reconstruction_stage="reconstruction-other")

    def test_prepared_only_handle_skips_unrelated_attenuation(self):
        for name in ("reconstruction-first", "reconstruction-second"):
            shutil.rmtree(self.store.stage_path(name))
        self.store.write_stage("attenuation-other", {"unrelated": np.ones(2, np.float32)}, {})
        handle = open_dataset(self.root)
        self.assertIn("projections", handle.stage("attenuation"))

    def test_reopening_missing_run_is_read_only(self):
        path = self.root / "missing"
        with self.assertRaisesRegex(ValueError, "No tomography checkpoints"):
            open_dataset(path)
        self.assertFalse(path.exists())
