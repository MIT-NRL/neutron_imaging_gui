"""Recipe mapping and detector-frame previews for the scientific workspace."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile

from neutron_imaging_gui.live_backend import checkpoint_storage_estimate, make_recipe, preview_for_roi
from neutron_imaging_gui.workspace_model import default_session
from neutron_imaging_tools.workflow import default_recipe, validate_recipe


class PreparationRecipeTests(unittest.TestCase):
    def setUp(self):
        self.session = default_session()
        self.session["demo"] = False
        self.session["pipeline"].update(
            outliers=False, dose=False, ring_method="None", denoising="None"
        )
        self.options = {
            "binning": [2, 3],
            "angle_source": "metadata",
            "output_dir": "/tmp/imaging-run",
        }

    def test_active_legacy_filter_keeps_implicit_shared_calibration(self):
        original = default_recipe()
        original["preparation"]["outliers"].update(enabled=True)
        original["preparation"]["outliers"].pop("threshold_mode", None)
        self.session["scientific_recipe"] = original
        self.session["pipeline"].update(outliers=True, raw_filter={"threshold_mode": "shared"})
        self.assertNotIn("threshold_mode", make_recipe(self.session, self.options)["preparation"]["outliers"])
        self.session["pipeline"]["raw_filter"]["threshold_mode"] = "per_image"
        self.assertEqual(make_recipe(self.session, self.options)["preparation"]["outliers"]["threshold_mode"], "per_image")

    def test_white_alignment_settings_round_trip_and_disable(self):
        import json
        config = {"method": "defect_minimum", "points_yx": [[12, 18]],
                  "projection_index": 0, "half": 8, "smooth_sigma": 2.,
                  "subpixel": True, "shift_mode": "fourier"}
        self.session["pipeline"].update(white_alignment_enabled=True,
                                         white_alignment_text=json.dumps(config))
        recipe = make_recipe(self.session, self.options)
        self.assertEqual(recipe["preparation"]["white_alignment"], config)
        self.session["scientific_recipe"] = recipe
        self.assertEqual(make_recipe(self.session, self.options)["preparation"]["white_alignment"], config)
        self.session["pipeline"]["white_alignment_enabled"] = False
        self.assertIsNone(make_recipe(self.session, self.options)["preparation"]["white_alignment"])

    def test_raw_and_normalized_filter_controls_are_independent(self):
        self.session["pipeline"].update(
            outliers=True,
            raw_filter={
                "enabled": True,
                "backend": "auto",
                "dif": 50.0,
                "size": 5,
                "symmetric": True,
            },
            normalized_filter={
                "enabled": True,
                "backend": "scipy",
                "dif": 0.1,
                "size": 3,
                "symmetric": False,
            },
            advanced_settings={"outliers": {"backend": "tomopy", "size": 7}},
        )
        recipe = make_recipe(self.session, self.options)
        raw = recipe["preparation"]["outliers"]
        normalized = recipe["preparation"]["normalized_outliers"]
        self.assertEqual((raw["backend"], raw["dif"], raw["size"]), ("auto", 50.0, 5))
        self.assertEqual(
            (normalized["backend"], normalized["dif"], normalized["size"]), ("scipy", 0.1, 3)
        )
        self.assertFalse(normalized["symmetric"])
        self.session["pipeline"]["outliers"] = False
        recipe = make_recipe(self.session, self.options)
        self.assertFalse(recipe["preparation"]["outliers"]["enabled"])
        self.assertTrue(recipe["preparation"]["normalized_outliers"]["enabled"])
        self.assertTrue(self.session["pipeline"]["raw_filter"]["enabled"])

    def test_disabled_controls_preserve_legacy_checkpoint_configuration(self):
        original = default_recipe()
        original["preparation"].pop("normalized_outliers", None)
        original["preparation"].pop("reference_params", None)
        original["preparation"]["outliers"] = {
            "enabled": False,
            "method": "median",
            "threshold": 17.0,
            "size": 3,
        }
        self.session["scientific_recipe"] = deepcopy(original)
        self.session["pipeline"].update(
            raw_filter={"enabled": False, "backend": "auto", "size": 5},
            normalized_filter={"enabled": False, "backend": "scipy", "dif": 0.02},
        )
        recipe = make_recipe(self.session, self.options)
        self.assertEqual(recipe["preparation"], validate_recipe(original)["preparation"])

    def test_disabling_dose_clears_previously_saved_roi(self):
        original = default_recipe()
        original["preparation"]["dose_roi"] = [1, 4, 2, 5]
        self.session["scientific_recipe"] = original
        recipe = make_recipe(self.session, self.options)
        self.assertIsNone(recipe["preparation"]["dose_roi"])
        self.assertEqual(original["preparation"]["dose_roi"], [1, 4, 2, 5])

    def test_merge_parameters_are_retained_in_recipe(self):
        self.session["pipeline"]["advanced_settings"] = {
            "reference_params": {"local_window": 7, "bright_clip_sigma": 4.0}
        }
        recipe = make_recipe(self.session, self.options)
        self.assertEqual(recipe["preparation"]["reference_method"], "mad_adaptive")
        self.assertEqual(
            recipe["preparation"]["reference_params"], {"local_window": 7, "bright_clip_sigma": 4.0}
        )

    def test_retired_interpolation_settings_do_not_enable_a_fallback(self):
        original = default_recipe()
        original["preparation"]["bad_pixels"] = {"method": "interpolate"}
        self.session["scientific_recipe"] = original
        self.session["pipeline"].update(
            bad_pixel_policy="Repair isolated pixels",
            advanced_settings={"bad_pixels": {"radius": 3, "max_fraction": 0.0001}},
        )
        self.assertNotIn("bad_pixels", make_recipe(self.session, self.options)["preparation"])

    def test_roi_preview_uses_exact_crop_and_binning_before_preparation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "projection.tif"
            raw = np.arange(8 * 12, dtype=np.uint16).reshape(8, 12)
            tifffile.imwrite(path, raw)
            self.session["sources"]["projections"] = [str(path)]
            self.options["crop"] = [2, 8, 3, 12]
            recipe = make_recipe(self.session, self.options)
            preview = preview_for_roi(recipe)
            expected = raw[2:8, 3:12].reshape(3, 2, 3, 3).mean(axis=(1, 3))
            np.testing.assert_array_equal(preview["image"], expected)
            self.assertEqual(preview["image"].shape, (3, 3))
            self.assertEqual(preview["loading"], recipe["loading"])
            self.assertEqual(preview["domain"], "raw_counts")
            self.assertFalse((Path(folder) / "checkpoints").exists())
            np.testing.assert_array_equal(tifffile.imread(path), raw)

    def test_storage_estimate_uses_selected_projections_and_persisted_stages(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            paths = [root / f"projection-{i}.tif" for i in range(7)]
            tifffile.imwrite(paths[0], np.ones((13, 23), np.uint16))
            self.session["sources"]["projections"] = list(map(str, paths))
            self.session["pipeline"].update(outliers=True, normalized_filter={"enabled": True})
            self.session["reconstruction"].update(backend="LEAP", method="FBP", z_range=[1, 4])
            self.options.update(crop=[1, 12, 2, 21], projection_stride=2, max_projections=3,
                                output_dir=str(root / "nested" / "run"))
            recipe = make_recipe(self.session, self.options)
            report = checkpoint_storage_estimate(recipe)
            self.assertEqual(report["shape"], (3, 5, 6))
            striped_recipe = deepcopy(recipe)
            striped_recipe["preparation"]["ring_method"] = "sorting"
            self.assertEqual(checkpoint_storage_estimate(striped_recipe)["optional_striped_bytes"], 384)
            self.assertEqual(report["prepare_ram_bytes"], max(report["prepare_stage_ram"].values()))
            self.assertGreater(report["prepare_ram_bytes"], 0)
            self.assertEqual(report["attenuation_ram_bytes"], 1024**3 + 12 * 5 * 6 * 4)
            self.assertEqual(report["preparation"], {
                "Merged white and dark": 240, "Filtered white and dark": 240,
                "Normalized projections": 384, "Filtered normalized projections": 384,
                "Preprocessed projections": 384, "Attenuation projections": 384,
            })
            self.assertEqual(report["reconstruction"], {
                "Resume slabs": 432, "Assembled volume": 432,
            })
            self.assertGreater(report["output_free_bytes"], 0)
            self.assertFalse((root / "nested").exists())
            paths[0].unlink()
            offline = checkpoint_storage_estimate(recipe, prepared_shape=report["shape"])
            self.assertEqual(report["preparation"], offline["preparation"])
            self.assertIsNone(offline["prepare_ram_bytes"])


if __name__ == "__main__":
    unittest.main()
