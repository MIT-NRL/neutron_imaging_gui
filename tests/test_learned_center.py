"""Coordinate, selection and recipe checks for the optional scored center sweep."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from neutron_imaging_tools.workflow import default_recipe, validate_recipe
from scipy.ndimage import shift
from skimage.transform import radon

from neutron_imaging_gui import learned_center


class LearnedCenterTests(unittest.TestCase):
    def test_increasing_and_decreasing_half_turns_drop_redundant_views(self):
        for direction in (-1, 1):
            angles = direction * np.arange(10.0, 371.0, 1.0)
            indices = learned_center.half_turn_indices(angles)
            np.testing.assert_array_equal(indices, np.arange(180))
        with self.assertRaisesRegex(ValueError, "coverage"):
            learned_center.half_turn_indices(np.arange(90.0))
        with self.assertRaisesRegex(ValueError, "uniform"):
            learned_center.half_turn_indices([0, 1, 2, 9, 14])

    def test_detector_column_coordinates_of_fbp_candidates(self):
        # An independent phantom-error oracle selects among actual FBP slices.
        for width in (63, 64):
            yy, xx = np.indices((width, width))
            phantom = ((xx - 21) ** 2 / 16 + (yy - 27) ** 2 / 36 < 1).astype(np.float32)
            angles = np.arange(180.0)
            truth = width // 2 - 2
            projection = shift(
                radon(phantom, theta=angles, circle=True).T, (0, -2), order=1, mode="constant"
            )
            transmission = np.exp(-projection * 0.05)
            handle = SimpleNamespace(
                shape=(180, 4, width),
                angles_deg=angles,
                sinogram=lambda row, projection_slice, data=transmission: data[projection_slice],
            )

            def compare(images, *_args, phantom=phantom):
                errors = np.mean((images - 0.05 * phantom) ** 2, axis=(1, 2))
                return {"scores": (1 - errors / errors.max()).tolist(), "versions": {}}

            with (
                self.subTest(width=width),
                patch.object(learned_center, "_infer", side_effect=compare),
                patch("neutron_imaging_tools.preparation_memory.preparation_available_bytes", return_value=3 * 1024**3),
            ):
                result = learned_center.estimate(handle, {"center": width // 2, "roll": 2.3})
                self.assertEqual(result["center"], truth)
                self.assertEqual(result["reference_row"], 1.5)
                self.assertEqual(result["sinogram_rows"], [1, 2])
                self.assertEqual(result["roll_deg"], 2.3)
                self.assertFalse(result["tilt_estimated"])

    def test_refuses_low_runtime_headroom_before_loading_model_or_sinogram(self):
        with patch("neutron_imaging_tools.preparation_memory.preparation_available_bytes", return_value=1024**3):
            with self.assertRaisesRegex(MemoryError, "2.5 GiB of additional RAM"):
                learned_center.estimate(SimpleNamespace(), {"memory_gb": 8})

    def test_job_replay_requires_only_explicit_center(self):
        recipe = default_recipe()
        recipe["geometry"].update(estimator="learned", center=14.5)
        with patch.object(learned_center, "available", return_value=False):
            self.assertEqual(validate_recipe(recipe)["geometry"]["center"], 14.5)
        recipe["geometry"]["center"] = None
        with self.assertRaisesRegex(ValueError, "explicit center"):
            validate_recipe(recipe)
