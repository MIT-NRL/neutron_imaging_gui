"""Independent ray positions for signed detector roll and rotation-center tests."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from neutron_imaging_gui.live_backend import estimate_dataset_geometry
from neutron_imaging_gui.tomography import run_tomopy_trial


def attenuation_phantom(angles, shape, center, roll):
    """Project unequal Gaussian cylinders onto a physically rotated 2:3 detector."""
    height, width = shape
    y, x = np.indices(shape)
    radians = np.deg2rad(roll)
    across_axis = (x - center) * np.cos(radians) - 1.5 * (y - (height - 1) / 2) * np.sin(radians)
    data = np.zeros((len(angles), height, width), dtype=np.float32)
    theta = np.deg2rad(angles)[:, None, None]
    for cx, cy, sigma, amplitude in ((-14.5, 7.5, 2.5, .7), (11, -8, 5.5, .35), (2.5, 13.5, 1.5, .25)):
        position = cx * np.cos(theta) + cy * np.sin(theta)
        data += amplitude * np.exp(-.5 * ((across_axis - position) / sigma) ** 2)
    return data


class GeometryCalibrationTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("leapctype"), "LEAP optional")
    def test_leap_pairs_recover_physical_roll_and_exact_integer_center(self):
        angles = np.arange(0., 360., 10.)
        for center, roll in ((66.55, -3.), (66.55, 3.), (61., 0.)):
            with self.subTest(center=center, roll=roll), tempfile.TemporaryDirectory() as folder:
                data = np.exp(-attenuation_phantom(angles, (48, 123), center, roll))
                handle = SimpleNamespace(angles_deg=angles, shape=data.shape,
                                         projection=data.__getitem__, pixel_size_mm=.16,
                                         summary={"pixel_height_mm": .24})
                with mock.patch("neutron_imaging_gui.live_backend.open_dataset", return_value=handle):
                    result = estimate_dataset_geometry(folder, "leap", {"center": 61.})
                    self.assertAlmostEqual(result["center"], center, delta=.1)
                    self.assertAlmostEqual(result["roll_deg"], roll, delta=.12)
                    self.assertEqual(len(result["pair_measurements"]), 5)

    @unittest.skipUnless(importlib.util.find_spec("leapctype"), "LEAP optional")
    def test_leap_refuses_insufficient_ram_angles_and_roll_range(self):
        angles = np.arange(0., 360., 10.)
        data = np.exp(-attenuation_phantom(angles, (48, 123), 61., 7.))
        handle = SimpleNamespace(angles_deg=angles, shape=data.shape, projection=data.__getitem__,
                                 pixel_size_mm=.16, summary={"pixel_height_mm": .24})
        with tempfile.TemporaryDirectory() as folder, mock.patch(
            "neutron_imaging_gui.live_backend.open_dataset", return_value=handle
        ):
            with self.assertRaises(MemoryError):
                estimate_dataset_geometry(folder, "leap", {"memory_gb": 1e-6})
            with self.assertRaisesRegex(ValueError, "roll search"):
                estimate_dataset_geometry(folder, "leap", {})
            handle.angles_deg = angles / 4
            with self.assertRaisesRegex(ValueError, "opposite"):
                estimate_dataset_geometry(folder, "leap", {})

    def test_conjugate_estimators_recover_signed_physical_roll(self):
        angles = np.arange(0., 360., 10.)
        for method, roll in (("consensus", -3.), ("phase_correlation", 3.)):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as folder:
                center = 66.55
                data = np.exp(-attenuation_phantom(angles, (48, 123), center, roll))
                handle = SimpleNamespace(angles_deg=angles, shape=data.shape, projection=data.__getitem__,
                                         pixel_size_mm=.16, summary={"pixel_height_mm": .24})
                with mock.patch("neutron_imaging_gui.live_backend.open_dataset", return_value=handle):
                    result = estimate_dataset_geometry(folder, method, {"center": 61.})
                self.assertAlmostEqual(result["center"], center, delta=.05)
                self.assertAlmostEqual(result["roll_deg"], roll, delta=.1)
                self.assertEqual(result["reference_row"], 23.5)
                for first, second in result["pair_projection_indices"]:
                    self.assertAlmostEqual((angles[second] - angles[first]) % 360., 180.)
                self.assertTrue((Path(folder) / "measured-geometry.json").is_file())

    def test_stack_and_sinogram_estimators_reject_low_memory_before_reads(self):
        angles = np.arange(0., 360., 10.)
        handle = SimpleNamespace(angles_deg=angles, shape=(len(angles), 1024, 2048),
                                 projection=mock.Mock(), sinogram=mock.Mock())
        with tempfile.TemporaryDirectory() as folder, mock.patch(
            "neutron_imaging_gui.live_backend.open_dataset", return_value=handle
        ):
            for method in ("consensus", "phase_correlation", "vo"):
                with self.subTest(method=method), self.assertRaises(MemoryError):
                    estimate_dataset_geometry(folder, method, {"memory_gb": 1e-3})
        handle.projection.assert_not_called()
        handle.sinogram.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("tomopy"), "TomoPy optional")
    def test_unbudgeted_geometry_still_respects_allocation_headroom(self):
        handle = SimpleNamespace(angles_deg=np.arange(360.), shape=(360, 48, 123), sinogram=mock.Mock())
        with tempfile.TemporaryDirectory() as folder, mock.patch(
            "neutron_imaging_gui.live_backend.open_dataset", return_value=handle
        ), mock.patch("neutron_imaging_tools.resources.detect_local_limits",
                      return_value={"memory_bytes": 1024**2}):
            with self.assertRaisesRegex(MemoryError, "1.00 MiB available"):
                estimate_dataset_geometry(folder, "vo", {})
        handle.sinogram.assert_not_called()

    @mock.patch("neutron_imaging_tools.preparation_memory.process_resident_bytes", return_value=2 * 1024**3)
    def test_vo_reads_central_sinograms_and_retains_roll(self, _resident):
        angles = np.arange(0., 360., 1.5)
        center = 66.55
        data = np.exp(-attenuation_phantom(angles, (48, 123), center, 3.))
        rows = []

        def read_row(row):
            rows.append(row)
            return data[:, row, :]

        handle = SimpleNamespace(angles_deg=angles, shape=data.shape, sinogram=read_row,
                                 pixel_size_mm=.16, summary={"pixel_height_mm": .24})
        with tempfile.TemporaryDirectory() as folder, mock.patch(
            "neutron_imaging_gui.live_backend.open_dataset", return_value=handle
        ):
            result = estimate_dataset_geometry(folder, "vo", {"center": 61., "roll": -.73})
        self.assertAlmostEqual(result["center"], center, delta=.35)
        self.assertEqual(rows, list(range(19, 29)))
        self.assertEqual(result["selected_projection_indices"], list(range(120)))
        self.assertEqual(result["reference_row"], 23.5)
        self.assertFalse(result["tilt_estimated"])
        self.assertEqual(result["roll_deg"], -.73)

    @unittest.skipUnless(importlib.util.find_spec("tomopy"), "TomoPy optional")
    def test_independent_half_turns_reconstruct_consistently_in_each_cpu_kernel(self):
        angles = np.arange(360., dtype=np.float32)
        center = 50.3
        for width in (95, 96):
            data = attenuation_phantom(angles, (1, width), center, 0.)
            for method, tolerance in (("gridrec", .01), ("fbp", .05), ("sirt", .12)):
                with self.subTest(width=width, method=method):
                    images = []
                    for block in (slice(0, 180), slice(180, 360)):
                        acquisition = SimpleNamespace(projections=data[block], angles=angles[block])
                        result = run_tomopy_trial(SimpleNamespace(data=acquisition), method=method,
                                                  center=center, ncore=1, num_iter=15)
                        images.append(result.image[20:-20, 20:-20])
                    error = np.linalg.norm(images[0] - images[1]) / np.linalg.norm(images[0])
                    self.assertLess(error, tolerance)
