import unittest

import numpy as np

from neutron_imaging_gui.reconstruction_plan import GIB, deskew_bounds, plan_reconstruction
from neutron_imaging_tools.advanced import correct_detector_roll


class ReconstructionPlanTests(unittest.TestCase):
    def test_deskew_bounds_match_backend_with_anisotropy_and_both_roll_signs(self):
        for h, w in [(24, 41), (61, 52), (3, 3)]:
            for roll in [-5, 0, 17]:
                with self.subTest(shape=(h, w), roll=roll):
                    image = np.ones((1, h, w), np.float32)
                    output, meta = correct_detector_roll(image, roll, pixel_width=0.17,
                                                         pixel_height=0.09, crop=True)
                    y0, x0 = meta["crop_offset"]
                    self.assertEqual(
                        deskew_bounds((h, w), roll, 0.17, 0.09),
                        (y0, y0 + output.shape[1], x0, x0 + output.shape[2]),
                    )

    def test_suggestion_accounts_for_host_device_tilt_padding_and_redo(self):
        kwargs = dict(depth=320, slices=24, padding=4, method="RWLS + TV",
                      model_roll=0, pixel_aspect=1, ram_bytes=20*GIB, vram_bytes=40*GIB)
        def plan(**changes):
            return plan_reconstruction((961, 800, 1600), **{**kwargs, **changes})

        base = plan()
        self.assertEqual(base.suggested_slices, 32)
        self.assertEqual(base.blocks, 14)
        self.assertGreater(plan(model_roll=4).detector_rows, base.detector_rows)
        self.assertGreater(plan(padding=12).ram_bytes, base.ram_bytes)
        self.assertGreater(base.ram_bytes, plan(method="FBP").ram_bytes)
        self.assertGreater(base.vram_bytes, plan(method="FBP").vram_bytes)
        self.assertLess(plan(vram_bytes=3*GIB).suggested_slices, 32)
        self.assertLess(plan(ram_bytes=3*GIB).suggested_slices, 32)
        self.assertIsNone(plan(ram_bytes=GIB).suggested_slices)
        self.assertEqual(plan(seconds_per_slice=12).suggested_slices, 5)
        self.assertEqual(plan(depth=2).suggested_slices, 2)
        self.assertEqual(plan(method="FBP").suggested_slices, 320)
        self.assertLess(plan(method="FBP", vram_bytes=4*GIB).suggested_slices, 320)
