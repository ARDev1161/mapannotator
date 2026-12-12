import unittest

import numpy as np

from denoise_area_ab import config_with_area_off, pixel_changes


class DenoiseAreaAuditTest(unittest.TestCase):
    def test_only_obstacle_area_is_disabled(self):
        raw = "resolution: 0.05\nsegmentation:\n  max_iter: 31\n"
        self.assertEqual(config_with_area_off(raw), raw + "denoise:\n  comp_out_min_area_m2: 0.0\n")
        with self.assertRaises(ValueError):
            config_with_area_off(raw + "denoise: {}\n")

    def test_delta_uses_aligned_rank_and_keeps_both_directions(self):
        on = np.array([[255, 0], [0, 255]], dtype=np.uint8)
        off = np.array([[0, 0], [255, 255]], dtype=np.uint8)
        self.assertEqual(pixel_changes(on, off), {"opened": 1, "closed": 1})
        with self.assertRaises(ValueError):
            pixel_changes(on, off[:, :1])
        with self.assertRaises(ValueError):
            pixel_changes(on, np.full((2, 2), 127, dtype=np.uint8))
