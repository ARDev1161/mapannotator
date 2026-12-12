"""Independent thin/ragged wall controls; no candidate ground truth on the blind path."""
import math
import unittest

import numpy as np

from blind_opening_probe import propose
from opening_fixture_probe import FREE, OCCUPIED, UNKNOWN, axes
from wall_trace_probe import trace_observer as observe


def raster(kind, angle, resolution):
    n = 2 * math.ceil(4.5 / resolution) + 1
    u, v = axes((n, n), resolution, angle)
    inside = (abs(u) < 3.3) & (abs(v) < 3.6)
    wall = (abs(u) <= .60 * resolution) & (abs(v) >= .75)
    raw = np.where(inside & ~wall, FREE, OCCUPIED).astype(np.uint8)
    if kind in ("broken", "unknown"):
        missing = inside & wall & (v > .90) & (v < 1.14)
        raw[missing] = UNKNOWN if kind == "unknown" else FREE
    elif kind == "closed":
        raw[inside & (abs(u) <= .60 * resolution)] = OCCUPIED
    return raw


class ThinTraceTest(unittest.TestCase):
    def test_known_pose_recovers_thin_wall(self):
        for angle, resolution in ((-37, .04), (13, .065), (47, .04)):
            with self.subTest(angle=angle, resolution=resolution):
                r = observe(raster("thin", angle, resolution), resolution, angle)
                self.assertTrue(r["wall_backed"])
                self.assertEqual(r["cut"], "disconnects")

    def test_trace_does_not_bridge_missing_or_unknown_cells(self):
        for kind in ("broken", "unknown", "closed"):
            with self.subTest(kind=kind):
                self.assertFalse(observe(raster(kind, -37, .04), .04, -37)["wall_backed"])

    def test_blind_thin_wall_and_closed_control(self):
        raw = raster("thin", -37, .04)
        result = propose(raw, .04, observer=observe)
        self.assertTrue(any(math.hypot(*r["xy_m"]) <= .22 for r in result))
        self.assertEqual(propose(raster("closed", -37, .04), .04, observer=observe), [])
