import math
import unittest

import numpy as np
from opening_fixture_probe import FREE, OCCUPIED, UNKNOWN, axes
from opening_clearance import assess
from blind_opening_probe import propose
from wall_trace_probe import trace_observer


def scene(angle=0, scale=.025):
    n = 2 * math.ceil(3 / scale) + 1
    u, v = np.broadcast_arrays(*axes((n, n), scale, angle))
    inside = (abs(u) < 2.5) & (abs(v) < 2.6)
    wall = abs(u) < .14
    return np.where(inside & ~wall, FREE, OCCUPIED).astype(np.uint8), u, v


def opening(raw, u, v, center, width):
    raw[(abs(u) < .14) & (abs(v-center) < width/2)] = FREE


def pose(angle, center=0, width=.85):
    a = math.radians(angle)
    return {"xy_m": [-math.sin(a)*center, math.cos(a)*center],
            "bearing_deg": angle, "width_m": width}


class ClearanceTest(unittest.TestCase):
    def test_two_nearby_doors_remain_distinct_in_clutter(self):
        for angle in (-34, 0, 28):
            with self.subTest(angle=angle):
                raw,u,v = scene(angle)
                for center in (-.75,.75):
                    opening(raw,u,v,center,.85)
                raw[(abs(u+.32)<.10)&(abs(v+.32)<.04)] = OCCUPIED
                out = assess(raw,.025,propose(raw,.025,observer=trace_observer),.30)
                self.assertEqual([r["traversable"] for r in out],[True,True])
                for center in (-.75,.75):
                    expected = pose(angle,center)["xy_m"]
                    self.assertEqual(sum(math.dist(r["candidate"]["xy_m"],expected)<.15
                                         for r in out),1)

    def test_narrow_gap_not_rescued_by_adjacent_opening(self):
        raw,u,v = scene(28)
        opening(raw,u,v,0,.16)
        opening(raw,u,v,.65,.80)
        out = assess(raw,.025,[pose(28,0,.16),pose(28,.65,.80)],.30)
        self.assertEqual([r["traversable"] for r in out],[False,True])

    def test_nominal_width_not_enough_when_unknown_blocks_far_side(self):
        raw,u,v = scene(-34)
        opening(raw,u,v,0,.90)
        raw[(abs(u-.28)<.08)&(abs(v)<.90)] = UNKNOWN
        self.assertFalse(assess(raw,.025,[pose(-34,width=.90)],.30)[0]["traversable"])

    def test_angle_offset_and_coarse_grid(self):
        raw,u,v = scene(23,.05)
        opening(raw,u,v,0,1.20)
        self.assertTrue(assess(raw,.05,[pose(16,.08,1.20)],.30)[0]["traversable"])

    def test_invalid_footprint_rejected(self):
        raw,_,_ = scene()
        for radius in (0,-.1,float("nan")):
            with self.assertRaises(ValueError):
                assess(raw,.025,[],radius)
