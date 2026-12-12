import math
import unittest

import numpy as np

from blind_opening_probe import angle_distance, propose
from jamb_probe import observe_jamb
from opening_fixture_probe import FREE, OCCUPIED, UNKNOWN, axes
from wall_trace_probe import trace_observer


def layout(angle, scale, style="divider"):
    """Two different rooms opening onto one corridor; furniture is not a divider."""
    n=2*math.ceil(4/scale)+1
    u,v=np.broadcast_arrays(*axes((n,n),scale,angle))
    inside=(abs(u)<3.) & (abs(v)<3.5)
    holes=((abs(v-.65)<.49) | (abs(v+.65)<.49))
    wall=(abs(u)<.09)&~holes
    divider=(u<=.09)&(abs(v)<.08)
    if style=="furniture":
        wall &= abs(v)<1.95
        divider &= u>-.95
    if style=="unknown":
        return np.where(inside&divider,UNKNOWN,
                        np.where(inside&~wall,FREE,OCCUPIED)).astype(np.uint8)
    if style=="closed":
        wall = abs(u)<.09
    return np.where(inside&~(wall|divider),FREE,OCCUPIED).astype(np.uint8)


def target(a,v):
    a=math.radians(a)
    return (-math.sin(a)*v,math.cos(a)*v)


def matched(candidates,angle,v):
    return [r for r in candidates if math.dist(r["xy_m"],target(angle,v))<=.16
            and angle_distance(r["bearing_deg"],angle)<=15]


class JambControls(unittest.TestCase):
    def test_short_return_recovers_both_close_doors_blind(self):
        for angle in (-29,0,37):
            for scale in (.025,.05):
                with self.subTest(angle=angle,scale=scale):
                    raw=layout(angle,scale)
                    old=propose(raw,scale,observer=trace_observer)
                    new=propose(raw,scale,observer=observe_jamb)
                    self.assertEqual(sum(len(matched(old,angle,v)) for v in (-.65,.65)),0)
                    self.assertEqual([len(matched(new,angle,v)) for v in (-.65,.65)],[1,1])
                    self.assertEqual(len(new),2)

    def test_furniture_return_has_no_new_admissions(self):
        for angle in (-29,0,37):
            raw=layout(angle,.025,"furniture")
            for v in (-.65,.65):
                self.assertFalse(observe_jamb(raw,.025,angle,offset_xy_m=target(angle,v))["wall_backed"])
            self.assertFalse(any(row.get("short_return_admitted") for row in
                                 propose(raw,.025,observer=observe_jamb)))

    def test_closed_and_unknown_do_not_gain_wall_evidence(self):
        for style in ("closed","unknown"):
            raw=layout(0,.025,style)
            for v in (-.65,.65):
                self.assertFalse(observe_jamb(raw,.025,0,offset_xy_m=target(0,v))["wall_backed"])
