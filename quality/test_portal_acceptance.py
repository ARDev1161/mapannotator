import json
import unittest

from datasets import HERE
from portal_acceptance import assess, fixture


class PortalAcceptanceTest(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads((HERE/"portal_fixtures.json").read_text())
        self.cases = {c["id"]:c for c in self.spec["fixtures"]}

    def check(self, name, positions, mapping=None):
        spec, case = self.spec, self.cases[name]
        raw, truth = fixture(spec,case)
        r = spec["resolution_m"]
        rows = [(42,69,w,(x+.5)*r,(raw.shape[0]-y-.5)*r)
                for x,y,w in positions]
        match = {42:1,69:2} if mapping is None else mapping
        return assess(raw,truth,case["expected"],rows,match,r,spec["radius_m"],150)

    def test_matching_two_distinct_gaps(self):
        result = self.check("two_open",[(149.5,74,1.2),(149.5,149,1.6)])
        self.assertEqual((result["missing"],result["extra"]),([],[]))

    def test_duplicate_door_does_not_rescue_other_door(self):
        result = self.check("two_open",[(149.5,74,1.2),(149.5,74,1.2)])
        self.assertEqual((len(result["missing"]),len(result["extra"])),(1,1))

    def test_other_opening_cannot_rescue_local_narrow_door(self):
        result = self.check("one_open_one_too_narrow",[(149.5,74,1.2),(149.5,137,1.6)])
        self.assertEqual((result["missing"],result["extra"]),([],[1]))
        self.assertFalse(result["predicted"][1]["passes_local_disk_check"])

    def test_narrow_diagonal_and_wall_are_not_edges(self):
        for name in ("blocked_by_footprint","diagonal_only","solid_wall"):
            with self.subTest(name=name):
                self.assertEqual(self.check(name,[(149.5,108,2.0)])["extra"],[0])

    def test_room_mismatch_leaves_expected_portal_missing(self):
        result = self.check("open",[(149.5,109,1.6)], mapping={42:1})
        self.assertEqual((result["missing"],result["extra"]),([0],[0]))
