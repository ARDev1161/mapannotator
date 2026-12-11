import unittest
import numpy as np

from opening_fixture_probe import render, fixture_matrix, evaluate, observe, pose_sensitivity


class OpeningFixtureTest(unittest.TestCase):
    def test_matrix_is_deterministic(self):
        rows = evaluate()
        self.assertEqual(len(rows), 72)
        self.assertEqual(len({row["name"] for row in rows}), 72)
        self.assertEqual(rows, evaluate())

    def test_known_wide_or_offset_door_has_positive_continuity(self):
        for case in fixture_matrix():
            if case.kind not in ("wide_door", "offset_door"):
                continue
            result = observe(*render(case), case.angle_deg)
            self.assertTrue(result["wall_backed"], case)
            self.assertEqual(result["cut"], "disconnects", case)

    def test_l_shaped_elbow_is_not_door(self):
        for case in fixture_matrix():
            if case.kind != "elbow":
                continue
            result = observe(*render(case), case.angle_deg)
            self.assertFalse(result["wall_backed"], case)

    def test_unknown_is_not_occupied(self):
        for case in fixture_matrix():
            if case.kind != "unknown_shoulder":
                continue
            result = observe(*render(case), case.angle_deg)
            self.assertFalse(result["wall_backed"], case)

    def test_furniture_lookalike_requires_more_than_wall_shoulders(self):
        for case in fixture_matrix():
            if case.kind != "furniture":
                continue
            result = observe(*render(case), case.angle_deg)
            self.assertTrue(result["wall_backed"], case)
            self.assertEqual(result["cut"], "alternate", case)

    def test_equal_occupancy_cannot_distinguish_distinct_semantics(self):
        cases = fixture_matrix()
        for door, other in zip((c for c in cases if c.kind == "wide_door"),
                               (c for c in cases if c.kind == "same_occupancy")):
            np.testing.assert_array_equal(render(door)[0], render(other)[0])
            self.assertEqual(observe(*render(door),door.angle_deg),
                             observe(*render(other),other.angle_deg))

    def test_two_doors_and_furniture_are_both_locally_valid(self):
        for c in fixture_matrix():
            if c.kind not in ("two_doors", "closed_wall"):
                continue
            result=observe(*render(c),c.angle_deg)
            self.assertEqual(result["cut"], "alternate" if c.kind=="two_doors" else "center_blocked")

    def test_pose_sensitivity_report_is_serializable(self):
        import json
        rows=pose_sensitivity()
        self.assertEqual(len(rows),108)
        self.assertEqual(rows,json.loads(json.dumps(rows)))

    def test_export_references_keep_semantic_control_independent(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import cv2
        from opening_fixture_probe import export_cases

        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            export_cases(p)
            self.assertEqual(len(list(p.glob("*/input.pgm"))),63)
            a,b=(p/f"{k}@0.05m_+0deg" for k in ("wide_door","same_occupancy"))
            self.assertEqual((a/"input.pgm").read_bytes(),(b/"input.pgm").read_bytes())
            self.assertEqual(cv2.imread(str(a/"truth.png"),cv2.IMREAD_UNCHANGED).max(),2)
            self.assertEqual(cv2.imread(str(b/"truth.png"),cv2.IMREAD_UNCHANGED).max(),1)
