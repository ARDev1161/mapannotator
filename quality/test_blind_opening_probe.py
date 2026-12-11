import unittest

from blind_opening_probe import propose, score
from opening_fixture_probe import Fixture, fixture_matrix, render


class BlindOpeningTests(unittest.TestCase):
    def test_unrotated_two_doors_found_without_predicted_seam(self):
        case = Fixture("two_doors", .05, 0)
        result = score(case)
        self.assertEqual(result["hits"], 2)
        self.assertEqual(result["extra"], 0)
        self.assertEqual([c["cut"] for c in result["candidates"]], ["alternate"] * 2)

    def test_joint_openings_separate_two_door_rooms_not_furniture(self):
        for angle in [-32, 0, 17]:
            self.assertEqual(score(Fixture("two_doors", .05, angle))["joint"], "separates")
            self.assertEqual(score(Fixture("furniture", .05, angle))["joint"], "unresolved")

    def test_corners_and_closed_walls_are_not_doorways(self):
        for case in fixture_matrix():
            if case.kind in ("elbow", "closed_wall"):
                with self.subTest(case=case):
                    self.assertEqual(score(case)["candidates"], [])

    def test_deterministic_and_identical_occupancy_has_identical_result(self):
        for angle in [-32, 0, 17]:
            a = render(Fixture("wide_door", .05, angle))
            b = render(Fixture("same_occupancy", .05, angle))
            self.assertEqual(propose(*a), propose(*b))
            self.assertEqual(propose(*a), propose(*a))


if __name__ == "__main__":
    unittest.main()
