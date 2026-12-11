"""Controlled original-occupancy witness cases, including semantic ambiguity."""

import unittest
import numpy as np

from wall_witness import audit_pair


class WallWitnessTest(unittest.TestCase):
    def setUp(self):
        self.raw = np.zeros((74, 100), np.uint8)
        self.raw[4:-4, 4:-4] = 255
        self.pred = np.ones(self.raw.shape, np.uint16)
        self.pred[37:, :] = 2
        self.raw[36:39, :45] = 0
        self.raw[36:39, 55:] = 0

    def check(self, status):
        raw = self.raw.copy()
        pred = self.pred.copy()
        self.assertEqual(audit_pair(raw, pred, (1, 2), 0.05)["status"], status)
        np.testing.assert_array_equal(self.raw, raw)
        np.testing.assert_array_equal(self.pred, pred)

    def test_single_walled_opening(self):
        self.check("single_cut_separates")

    def test_two_openings_are_not_a_single_cut(self):
        self.raw[36:39, 20:30] = 255
        self.check("alternate_route")

    def test_unknown_is_neither_opening_nor_wall_anchor(self):
        self.raw[36:39, :45] = 205
        self.check("no_local_witness")

    def test_open_space_is_not_a_wall(self):
        self.raw[36:39, 4:-4] = 255
        self.check("no_local_witness")

    def test_separation_cannot_establish_semantic_truth(self):
        from evaluate import score

        open_cells = self.raw >= 250
        two_rooms = np.where(open_cells, self.pred, 0)
        one_room = open_cells.astype(np.uint16)
        evidence = audit_pair(self.raw, self.pred, (1, 2), 0.05)
        self.assertEqual(evidence["status"], "single_cut_separates")
        self.assertEqual(score(self.raw, two_rooms, two_rooms)[0]["miou"], 1)
        self.assertLess(score(self.raw, one_room, two_rooms)[0]["miou"], 0.6)

    def test_parallel_corridor_is_not_a_local_minimum(self):
        self.raw[:, :45] = 0
        self.raw[:, 55:] = 0
        self.check("no_local_witness")


if __name__ == "__main__":
    unittest.main()
