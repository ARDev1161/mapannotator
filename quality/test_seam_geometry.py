"""Structural invariants for the evaluator-only room seam probe."""

import unittest
import numpy as np
from seam_geometry import measure
from seam_merge_probe import screen, merged


class SeamGeometryTest(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((40, 50), 255, np.uint8)
        self.truth = np.ones(self.raw.shape, np.uint16)
        self.pred = self.truth.copy()
        self.pred[:, 25:] = 2

    def test_shared_face_and_distinct_components(self):
        self.assertEqual(
            [e["faces"] for e in measure(self.raw, self.pred, self.truth)["edges"]],
            [40],
        )
        self.raw[13:27, 24:26] = 205
        self.assertEqual(
            [e["faces"] for e in measure(self.raw, self.pred, self.truth)["edges"]],
            [13, 13],
        )
        self.raw[:, 24:26] = 0
        self.assertEqual(measure(self.raw, self.pred, self.truth)["edges"], [])

    def test_corner_does_not_share_face(self):
        pred = np.zeros_like(self.pred)
        pred[5, 5], pred[6, 6] = 1, 2
        self.assertEqual(measure(self.raw, pred, self.truth)["edges"], [])

    def test_rules_do_not_use_reference_ids(self):
        edge = {
            "pair": [1, 2],
            "truth_pair": [1, None],
            "tortuosity": 3,
            "normalized_length": 4,
        }
        self.assertEqual(screen([edge]), screen([{**edge, "truth_pair": [1, 2]}]))
        out = merged(self.pred, screen([edge]))
        np.testing.assert_array_equal(out, self.truth)
        self.assertEqual(set(np.unique(self.pred)), {1, 2})


if __name__ == "__main__":
    unittest.main()
