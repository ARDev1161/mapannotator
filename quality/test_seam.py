import unittest
import numpy as np
from seam_ab import union
from seam import interfaces, inspect, end_support


class SeamTest(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((60, 60), 255, np.uint8)
        self.pred = np.zeros((60, 60), np.uint16)
        self.pred[20:40, 20:30] = 11
        self.pred[20:40, 30:40] = 97
        self.xy = interfaces(self.pred)[11, 97]

    def test_same_raster_cannot_disambiguate_two_reference_interpretations(self):
        single = np.where(self.pred, 3, 0)
        a = inspect(self.raw, self.pred, single, .05)[0]
        b = inspect(self.raw, self.pred, self.pred, .05)[0]
        self.assertEqual(a["support"], [0., 0.])
        self.assertEqual(a["support"], b["support"])
        self.assertTrue(a["no_supported_end"] and b["no_supported_end"])
        self.assertIs(a["same_ref"], True)
        self.assertIs(b["same_ref"], False)

    def test_longitudinal_occupied_wall_not_one_pixel(self):
        self.raw[10:20, 30] = 0
        self.raw[40, 30] = 0
        self.assertEqual(end_support(self.raw, self.xy, .05), [1., 1/6])
        self.assertFalse(inspect(self.raw, self.pred, self.pred, .05)[0]["no_supported_end"])

    def test_unknown_not_absence_and_grid_edges_not_corners(self):
        self.raw[11:20, :] = 205
        self.assertEqual(end_support(self.raw, self.xy, .05), [None, 0.])
        pred = np.array([[2, 0], [0, 3]])
        self.assertEqual(interfaces(pred), {})

    def test_transitive_union_is_deterministic_and_keeps_free_space(self):
        pred = np.array([[0, 11, 31, 97, 101]], dtype=np.uint16)
        pairs = [(31, 97), (31, 11)]
        expected = [[0, 11, 11, 11, 101]]
        self.assertEqual(union(pred, pairs).tolist(), expected)
        self.assertEqual(union(pred, pairs[::-1]).tolist(), expected)
        self.assertEqual(pred.tolist(), [[0, 11, 31, 97, 101]])

    def test_bent_pair_is_ineligible(self):
        xy = np.array([(i, 15) for i in range(15, 30)] + [(15, i) for i in range(16, 30)])
        self.assertIsNone(end_support(self.raw, xy, .05))


if __name__ == '__main__':
    unittest.main()
