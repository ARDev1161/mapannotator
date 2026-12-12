import unittest

import numpy as np

from office_g_fallback_audit import counts, projection


class TestOfficeGFallbackAudit(unittest.TestCase):
    def test_projection_keeps_labels_and_uncovered_area(self):
        project = projection(['OFF crop 5 4 5 4 1 1 0'])
        crop = np.array([[32, 5], [0, 701]], dtype=np.uint16)
        projected = project(crop)
        self.assertEqual(counts(projected), {0: 17, 5: 1, 32: 1, 701: 1})
        np.testing.assert_array_equal(projected[1:3, 1:3], crop)

    def test_missing_projection_rejected(self):
        with self.assertRaises(ValueError):
            projection(['LATE start 2 11 12'])
