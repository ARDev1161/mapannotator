import unittest
import numpy as np
from zone_type_metrics import compare, summarize


class ZoneTypeMetricsTest(unittest.TestCase):
    def test_keeps_missed_references_and_rejects_wrong_type(self):
        truth=np.array([[1,1,2,2,3,3]])
        pred=np.array([[8,8,9,9,0,0]])
        rows=compare(truth,pred,{"1":"Room","2":"Passage","3":"Room"},
                     {8:"Room.StorageUtility",9:"Room"})
        s=summarize(rows)
        self.assertEqual(s["matched"],2)
        self.assertEqual(s["unmatched"],1)
        self.assertEqual(s["correct_major"],1)
        self.assertEqual(s["matched_accuracy"],.5)
        self.assertAlmostEqual(s["end_to_end_accuracy"],1/3)

    def test_exact_half_overlap_is_ambiguous(self):
        truth=np.array([[1,1,2,2]])
        pred=np.array([[9,9,9,9]])
        rows=compare(truth,pred,{"1":"Room","2":"Room"},{9:"Room"})
        self.assertFalse(any(r["match"] for r in rows))
