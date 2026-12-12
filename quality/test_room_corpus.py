import unittest

import numpy as np

from room_corpus import classify, meets_gate


class RoomCorpusTest(unittest.TestCase):
    def test_singletons_stay_in_denominator(self):
        truth = np.array([[1,2,2],[0,2,2]],dtype=np.uint16)
        result = classify(truth,{"1":0.0,"2":.9})
        self.assertEqual(result["one_pixel"]["rooms"],1)
        self.assertEqual(result["one_pixel"]["missed"],1)
        self.assertEqual(result["2_to_5"]["sum_iou"], .9)
        with self.assertRaises(ValueError):
            classify(truth,{"2":.9})

    def test_room_only_gate_never_reads_portals(self):
        row = dict(status="ok",miou=.90,min_room_iou=.75,coverage=.98,missed_rooms=0,
                   split_excess=0,merge_excess=0,overlap_pixels=0,exact_label_determinism=True,
                   pred_zones=3,truth_zones=3,graph_f1=0.)
        self.assertTrue(meets_gate(row))
        self.assertFalse(meets_gate({**row,"missed_rooms":1}))
        self.assertFalse(meets_gate({**row,"min_room_iou":.749}))
        self.assertFalse(meets_gate({**row,"pred_zones":4}))
        self.assertIs(meets_gate({**row,"exact_label_determinism":None}),False)
