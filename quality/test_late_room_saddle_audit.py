import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from late_room_saddle_audit import adjacent, dominant, inspect


class LateRoomAudit(unittest.TestCase):
    def test_adjacency_uses_edge_not_corner(self):
        pred=np.array([[1,0,3],[0,2,3]],dtype=np.uint16)
        self.assertEqual(adjacent(pred),[(2,3)])

    def test_unknown_pixels_do_not_inflate_purity(self):
        truth=np.array([[4,0],[4,8]],dtype=np.uint16)
        pred=np.ones_like(truth)
        self.assertEqual(dominant(truth,pred,1),(4,.5))

    def test_marker_pair_screen_and_immutable_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            for n in ('case','run','archived'):
                (d/n).mkdir()
            pred=np.ones((11,24),np.uint16)
            pred[:,12:]=2
            cv2.imwrite(str(d/'case/truth.png'),pred)
            for n in ('run','archived'):
                cv2.imwrite(str(d/n/'prediction.png'),pred)
            (d/'run/geomlog').write_text('LATE start 1 5 5\nLATE start 2 18 5\nLATE extract 2 31 15\n')
            cv2.imwrite(str(d/'case/input.pgm'),np.full(pred.shape,255,np.uint8))
            rank=np.ones(pred.shape,np.uint8)
            cv2.imwrite(str(d/'run/rank.png'),rank)
            rows=inspect(d/'case',d/'run',d/'archived')
            self.assertTrue(rows[0]['connected'])
            self.assertIs(rows[0]['same_ref'],False)
            rank[:,12]=0
            rank[5,12]=1
            cv2.imwrite(str(d/'run/rank.png'),rank)
            self.assertFalse(inspect(d/'case',d/'run',d/'archived')[0]['connected'])
            pred[:,0]=0
            cv2.imwrite(str(d/'archived/prediction.png'),pred)
            with self.assertRaisesRegex(ValueError,'Observer mismatch'):
                inspect(d/'case',d/'run',d/'archived')


if __name__=="__main__":
    unittest.main()
