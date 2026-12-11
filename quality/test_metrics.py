import unittest
import numpy as np
from evaluate import score, edges

class MetricsTest(unittest.TestCase):
    def setUp(self):
        self.truth=np.zeros((12,16),np.uint16)
        self.truth[1:11,1:8]=1
        self.truth[1:11,8:15]=2
        self.raw=np.where(self.truth,255,0).astype(np.uint8)
    def test_permuted_ids(self):
        pred=np.where(self.truth==1,22,np.where(self.truth==2,9,0)).astype(np.uint16)
        s,m=score(self.raw,self.truth,pred)
        self.assertEqual(s["miou"],1)
        self.assertEqual(s["boundary_f1"],1)
        self.assertEqual(m,{22:1,9:2})
        self.assertEqual(edges(self.truth),{(1,2)})
    def test_merge(self):
        s,_=score(self.raw,self.truth,(self.truth>0).astype(np.uint16))
        self.assertEqual(s["merge_excess"],1)
        self.assertLess(s["miou"],.5)
    def test_empty(self):
        s,_=score(self.raw,self.truth,np.zeros_like(self.truth))
        self.assertEqual(s["coverage"],0)
        self.assertEqual(s["miou"],0)
    def test_leak(self):
        pred=self.truth.copy(); pred[0,:]=1
        s,_=score(self.raw,self.truth,pred)
        self.assertGreater(s["obstacle_leakage"],0)
    def test_split(self):
        pred=self.truth.copy(); pred[1:6,1:8]=3
        s,_=score(self.raw,self.truth,pred)
        self.assertEqual(s["split_excess"],1)

if __name__=="__main__": unittest.main()
