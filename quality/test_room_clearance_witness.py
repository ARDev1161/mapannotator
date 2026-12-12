import importlib.util
import unittest
import numpy as np

from room_clearance_witness import analyze


class ClearanceWitnessTest(unittest.TestCase):
    def test_narrow_aperture_vs_open_connection(self):
        floor=np.zeros((31,61),bool)
        floor[1:-1,1:-1]=True
        a=np.zeros_like(floor); a[2:-2,2:26]=True
        b=np.zeros_like(floor); b[2:-2,35:-2]=True
        narrow=floor.copy(); narrow[:,29:32]=False; narrow[14:17,29:32]=True
        n=analyze(narrow,a,b,.05)
        o=analyze(floor,a,b,.05)
        self.assertTrue(n["connected"])
        self.assertAlmostEqual(n["merge_clearance_px"],2.)
        self.assertGreater(o["merge_clearance_px"],10.)
        self.assertLess(n["neck_to_core"],o["neck_to_core"])

    def test_disconnected_and_missing_are_different(self):
        floor=np.zeros((10,10),bool); floor[2:8,2:4]=True; floor[2:8,6:8]=True
        a=floor.copy(); a[:,5:]=False; b=floor & ~a
        self.assertEqual(analyze(floor,a,b,1),{"connected":False})
        self.assertIsNone(analyze(floor,a,np.zeros_like(b),1))


@unittest.skipUnless(importlib.util.find_spec("skimage"), "optional offline watershed dependency")
class RetainedMaskTest(unittest.TestCase):
    def test_split_keeps_foreground_and_open_room_untouched(self):
        from room_clearance_witness import eroded_watershed
        raw=np.zeros((73,145),dtype=np.uint8)
        raw[1:-1,1:-1]=255
        raw[:,70:73]=0; raw[34:39,70:73]=255
        pred=(raw>0).astype(np.uint16)
        found=eroded_watershed(raw,pred,.05)
        self.assertEqual(set(np.unique(found)),{0,1,2})
        np.testing.assert_array_equal(found>0,pred>0)
        raw[1:-1,70:73]=255
        pred=(raw>0).astype(np.uint16)
        np.testing.assert_array_equal(eroded_watershed(raw,pred,.05),pred)
