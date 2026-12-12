import importlib.util
import unittest

import numpy as np

from room_clutter_support import enclosed_compact_obstacles


class CompactObstacleTest(unittest.TestCase):
    def test_only_small_detached_same_zone_component_is_hypothetical_free(self):
        raw=np.full((80,100),255,np.uint8)
        raw[0,:]=0
        raw[30:35,30:40]=0
        raw[20:23,45:95]=0
        raw[55:61,65:69]=0
        labels=np.where(raw==255,1,0).astype(np.uint16)
        labels[50:,67:]=2
        cleaned=enclosed_compact_obstacles(raw,labels,.05)
        self.assertEqual(cleaned[31,31],1)
        self.assertEqual(cleaned[21,48],0)
        self.assertEqual(cleaned[56,68],0)
        self.assertEqual(cleaned[0,0],0)

    def test_baseline_can_already_cover_a_compact_raw_island(self):
        raw=np.full((80,90),255,np.uint8); raw[25:30,30:35]=0
        labels=np.ones_like(raw,dtype=np.uint16)
        support=enclosed_compact_obstacles(raw,labels,.05)
        self.assertEqual(support[26,31],1)
        labels[28,34]=2
        self.assertEqual(enclosed_compact_obstacles(raw,labels,.05)[26,31],0)

    @unittest.skipUnless(importlib.util.find_spec("skimage"), "optional offline watershed")
    def test_no_geometry_bridge_in_final_labels(self):
        from room_clutter_support import split_with_support
        raw=np.full((100,140),255,np.uint8)
        raw[:,0]=raw[:,-1]=raw[0,:]=raw[-1,:]=0
        raw[30:40,25:35]=0
        old=(raw==255).astype(np.uint16)
        new,plain,aux=split_with_support(raw,old,.05)
        np.testing.assert_array_equal(new>0,old>0)
        self.assertEqual(new[35,30],0)
        self.assertEqual(plain[35,30],0)
        self.assertGreater(aux["removed_for_support_pixels"],0)

    def test_registered_pair_only_identifies_cells_free_in_bare_input(self):
        from room_clutter_support import paired_provenance
        a=np.full((11,12),255,np.uint8); a[:,0]=0
        b=a.copy(); b[3,4]=0
        y=(b==255).astype(np.uint16)*7
        support=paired_provenance(a,b,y)
        self.assertEqual(np.count_nonzero(support),1)
        self.assertEqual(support[3,4],7)
        self.assertEqual(support[5,0],0)
