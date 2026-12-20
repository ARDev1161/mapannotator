"""Regression tests for importing published IPA map/reference pairs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from datasets import ipa


class IpaImportTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "out"
        self.source = Path(tmp.name) / "source"
        self.maps = self.source / "ipa_room_segmentation/common/files/test_maps"
        self.maps.mkdir(parents=True)

    def png(self, name, height, width):
        image = np.zeros((height, width), dtype=np.uint8)
        image[1:-1, 1:-1] = 255
        self.assertTrue(cv2.imwrite(str(self.maps / name), image))

    def test_quarantine_only_mismatched_borrowed_variant(self):
        self.png("lab.png", 12, 24)
        self.png("lab_gt_segmentation.png", 12, 24)
        self.png("lab_furnitures.png", 12, 24)
        self.png("lab_furnitures_trashbins.png", 8, 16)
        ipa(self.root, self.source, "test-revision")
        self.assertTrue((self.root / "ipa/lab/truth.png").is_file())
        self.assertTrue((self.root / "ipa/lab_furnitures/truth.png").is_file())
        self.assertFalse((self.root / "ipa/lab_furnitures_trashbins").exists())
        report = json.loads((self.root / "ipa_import_report.json").read_text())
        self.assertEqual(report["revision"], "test-revision")
        self.assertEqual(report["imported_pairs"], 2)
        self.assertEqual(len(report["quarantined"]), 1)
        item = report["quarantined"][0]
        self.assertEqual(item["reason"], "borrowed_reference_shape_mismatch")
        self.assertTrue(item["image"].endswith("/lab_furnitures_trashbins.png"))
        self.assertTrue(item["reference"].endswith("/lab_gt_segmentation.png"))
        self.assertEqual(item["image_size_px"], [16, 8])
        self.assertEqual(item["reference_size_px"], [24, 12])

    def test_malformed_exact_reference_is_an_error(self):
        self.png("lab.png", 12, 24)
        self.png("lab_gt_segmentation.png", 12, 24)
        self.png("lab_furnitures.png", 8, 16)
        self.png("lab_furnitures_gt.png", 12, 24)
        with self.assertRaisesRegex(ValueError, "Invalid pair.*lab_furnitures"):
            ipa(self.root, self.source, "test-revision")

    def test_unreadable_variant_is_an_error(self):
        self.png("lab.png", 12, 24)
        self.png("lab_gt_segmentation.png", 12, 24)
        (self.maps / "lab_furnitures.png").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Invalid pair.*lab_furnitures"):
            ipa(self.root, self.source, "test-revision")
