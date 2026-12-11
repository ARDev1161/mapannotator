from pathlib import Path
import json
import tempfile
import unittest

import numpy as np

from ipa_blind_door_audit import normalize, read_pinned


class IpaBlindAuditTests(unittest.TestCase):
    def test_grays_are_not_interpolated(self):
        raster = np.array([[0, 53, 190, 205, 211, 230, 254, 255]], dtype=np.uint8)
        self.assertEqual(normalize(raster, "certain").tolist(), [[0,205,205,205,205,205,255,255]])
        self.assertEqual(normalize(raster, "anchors190_230").tolist(), [[0,0,0,205,205,255,255,255]])
        np.testing.assert_array_equal(raster, [[0,53,190,205,211,230,254,255]])

    def test_manifest_names_unique_labels_and_checks_map_bytes(self):
        m = json.loads(Path(__file__).with_name("ipa_door_landmarks.json").read_text())
        self.assertEqual(sum(len(x["openings"]) for x in m["maps"]), 9)
        self.assertEqual(sum(len(x["negative"]) for x in m["maps"]), 4)
        for spec in m["maps"]:
            names = [x[0] for x in spec["openings"] + spec["negative"]]
            self.assertEqual(len(names), len(set(names)))
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            spec = m["maps"][0]
            (folder/spec["file"]).write_bytes(b"wrong bytes")
            with self.assertRaisesRegex(ValueError, "wrong upstream Git blob"):
                read_pinned(folder,spec)


if __name__ == "__main__":
    unittest.main()
