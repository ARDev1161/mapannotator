import unittest
from room_gate import room_accepted, compare_predictions


class RoomGateTest(unittest.TestCase):
    def setUp(self):
        self.good = dict(status="ok", miou=.98, min_room_iou=.87, coverage=1.,
                         truth_zones=3, pred_zones=3, missed_rooms=0,
                         split_excess=0, merge_excess=0, overlap_pixels=0,
                         exact_label_determinism=True)
        self.identity = {"ok": (b"a", b"a"), "bad": (b"b", b"b")}

    def test_accepts_good_rooms_ignores_unvalidated_graph(self):
        self.assertTrue(room_accepted(dict(self.good, graph_f1=0.0)))

    def test_joint_criteria_reject_despite_high_mean(self):
        for key, value in dict(miou=.89, min_room_iou=.74, coverage=.979,
                               pred_zones=4, split_excess=1, merge_excess=1,
                               overlap_pixels=1, missed_rooms=1,
                               exact_label_determinism=False).items():
            with self.subTest(key=key):
                self.assertFalse(room_accepted(dict(self.good, **{key:value})))
        self.assertFalse(room_accepted({"status":"error"}))

    def test_rejects_missing_and_extra_cases(self):
        self.assertEqual(compare_predictions(self.identity, {"ok": (b"a", b"a"), "extra": (b"c", b"c")}),
                         dict(missing=["bad"], extra=["extra"], changed=[], nondeterministic=[]))

    def test_identifies_changed_masks_and_bad_repeats_separately(self):
        self.assertEqual(compare_predictions(self.identity, {"ok": (b"a", b"x"), "bad": (b"c", b"c")}),
                         dict(missing=[], extra=[], changed=["bad"], nondeterministic=["ok"]))

    def test_quarantine_uses_exact_ipa_source_not_case_name_or_prediction(self):
        from room_gate import reference_hold
        row = {"case": "anything", "reference_source": "ipa/gt/lab_ipa_gt_segmentation.png"}
        self.assertTrue(reference_hold(row))
        self.assertFalse(reference_hold({"case": "lab_ipa", "reference_source": "other.png"}))
        self.assertFalse(reference_hold({"case": "lab_ipa"}))

    def test_held_annotation_has_preview_without_case_level_room_scores(self):
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch

        import cv2
        import numpy as np
        from evaluate import run

        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp)
            raw = np.full((30, 60), 255, dtype=np.uint8)
            fragments = np.zeros_like(raw, dtype=np.uint16)
            fragments[::2, ::2] = np.arange(1, 451).reshape(15, 30)
            cv2.imwrite(str(case/"input.pgm"), raw)
            cv2.imwrite(str(case/"truth.png"), fragments)
            (case/"meta.json").write_text(json.dumps({
                "source": "https://example.invalid/ipa",
                "reference": "ipa/lab_ipa_gt_segmentation.png",
                "resolution": .05,
            }))

            def run_cli(*args, cwd, **kwargs):
                cv2.imwrite(str(cwd/"prediction.png"), np.ones_like(fragments))
                return SimpleNamespace(returncode=0)

            out = case/"out"
            with patch("evaluate.subprocess.run", side_effect=run_cli), patch("evaluate.score") as score:
                result = run(case/"mapannotator", case, out, 1, 2)
            score.assert_not_called()
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["reference_status"], "held_unreliable")
            self.assertTrue(result["exact_label_determinism"])
            self.assertFalse({"truth_zones", "miou", "missed_rooms"} & result.keys())
            self.assertEqual(result, json.loads((out/"metrics.json").read_text()))
            self.assertEqual(cv2.imread(str(out/"comparison.png")).shape[1], 3 * raw.shape[1])
