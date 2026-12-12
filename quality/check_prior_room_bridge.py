"""Exercise the real opt-in on its pinned Office E failure and two controls."""
import argparse
import json
from pathlib import Path
import tempfile

import cv2

from room_wall_support_ab import compare

IPA_REVISION = "986c18384ed884dadd3bc857cd0c47c13b7d4716"
CASES = ("office_e", "office_e_trashbins", "office_e_furnitures",
         "office_e_furnitures_trashbins")


def check(binary, data, baseline):
    revision=json.loads((data/"ipa_import_report.json").read_text())["revision"]
    if revision!=IPA_REVISION:
        print(f"Pinned Office E regression unavailable at IPA {revision}; requires {IPA_REVISION}")
        return
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(prefix="prior-room-bridge-") as tmp:
        for name in CASES:
            case=data/"ipa"/name
            old=compare((case,baseline/"ipa"/name,binary,Path(tmp),2,False))
            new=compare((case,baseline/"ipa"/name,binary,Path(tmp),2,True))
            assert old["prediction_matches_baseline"], f"{name}: off must equal evaluated default"
            a,b=old["candidate"],new["candidate"]
            assert a["exact_label_determinism"] and b["exact_label_determinism"], name
            # Regression criterion, not our strict corpus quality gate.
            before,after=a["room_ious"][4],b["room_ious"][4]
            assert after >= max(.60,before-.01), (name,before,after)
            for field in ("missed_rooms","merge_excess","split_excess","overlap_pixels"):
                assert b[field]<=a[field], (name,field,a[field],b[field])
            print(f"{name}, room 4 IoU: off={before:.6f}, opt-in={after:.6f}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("instrumented_product",type=Path)
    p.add_argument("dataset",type=Path)
    p.add_argument("baseline_results",type=Path)
    a=p.parse_args()
    check(a.instrumented_product.resolve(),a.dataset.resolve(),a.baseline_results.resolve())
