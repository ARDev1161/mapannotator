"""Room-only acceptance and exact-mask port parity; no production dependencies."""
import argparse
import hashlib
import json
from pathlib import Path


# Exact upstream annotation files on frozen IPA (all input variants share
# the same annotation). Do not assign real rooms based on component area alone.
HOLD_REFERENCES = {
    "Freiburg101_scan_gt_segmentation.png", "Freiburg79_scan_gt_segmentation.png",
    "lab_c_scan_gt_segmentation.png", "lab_d_scan_gt_segmentation.png",
    "lab_ipa_gt_segmentation.png",
}


def reference_hold(row):
    src = row.get("reference_source")
    return bool(src and Path(src).name in HOLD_REFERENCES)


def room_accepted(r):
    return (r["status"] == "ok" and r["miou"] >= .90 and r["min_room_iou"] >= .75
            and r["coverage"] >= .98 and r["pred_zones"] == r["truth_zones"]
            and all(r[k] == 0 for k in ("missed_rooms", "split_excess",
                                        "merge_excess", "overlap_pixels"))
            and r["exact_label_determinism"])


def compare_predictions(reference, candidate):
    keys = reference.keys() & candidate.keys()
    return dict(missing=sorted(reference.keys() - candidate.keys()),
                extra=sorted(candidate.keys() - reference.keys()),
                changed=sorted(n for n in keys if reference[n][0] != candidate[n][0]),
                nondeterministic=sorted(n for n in keys if
                                        len(set(reference[n])) != 1 or len(set(candidate[n])) != 1))


def masks(root, names):
    def digest(p):
        with p.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").digest()
    return {n: tuple(digest(root / n / f"run{i}" / "prediction.png") for i in (1, 2)) for n in names}


def rows(root):
    result = json.loads((root / "summary.json").read_text())
    assert len({row["case"] for row in result}) == len(result), "Duplicate cases"
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--expect-count", required=True, type=int)
    parser.add_argument("--strict-rooms", action="store_true")
    args = parser.parse_args()
    observed = rows(args.candidate)
    if len(observed) != args.expect_count or any(r["status"] != "ok" for r in observed):
        parser.error("Dataset coverage or CLI execution incomplete")
    held = [r["case"] for r in observed if reference_hold(r)]
    assessed = [r for r in observed if not reference_hold(r)]
    failing = [r["case"] for r in assessed if not room_accepted(r)]
    report = dict(total=len(observed), room_assessed=len(assessed),
                  room_acceptance_passed=len(assessed)-len(failing), reference_held=held,
                  failing=failing)
    parity_failed = False
    if args.reference:
        prior = rows(args.reference)
        if len(prior) != args.expect_count or any(r["status"] != "ok" for r in prior):
            parser.error("Reference dataset coverage or CLI execution incomplete")
        ref = masks(args.reference, [r["case"] for r in prior])
        trial = masks(args.candidate, [r["case"] for r in observed])
        parity = compare_predictions(ref, trial)
        report["exact_mask_parity"] = parity
        parity_failed = any(parity.values())
    output = json.dumps(report, indent=2)
    (args.candidate / "room_gate.json").write_text(output + "\n")
    print(output)
    return int(parity_failed or any(not r["exact_label_determinism"] for r in observed)
               or (args.strict_rooms and bool(failing or held)))


if __name__ == "__main__":
    raise SystemExit(main())
