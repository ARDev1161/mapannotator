"""Compare structural types with independent labelled reference zones.

Only a unique one-to-one match with IoU > 0.5 is classified. Missing instances
are counted separately and never silently excluded from the end-to-end score.
IPA references do not label semantic types and are not scored here.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def compare(truth, prediction, types, predicted_types):
    if truth.shape != prediction.shape:
        raise ValueError("reference/prediction shape mismatch")
    records = []
    for ref, expected in types.items():
        mask = truth == int(ref)
        if not np.any(mask):
            raise ValueError(f"reference type without pixels: {ref}")
        labels, counts = np.unique(prediction[mask], return_counts=True)
        row = {"ref": int(ref), "truth": expected, "match": False}
        for label, count in zip(labels, counts):
            if label == 0:
                continue
            iou = count / (mask.sum() + (prediction == label).sum() - count)
            if iou > 0.5:
                row.update(match=True, zone=int(label), iou=float(iou),
                           pred=predicted_types[int(label)])
                break
        records.append(row)
    return records


def summarize(records):
    matched = [r for r in records if r["match"]]
    confusion = Counter((r["truth"], r["pred"].split(".")[0]) for r in matched)
    correct = sum(n for (a,b), n in confusion.items() if a == b)
    return {
        "references": len(records), "matched": len(matched),
        "unmatched": len(records)-len(matched), "correct_major": correct,
        "matched_accuracy": correct/len(matched) if matched else None,
        "end_to_end_accuracy": correct/len(records) if records else None,
        "confusion": [{"truth": a, "pred": b, "count": n}
                      for (a,b),n in sorted(confusion.items())],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run-subdir", default="run1")
    p.add_argument("--baseline", type=Path,
                   help="Require no formerly correct matched reference to regress")
    a = p.parse_args()
    records = []
    for f in sorted(a.dataset.rglob("meta.json")):
        meta = json.loads(f.read_text())
        if not meta.get("types"):
            continue
        name = f.parent.relative_to(a.dataset)
        run = a.results/name
        if a.run_subdir:
            run /= a.run_subdir
        truth = cv2.imread(str(f.parent/"truth.png"), -1)
        pred = cv2.imread(str(run/"prediction.png"), -1)
        if truth is None or pred is None:
            raise ValueError(f"missing reference/prediction: {name}")
        with (run/"quality_graph.tsv").open() as graph:
            types = {int(row[1]): row[-1] for row in csv.reader(graph, delimiter="\t")
                     if row[0]=="node"}
        records.extend(dict(map=str(name), **r) for r in
                       compare(truth,pred,meta["types"],types))
    if not records:
        raise ValueError("no typed references")
    summary = summarize(records)
    a.out.write_text(json.dumps(dict(summary=summary, zones=records),indent=2)+"\n")
    print(json.dumps(summary,indent=2))
    if a.baseline:
        prior = {(r["map"],r["ref"]):r for r in json.loads(a.baseline.read_text())["zones"]}
        current = {(r["map"],r["ref"]):r for r in records}
        if prior.keys() != current.keys():
            raise ValueError("typed reference coverage changed")
        regressions = [k for k,r in prior.items()
                       if r["match"] and r["pred"].split(".")[0] == r["truth"]
                       and (not current[k]["match"]
                            or current[k]["pred"].split(".")[0] != r["truth"])]
        if regressions:
            raise SystemExit(f"structural type regressions: {regressions}")


if __name__ == "__main__":
    main()
