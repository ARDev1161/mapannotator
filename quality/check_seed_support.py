"""Compare exact repeated diagnostics, segmentation bytes and room-only gates."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

EXACT = ("prediction.png", "quality_graph.tsv")
TRACE = ("SUPPORT_ANCHOR ", "SUPPORT_LOSS ", "SUPPORT_RESERVE ", "SUPPORT_BLUR_VETO ")

def traces(path):
    return [line for line in path.read_text().splitlines() if line.startswith(TRACE)]

def gate(row):
    return (row["miou"] >= .90 and row["min_room_iou"] >= .75
            and row["coverage"] >= .98 and not any(row[k] for k in (
                "missed_rooms", "split_excess", "merge_excess", "overlap_pixels"))
            and row["pred_zones"] == row["truth_zones"]
            and row["exact_label_determinism"])

def load(root):
    rows = json.loads((root / "summary.json").read_text())
    if not rows or any(r["status"] != "ok" for r in rows):
        raise ValueError(f"incomplete/failed summary: {root}")
    return {r["case"]:r for r in rows}

def compare(before, after):
    a,b=load(before),load(after)
    if a.keys() != b.keys():
        raise ValueError("compared corpora differ")
    events=Counter()
    different=[]
    for case in sorted(a):
        root=after/case
        lines=traces(root/"run1/stderr.log")
        if lines!=traces(root/"run2/stderr.log"):
            raise ValueError(f"unstable trace: {case}")
        for ln in lines:
            k,*p=ln.split()
            if k=="SUPPORT_LOSS": events[f"loss_eroded{p[-2]}_blurred{p[-1]}"]+=1
            if k=="SUPPORT_RESERVE": events[f"reserve_distinct{p[-1]}"]+=1
            if k=="SUPPORT_BLUR_VETO": events["blur_veto_witness"]+=1
        if any((root/"run1"/f).read_bytes()!=(root/"run2"/f).read_bytes() for f in EXACT):
            raise ValueError(f"unstable artifact: {case}")
        if any((root/"run1"/f).read_bytes()!=(before/case/"run1"/f).read_bytes() for f in EXACT):
            different.append(case)
    return {"cases":len(a),"different_masks_or_graphs":different,
            "before_miou":mean(r["miou"] for r in a.values()),
            "after_miou":mean(r["miou"] for r in b.values()),
            "before_room_only_gates":sum(gate(r) for r in a.values()),
            "after_room_only_gates":sum(gate(r) for r in b.values()),
            "trace_events":dict(events)}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("before",type=Path)
    p.add_argument("after",type=Path)
    a=p.parse_args()
    print(json.dumps(compare(a.before,a.after),indent=2,sort_keys=True))
