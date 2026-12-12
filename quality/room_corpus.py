"""Report room-only results and independent reference-label size strata.

No relabeling or removal is performed. Each reference label remains in the
strict result; size bins are diagnostics, never replacement denominators.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

BINS = ((1,"one_pixel"),(5,"2_to_5"),(20,"6_to_20"),(100,"21_to_100"),
        (float("inf"),"over_100"))


def classify(truth, ious):
    labels, areas = np.unique(truth[truth>0], return_counts=True)
    if {str(i) for i in labels} != set(ious):
        raise ValueError("missing or extra room IoUs")
    result = {name: Counter(rooms=0, missed=0, pixels=0, sum_iou=0.0) for _,name in BINS}
    for label, area in zip(labels,areas):
        iou=float(ious[str(label)])
        c=result[next(name for hi,name in BINS if area<=hi)]
        c.update(rooms=1, missed=int(iou<.50), pixels=int(area), sum_iou=iou)
    return result


def meets_gate(row):
    return (row["status"]=="ok" and row["miou"]>=.90 and row["min_room_iou"]>=.75
            and row["coverage"]>=.98 and row["exact_label_determinism"] is True
            and row["truth_zones"]==row["pred_zones"]
            and not any(row[k] for k in ("missed_rooms","split_excess","merge_excess","overlap_pixels")))


def report(dataset, summary):
    rows=json.loads(summary.read_text())
    totals={name:Counter() for _,name in BINS}
    maps=[]
    for row in rows:
        if row["status"]!="ok":
            maps.append({"case":row["case"],"status":row["status"],"room_gate":False})
            continue
        truth=cv2.imread(str(dataset/row["case"]/"truth.png"),cv2.IMREAD_UNCHANGED)
        if truth is None or truth.ndim!=2:
            raise ValueError(f"invalid truth mask: {row['case']}")
        strata=classify(truth,row["room_ious"])
        for name,bin_result in strata.items():
            totals[name].update(bin_result)
        maps.append({k:row[k] for k in ("case","truth_zones","pred_zones","missed_rooms",
                       "split_excess","merge_excess","miou","overlap_pixels","coverage",
                       "min_room_iou","exact_label_determinism","status")} |
                    {"room_gate":meets_gate(row),"reference_size":strata})
    return {"map_count":len(maps),"room_gates_passed":sum(r["room_gate"] for r in maps),
            "reference_size":totals,"maps":maps}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",type=Path)
    parser.add_argument("summary",type=Path)
    args=parser.parse_args()
    print(json.dumps(report(args.dataset,args.summary),indent=2,sort_keys=True))
