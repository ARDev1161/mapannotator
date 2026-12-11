"""Evaluate physical portal candidates on independent, explicitly marked fixtures."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from datasets import HERE, save
from evaluate import run, score

FREE = 250
CROSS = ndimage.generate_binary_structure(2, 1)

def fixture(spec, case):
    width, height = spec["size_px"]
    labels = np.zeros((height, width), np.uint16)
    for label, (x0,y0,x1,y1) in enumerate(spec["rooms_xyxy"], 1):
        labels[y0:y1,x0:x1] = label
    left, right = spec["rooms_xyxy"][0][2], spec["rooms_xyxy"][1][0]
    cut = (left+right)//2
    for lo, hi in case["openings"]:
        labels[lo:hi,left:cut] = 1
        labels[lo:hi,cut:right] = 2
    if case.get("diagonal"):
        # Connect short spurs to each room but leave only corner contact.
        labels[106,left:cut] = 1
        labels[107,cut:right] = 2
    return np.where(labels>0,255,0).astype(np.uint8), labels

def free_disk(raw, radius_px):
    # Conservative distance to an occupied square, using the square's
    # half-diagonal as a bound. Treat map exterior as occupied.
    dist = ndimage.distance_transform_edt(np.pad(raw>=FREE,1))[1:-1,1:-1]
    return dist >= radius_px + np.sqrt(0.5)

def crosses(clear, labels, x, y, radius_px, half_depth_px=22):
    # A LOCAL corridor: don't let a different opening rescue this candidate.
    if not (0 <= x < clear.shape[1] and 0 <= y < clear.shape[0]):
        return False
    h = int(np.ceil(radius_px))+1
    x0,x1=max(0,x-half_depth_px), min(clear.shape[1],x+half_depth_px+1)
    y0,y1=max(0,y-h), min(clear.shape[0],y+h+1)
    c,_ = ndimage.label(clear[y0:y1,x0:x1], CROSS)
    label = c[y-y0,x-x0]
    if label == 0:
        return False
    cm = (c == label)
    truth = labels[y0:y1,x0:x1]
    # Require a reachable far side in each room, not just the two painted
    # half-doorway labels at the boundary.
    return bool((cm[:,0] & (truth[:,0]==1)).any() and
                (cm[:,-1] & (truth[:,-1]==2)).any())

def assess(raw, truth, expected, witnesses, match, resolution, radius, cut):
    clear = free_disk(raw, radius/resolution)
    accepted = []
    for lo,hi in expected:
        if not crosses(clear, truth, cut, (lo+hi)//2, radius/resolution):
            raise ValueError(f"Reference passage cannot fit the declared disk: {(lo,hi)}")
    costs = np.full((len(expected),len(witnesses)), 1e6)
    for j, (a,b,width,wx,wy) in enumerate(witnesses):
        x, y = wx / resolution - 0.5, raw.shape[0] - wy / resolution - 0.5
        raw_disk_crossing = crosses(clear, truth, round(x), round(y), radius/resolution)
        room_pair_ok = {match.get(a),match.get(b)} == {1,2}
        width_ok = width >= 2*radius
        valid = room_pair_ok and width_ok and raw_disk_crossing
        accepted.append({"rooms": [a,b], "center_px": [x,y], "reported_width_m":width,
                         "raw_disk_crossing":raw_disk_crossing, "mapped_pair_ok":room_pair_ok,
                         "width_passes_profile":width_ok, "passes_local_disk_check":valid})
        for i, (lo,hi) in enumerate(expected):
            if not valid:
                continue
            other = next((k for k,(u,v) in enumerate(expected) if u <= y < v), None)
            # Dimensions are authored in cell corners, x/y here in cell
            # centres. Allow limited localisation error, not another door.
            if abs(x-(cut-.5))<=3 and lo-1<=y<hi+1 and other in (None,i):
                costs[i,j]=abs(y-((lo+hi)/2-.5))
    rows,cols = linear_sum_assignment(costs)
    matched = {i:j for i,j in zip(rows,cols) if costs[i,j] < 1e6}
    return {"expected": [{"center_px":[cut-.5,(lo+hi)/2-.5], "y_bounds_px":[lo,hi],
                          "width_m":(hi-lo)*resolution}
                         for lo,hi in expected],
            "predicted": accepted,
            "missing": [i for i in range(len(expected)) if i not in matched],
            "extra": [j for j in range(len(witnesses)) if j not in matched.values()]}

def read_rows(directory):
    declared = Counter()
    for line in (directory/"quality_graph.tsv").read_text().splitlines():
        fields = line.split("\t")
        if fields[0] == "edge":
            a,b,w=fields[1:]
            declared[(int(a),int(b),float(w))]+=1
    observed = []
    for line in (directory/"quality_portal_witness.tsv").read_text().splitlines():
        a,b,w,x,y=line.split("\t")
        observed.append((int(a),int(b),float(w),float(x),float(y)))
    # CLI legacy width rows use stream default precision (6 significant digits).
    if declared != Counter((a,b,float(f"{w:.6g}")) for a,b,w,_,_ in observed):
        raise ValueError("Mismatch between reported graph edges and witness rows")
    return observed

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--strict", action="store_true")
    p.add_argument("--robot-profile", action="store_true", help="Enable the original-map disk gate")
    p.add_argument("--require-fixture", action="append", default=[],
                   help="Require named regression fixtures even in diagnostic mode")
    args = p.parse_args()
    args.out = args.out.resolve()
    spec = json.loads((HERE/"portal_fixtures.json").read_text())
    resolution, radius = spec["resolution_m"], spec["radius_m"]
    cut = (spec["rooms_xyxy"][0][2]+spec["rooms_xyxy"][1][0])//2
    results = {}
    for case in spec["fixtures"]:
        name = case["id"]
        raw, truth = fixture(spec,case)
        save(args.out/"dataset",name,raw,truth,{"resolution":resolution,"source":"authored portal fixture"})
        if args.robot_profile:
            with (args.out/"dataset"/name/"input.yaml").open("a") as f:
                f.write(f"\nportals:\n  clearance_radius_m: {radius}\n")
        work = args.out/"runs"/name
        result = run(args.binary.resolve(),args.out/"dataset"/name,work,30,2)
        if result["status"]!="ok":
            raise RuntimeError(f"{name}: {result['error']}")
        first, second = work/"run1",work/"run2"
        pred=cv2.imread(str(first/"prediction.png"),cv2.IMREAD_UNCHANGED)
        room_metrics,match=score(raw,truth,pred)
        match={a:b for a,b in match.items() if room_metrics["room_ious"][b]>=.75}
        witnesses=read_rows(first)
        item=assess(raw,truth,case["expected"],witnesses,match,resolution,radius,cut)
        item["repeatable"] = result["exact_label_determinism"] and witnesses == read_rows(second)
        results[name]=item
        print(f"{name}: missing={len(item['missing'])} extra={len(item['extra'])} repeatable={item['repeatable']}")
    report={"reference":"authored portal fixtures only; IPA not assessed", "radius_m":radius,"robot_profile":args.robot_profile,"cases":results}
    (args.out/"portal_report.json").write_text(json.dumps(report,indent=2)+"\n")
    required = set(results) if args.strict else set(args.require_fixture)
    if required.difference(results):
        p.error("Unknown required fixture")
    failed = [name for name,x in results.items()
              if name in required and (x["missing"] or x["extra"] or not x["repeatable"])]
    if failed:
        raise SystemExit("Physical portal acceptance failed: " + ", ".join(failed))

if __name__ == "__main__":
    main()
