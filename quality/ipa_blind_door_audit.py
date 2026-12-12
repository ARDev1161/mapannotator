"""Held-out IPA raster landmark audit, not complete door or navigation acceptance."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from blind_opening_probe import angle_distance, joint_witness, propose
from opening_fixture_probe import FREE, OCCUPIED, UNKNOWN, axes, observe


def normalize(gray, mode):
    if mode == "certain":
        occupied, free = gray == 0, gray >= 254
    elif mode == "anchors190_230":
        occupied, free = gray <= 190, gray >= 230
    else:
        raise ValueError(mode)
    result = np.full(gray.shape, UNKNOWN, dtype=np.uint8)
    result[occupied], result[free] = OCCUPIED, FREE
    return result


def score(gray, spec, scale, matching, mode, *, observer=observe):
    raw = normalize(gray, mode)
    origin = (np.asarray(raw.shape[::-1]) - 1) * .5
    predicted = propose(raw, scale, observer=observer)
    reduced = set(range(len(predicted)))
    doors = []
    for name, x, y, angle in spec["openings"]:
        xy = tuple(((x-origin[0])*scale, (y-origin[1])*scale))
        ranked = sorted((math.dist(xy, predicted[i]["xy_m"]), i)
                        for i in reduced
                        if angle_distance(angle, predicted[i]["bearing_deg"]) <= matching["bearing_deg"])
        j = ranked[0][1] if ranked and ranked[0][0] <= matching["center_m"] else None
        if j is not None:
            reduced.remove(j)
        doors.append({"name":name,"at_px":[x,y],"match":predicted[j] if j is not None else None,
                      "supplied_pose_diagnostic":observer(raw, scale, angle, offset_xy_m=xy)})
    negatives = []
    for name, x, y in spec["negative"]:
        xy = ((x-origin[0])*scale, (y-origin[1])*scale)
        negatives.append({"name":name,"at_px":[x,y],
                          "flagged":any(math.dist(xy, c["xy_m"]) <= matching["center_m"] for c in predicted)})
    return {"file":spec["file"],"mode":mode,"shape":list(raw.shape),"candidate_count":len(predicted),
            "unassigned_not_scored":len(reduced),"whole_map_joint":joint_witness(raw, scale, predicted),
            "doors":doors,"negatives":negatives}


def read_pinned(folder, spec):
    path = folder/spec["file"]
    b = path.read_bytes()
    sha = hashlib.sha1(f"blob {len(b)}\0".encode() + b, usedforsecurity=False).hexdigest()
    if sha != spec["git_blob"]:
        raise ValueError(f"{path}: wrong upstream Git blob: {sha}")
    with Image.open(path) as src:
        return np.asarray(src.convert("L"))


def thin_wall_controls(*, observer=observe):
    """New analytic rasters with fixed 1.90m opening and decreasing wall thickness."""
    rows = []
    for thickness in (.05, .10, .20, .36):
        for scale in (.025, .05):
            for angle in (-27, 11, 39):
                size = 2 * math.ceil(7 / scale) + 1
                u, v = axes((size, size), scale, angle)
                inside = (abs(u) < 4.10) & (abs(v) < 4.50)
                wall = (abs(u) <= thickness * .5) & (abs(v) > .95)
                raw = np.where(inside & ~wall, FREE, OCCUPIED).astype(np.uint8)
                blind = propose(raw, scale, observer=observer)
                rows.append({"thickness_m":thickness, "resolution":scale, "angle_deg":angle,
                             "supplied_supported":observer(raw, scale, angle)["wall_backed"],
                             "blind_hit":any(math.hypot(*c["xy_m"]) <= .22 and
                                         angle_distance(angle, c["bearing_deg"]) <= 15 for c in blind)})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("maps", type=Path, nargs="?")
    p.add_argument("--thin-controls", action="store_true")
    p.add_argument("--manifest",type=Path,default=Path(__file__).with_name("ipa_door_landmarks.json"))
    args = p.parse_args()
    if args.thin_controls:
        print(json.dumps(thin_wall_controls(), sort_keys=True, indent=2))
        return
    if args.maps is None:
        p.error("provide the directory with pinned maps or --thin-controls")
    config = json.loads(args.manifest.read_text())
    scale, matching = config["resolution_m_assumed"], config["matching"]
    rows=[]
    for spec in config["maps"]:
        gray = read_pinned(args.maps,spec)
        for mode in ("certain", "anchors190_230"):
            rows.append(score(gray,spec,scale,matching,mode))
    print(json.dumps(rows, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
