from pathlib import Path
import sys, json
import cv2
import numpy as np
from seam_geometry import measure
from evaluate import score


def screen(edges):
    # Frozen from four known controls before running the other maps.
    return [
        tuple(e["pair"])
        for e in edges
        if e["tortuosity"] > 2.0 and e["normalized_length"] > 2.5
    ]


def merged(pred, pairs):
    out = pred.copy()
    parent = {}

    def find(x):
        if x not in parent:
            parent[x] = x
        while parent[x] != x:
            x = parent[x]
        return x

    for a, b in pairs:
        aa, bb = sorted((find(a), find(b)))
        parent[bb] = aa
    for x in parent:
        out[pred == x] = find(x)
    return out


def main():
    data, res = map(Path, sys.argv[1:3])
    result = []
    for meta in sorted(data.rglob("meta.json")):
        p = meta.parent
        name = p.relative_to(data).as_posix()
        o = res / name / "run1" / "prediction.png"
        if not o.is_file():
            continue
        raw = cv2.imread(str(p / "input.pgm"), 0)
        truth = cv2.imread(str(p / "truth.png"), -1)
        pred = cv2.imread(str(o), -1)
        external = json.loads(meta.read_text())["source"].startswith("https://")
        row = measure(raw, pred, truth)
        bad = screen(row["edges"])
        a, _ = score(raw, truth, pred, external)
        b, _ = score(raw, truth, merged(pred, bad), external)
        result.append(
            dict(
                case=name,
                pairs=bad,
                miou=[a["miou"], b["miou"]],
                rooms=[a["pred_zones"], b["pred_zones"]],
                missed=[a["missed_rooms"], b["missed_rooms"]],
                worsened_rooms={
                    k: [a["room_ious"][k], v]
                    for k, v in b["room_ious"].items()
                    if a["room_ious"][k] - v >= 0.10
                },
            )
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
