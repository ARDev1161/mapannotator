import argparse, json
from pathlib import Path
import numpy as np
import cv2
from scipy import ndimage
from collections import defaultdict
from evaluate import score


def measure(raw, pred, truth, focus=None):
    if raw.dtype != np.uint8 or truth.ndim != 2 or pred.ndim != 2:
        raise ValueError("Expected 8-bit occupancy and single-channel label rasters")
    metrics, match = score(raw, truth, pred, focus is not None)
    mapping = {int(a): int(b) for a, b in match.items()}
    if focus is not None:
        foc = [p for p, t in mapping.items() if t == focus]
        if len(foc) != 1:
            raise ValueError((focus, foc))
    else:
        foc = []
    free = raw >= 250
    dt = ndimage.distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1]
    dt_per_label = {}
    area_per_label = {}
    for lab in np.unique(pred):
        if lab > 0:
            sample = dt[(pred == lab) & free]
            dt_per_label[int(lab)] = (
                float(np.quantile(sample, 0.90)) if sample.size else 0
            )
            area_per_label[int(lab)] = int(sample.size)
    pairs = defaultdict(list)
    # True four-face neighbors; no diagonal shortcut.
    for axis in (0, 1):
        an, bn = (
            (pred[:-1, :], pred[1:, :]) if axis == 0 else (pred[:, :-1], pred[:, 1:])
        )
        ay, ax = np.where((an != bn) & (an > 0) & (bn > 0))
        for y, x in zip(ay, ax):
            yy, xx = (y + 1, x) if axis == 0 else (y, x + 1)
            if not (free[y, x] and free[yy, xx]):
                continue
            a, b = sorted((int(pred[y, x]), int(pred[yy, xx])))
            if foc and foc[0] not in (a, b):
                continue
            # Endpoints on the image's cell-corner lattice, distinct from pixel centres.
            v, w = (
                ((x, y + 1), (x + 1, y + 1))
                if axis == 0
                else ((x + 1, y), (x + 1, y + 1))
            )
            pairs[(a, b)].append(
                (v, w, 0.5 * (x + xx), 0.5 * (y + yy), min(dt[y, x], dt[yy, xx]))
            )
    out = []
    for (a, b), faces in pairs.items():
        small = min(dt_per_label[a], dt_per_label[b])
        if small <= 0:
            continue
        groups = defaultdict(list)
        parent = {}

        def find(x):
            if x not in parent:
                parent[x] = x
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for v, w, *_ in faces:
            parent[find(w)] = find(v)
        for v, _, *values in faces:
            groups[find(v)].append(values)
        for pts in groups.values():
            s = np.array(pts)
            neck = float(np.quantile(s[:, 2], 0.90))
            xyz = s[:, :2]
            centered = xyz - xyz.mean(axis=0)
            _, _, v = np.linalg.svd(centered, full_matrices=False)
            principal_span = float(np.ptp(centered @ v[0]) + 1.0)
            out.append(
                {
                    "pair": [a, b],
                    "truth_pair": [mapping.get(a), mapping.get(b)],
                    "faces": len(s),
                    "seam_clearance_p90_px": round(neck, 3),
                    "room_clearance_p90_px": [
                        round(dt_per_label[l], 3) for l in (a, b)
                    ],
                    "neck_ratio": round(neck / small, 4),
                    "normalized_length": round(
                        len(s) / np.sqrt(min(area_per_label[a], area_per_label[b])), 4
                    ),
                    "tortuosity": round(len(s) / principal_span, 4),
                    "mid_xy": np.round(np.median(s[:, :2], axis=0), 2).tolist(),
                }
            )
    return dict(
        rooms=metrics["pred_zones"],
        focus=focus,
        mapped_ids=foc,
        edges=sorted(out, key=lambda x: -x["faces"]),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("results", type=Path)
    ap.add_argument("case")
    ap.add_argument("--reference-room", type=int)
    a = ap.parse_args()
    d = a.dataset / a.case
    run = a.results / a.case / "run1"
    raw, pred, truth = (
        cv2.imread(str(p), flag)
        for p, flag in (
            (d / "input.pgm", 0),
            (run / "prediction.png", -1),
            (d / "truth.png", -1),
        )
    )
    if any(x is None for x in (raw, pred, truth)):
        raise SystemExit(f"Missing input/output for {a.case}")
    print(json.dumps(measure(raw, pred, truth, a.reference_room), indent=2))


if __name__ == "__main__":
    main()
