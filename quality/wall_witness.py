"""Evaluator-only local cut candidates; absence is never a merge recommendation."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage


def _anchors(raw, pred, a, b):
    free = raw >= 250
    rows = []
    for axis in (0, 1):
        lo, hi = (slice(None, -1), slice(1, None))
        s, t = ((lo, slice(None)), (hi, slice(None))) if axis == 0 else (
            (slice(None), lo), (slice(None), hi)
        )
        first, second = pred[s], pred[t]
        match = ((first == a) & (second == b)) | ((first == b) & (second == a))
        pts = np.argwhere(match & free[s] & free[t]).astype(float)
        pts[:, axis] += 0.5
        rows.append(pts)
    return np.concatenate(rows)


def audit_pair(raw, pred, pair, resolution):
    """Search original four-face seam points; never reads reference labels."""
    if raw.ndim != 2 or pred.shape != raw.shape or not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("Expected matching occupancy/prediction rasters and positive resolution")
    a, b = sorted(pair)
    if not 0 < a < b:
        raise ValueError("Expected two different positive predicted IDs")
    anchors = _anchors(raw, pred, a, b)
    # Parameters fixed before replay. Probe exact source pixels and use metric
    # values (IPA resolution is assumed by the importer, not verified).
    support = max(2, int(np.ceil(0.30 / resolution)))
    offset = max(3, int(np.ceil(0.40 / resolution)))
    reach = max(2, int(np.ceil(1.80 / resolution)))
    width_max = 1.40 / resolution
    min_gain = max(2.0, 0.15 / resolution)
    steps = np.arange(0.5, reach + 1, 0.5)
    backing = np.arange(1, support + 1)
    shape = np.asarray(raw.shape)
    best = None
    qualified_count = 0

    def pixels(pos, raster, default):
        indices = np.floor(pos + 0.5).astype(int)
        valid = np.all((indices >= 0) & (indices < shape), axis=-1)
        r, c = np.moveaxis(np.clip(indices, 0, shape - 1), -1, 0)
        return np.where(valid, raster[r, c], default)

    def distances(pts, vd):
        ray = pts[:, None, :] + steps[None, :, None] * vd
        val = pixels(ray, raw, 205)
        blocked = val < 250
        idx = np.argmax(blocked, axis=1)
        return np.where(blocked.any(axis=1), steps[idx], steps[-1]), val[np.arange(len(pts)), idx]

    for degrees in range(0, 180, 15):
        angle = np.deg2rad(degrees)
        line = np.array([np.sin(angle), np.cos(angle)])
        normal = np.array([line[1], -line[0]])
        for start in range(0, len(anchors), 512):
            pts = anchors[start:start + 512]
            dl, vl = distances(pts, -line)
            dr, vr = distances(pts, line)
            candidate = (vl <= 50) & (vr <= 50) & (dl + dr <= width_max)
            if not candidate.any():
                continue
            pts, dl, dr = pts[candidate], dl[candidate], dr[candidate]
            left = pts - dl[:, None] * line
            right = pts + dr[:, None] * line
            left_bar = pixels(left[:, None] - backing[:, None] * line, raw, 205)
            right_bar = pixels(right[:, None] + backing[:, None] * line, raw, 205)
            supported = (left_bar <= 50).mean(axis=1) >= 0.75
            supported &= (right_bar <= 50).mean(axis=1) >= 0.75
            if not supported.any():
                continue
            pts, left, right, dl, dr = (
                values[supported] for values in (pts, left, right, dl, dr)
            )
            center = (left + right) / 2
            sides = (center - offset * normal, center + offset * normal)
            widths = [sum(distances(s, v)[0] for v in (line, -line)) for s in sides]
            gain = np.minimum(*widths) - dl - dr
            s0, s1 = [pixels(s, pred, 0) for s in sides]
            sidefree = (pixels(sides[0], raw, 205) >= 250) & (pixels(sides[1], raw, 205) >= 250)
            split = ((s0 == a) & (s1 == b)) | ((s0 == b) & (s1 == a))
            good = np.flatnonzero((gain >= min_gain) & sidefree & split)
            qualified_count += len(good)
            for i in good:
                rank = (float(gain[i]), -float(dl[i] + dr[i]))
                if best is None or rank > best[0]:
                    best = (rank, left[i], right[i], sides[0][i], sides[1][i], degrees)
    if best is None:
        return {"status": "no_local_witness", "seam_faces": int(len(anchors)), "qualified_samples": 0}
    rank, left, right, minus, plus, degrees = best
    # Rasterize on a copy; 8-connected blocked cut against 4-connected free
    # matches the benchmark's no-corner-shortcut convention. Check before and
    # after to avoid calling an already-disconnected pair a new separation.
    free = (raw >= 250).astype(np.uint8)
    def rc(p):
        return tuple(map(int, np.floor(p + 0.5)))

    u, v = rc(minus), rc(plus)
    labels, _ = ndimage.label(free)
    if labels[u] != labels[v]:
        status = "disconnected_before_cut"
    else:
        cv2.line(free, rc(left)[::-1], rc(right)[::-1], 0, 1, cv2.LINE_8)
        labels, _ = ndimage.label(free)
        status = "single_cut_separates" if labels[u] != labels[v] else "alternate_route"
    return {
        "status": status,
        "seam_faces": int(len(anchors)),
        "qualified_samples": qualified_count,
        "cut_rc": [rc(left), rc(right)],
        "width_m": round(-rank[1] * resolution, 3),
        "bilateral_widening_m": round(rank[0] * resolution, 3),
        "angle_degrees": degrees,
    }


def main():
    from evaluate import score
    from seam_geometry import measure
    from seam_merge_probe import merged, screen

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("results", type=Path)
    ap.add_argument("cases", nargs="+")
    args = ap.parse_args()
    for name in args.cases:
        path = args.dataset / name
        meta = json.loads((path / "meta.json").read_text())
        raw = cv2.imread(str(path / "input.pgm"), 0)
        truth = cv2.imread(str(path / "truth.png"), -1)
        pred = cv2.imread(str(args.results / name / "run1/prediction.png"), -1)
        if any(grid is None for grid in (raw, truth, pred)):
            ap.error(f"missing input or prediction for {name}")
        geom = measure(raw, pred, truth)["edges"]
        merge_candidates = set(screen(geom))
        targeted = set(merge_candidates)
        external = meta["source"].startswith("https://")
        metrics, match = score(raw, truth, pred, external)
        # Keep all #22 veto candidates, and adjacency for genuine late rooms.
        focus = {
            "lab_a_scan_furnitures": 10,
            "lab_a_scan_furnitures_trashbins": 10,
            "NLB_furnitures": 55,
            "NLB_furnitures_trashbins": 55,
            "lab_c_scan": 86,
        }.get(path.name)
        focused = {int(p) for p, t in match.items() if int(t) == focus}
        targeted.update(tuple(e["pair"]) for e in geom if focused.intersection(e["pair"]))
        rows = []
        for pair in sorted(targeted):
            rows.append({
                "pair": pair,
                "prior_screen_merge": pair in merge_candidates,
                "truth_match": [int(match[p]) if p in match else None for p in pair],
                **audit_pair(raw, pred, pair, meta["resolution"]),
            })

        hypothetical = [
            tuple(row["pair"]) for row in rows
            if row["prior_screen_merge"] and row["status"] == "no_local_witness"
        ]
        result, _ = score(raw, truth, merged(pred, hypothetical), external)
        print(json.dumps({
            "case": name,
            "focus": focus,
            "focus_iou": [m["room_ious"].get(focus) for m in (metrics, result)],
            "hypothetical_absence_merges": hypothetical,
            "miou": [m["miou"] for m in (metrics, result)],
            "missed_rooms": [m["missed_rooms"] for m in (metrics, result)],
            "room_ious_dropped_by_at_least_0_1": {
                k: [v, result["room_ious"][k]] for k, v in metrics["room_ious"].items()
                if v - result["room_ious"][k] >= 0.1
            },
            "pairs": rows,
        }), flush=True)


if __name__ == "__main__":
    main()
