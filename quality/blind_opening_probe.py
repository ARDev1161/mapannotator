"""Offline, occupancy-only opening candidates; no segmentation or navigation writes."""
import json
import math

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from opening_fixture_probe import CONNECTIVITY, FREE, OCCUPIED, axes, fixture_matrix, observe, render


def center_open_gap(raw, resolution, at, angle):
    """Refine the proposed pose by the midpoint between its observed wall shoulders."""
    rad = math.radians(angle)
    tangent = np.array((-math.sin(rad), math.cos(rad)))
    origin = (np.asarray(raw.shape[::-1]) - 1) * .5
    start = np.asarray(at)
    stops = []
    for sign in (-1, 1):
        for i in range(1, math.ceil(1.35 / (resolution / 3)) + 1):
            distance = sign * i * resolution / 3
            x, y = np.rint(origin + (start + distance * tangent) / resolution).astype(int)
            if not (0 <= y < raw.shape[0] and 0 <= x < raw.shape[1]):
                return at
            if raw[y, x] != FREE:
                stops.append(distance)
                break
    if len(stops) != 2:
        return at
    return tuple(map(float, start + sum(stops) / 2 * tangent))


def propose(raw, resolution, *, observer=observe):
    """Use only the original occupied cells and resolution, no predicted or reference masks."""
    if raw.ndim != 2 or min(raw.shape) < 3 or not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("need 2-D occupancy and a positive metric cell size")
    skeleton = skeletonize(raw == OCCUPIED)
    k = np.ones((3, 3), np.uint8)
    k[1, 1] = 0
    degree = ndimage.convolve(skeleton.astype(np.uint8), k, mode="constant")
    tips = np.argwhere(skeleton & (degree == 1))
    if len(tips) < 2:
        return []
    origin = (np.asarray(raw.shape) - 1) * .5
    proposals = []
    for i, j in sorted(cKDTree(tips * resolution).query_pairs(2.65)):
        a, b = tips[i], tips[j]
        dy, dx = (b - a) * resolution
        if math.hypot(dx, dy) < .35:
            continue
        y, x = ((a + b) * .5 - origin) * resolution
        normal = (math.degrees(math.atan2(dy, dx)) - 90) % 180
        # Quantized tip centers are noisy. Test a fixed local normal neighborhood.
        found = []
        for da in (0, -5, 5, -10, 10, -15, 15):
            angle = (normal + da) % 180
            rad = math.radians(angle)
            for shift in (0., -.05, .05, -.10, .10):
                at = (float(x + shift * math.cos(rad)), float(y + shift * math.sin(rad)))
                row = observer(raw, resolution, angle, offset_xy_m=at)
                if row["wall_backed"] and row["cut"] in ("alternate", "disconnects"):
                    mid = center_open_gap(raw, resolution, at, angle)
                    refined = observer(raw, resolution, angle, offset_xy_m=mid)
                    if refined["wall_backed"] and refined["cut"] in ("alternate", "disconnects"):
                        found.append((abs(da), abs(shift), mid, angle, refined))
        if found:
            _, _, at, angle, result = min(found, key=lambda row: row[:2])
            proposals.append({"xy_m": list(at), "bearing_deg": angle, **result})
    # Collapse neighboring pairs without picking according to truth or graph cuts.
    out = []
    for candidate in proposals:
        if all(math.dist(candidate["xy_m"], row["xy_m"]) > .24 for row in out):
            out.append(candidate)
    return sorted(out, key=lambda c: c["xy_m"])


def joint_witness(raw, resolution, candidates):
    """Do cuts jointly separate the same pair of free regions at each proposed aperture?"""
    if not candidates:
        return "no_candidates"
    original = raw == FREE
    intact, _ = ndimage.label(original, structure=CONNECTIVITY)
    remaining = original.copy()
    origin = (np.asarray(raw.shape[::-1]) - 1) * .5
    sides = []
    for candidate in candidates:
        x, y = candidate["xy_m"]
        angle = candidate["bearing_deg"]
        rad = math.radians(angle)
        c, s = math.cos(rad), math.sin(rad)
        u, v = axes(raw.shape, resolution, angle)
        cap = candidate["width_m"] / 2 + 2 * resolution
        remaining &= ~((abs(u - x*c - y*s) <= 1.5*resolution) &
                       (abs(v + x*s - y*c) <= cap))
        pair = []
        for d in (-.60, .60):
            px, py = np.rint(origin + np.array((x + c*d, y + s*d)) / resolution).astype(int)
            if not (0 <= py < raw.shape[0] and 0 <= px < raw.shape[1]):
                return "unresolved"
            pair.append((py, px))
        sides.append(pair)
    after, _ = ndimage.label(remaining, structure=CONNECTIVITY)
    original_id, separated = None, None
    for a, b in sides:
        pair = tuple(sorted((int(after[a]), int(after[b]))))
        if not intact[a] or intact[a] != intact[b] or not pair[0] or pair[0] == pair[1]:
            return "unresolved"
        if original_id is None:
            original_id, separated = intact[a], pair
        if original_id != intact[a] or separated != pair:
            return "unresolved"
    return "separates"


def angle_distance(a, b):
    return abs((a - b + 90) % 180 - 90)


def score(case, *, observer=observe):
    """Fixture metadata is used only after predictions, for center/bearing scoring."""
    raw, resolution = render(case)
    predictions = propose(raw, resolution, observer=observer)
    v_centers = {"wide_door": (0.,), "offset_door": (-.35,), "two_doors": (0., 2.75)}.get(case.kind, ())
    rad = math.radians(case.angle_deg)
    remaining = set(range(len(predictions)))
    hits = 0
    for v in v_centers:
        xy = (-math.sin(rad)*v, math.cos(rad)*v)
        near = sorted((math.dist(predictions[i]["xy_m"], xy), i) for i in remaining
                      if angle_distance(predictions[i]["bearing_deg"], case.angle_deg) <= 15)
        if near and near[0][0] <= .22:
            remaining.remove(near[0][1])
            hits += 1
    return {"case": case.name, "kind": case.kind, "hits": hits, "expected": len(v_centers),
            "extra": len(remaining), "candidates": predictions,
            "joint": joint_witness(raw, resolution, predictions)}


if __name__ == "__main__":
    print(json.dumps([score(case) for case in fixture_matrix()], indent=2, sort_keys=True))
