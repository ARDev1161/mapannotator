"""Measure longitudinal raw-raster support at the ends of predicted room interfaces."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np


def interfaces(pred):
    """Index each unequal, nonzero 4-neighbor interface by the two output IDs."""
    chunks = []
    for axis in (0, 1):
        a, b = (pred[:-1], pred[1:]) if axis == 0 else (pred[:, :-1], pred[:, 1:])
        y, x = np.where((a != 0) & (b != 0) & (a != b))
        midpoints = np.column_stack((x, y)).astype(float)
        midpoints[:, 1-axis] += 0.5
        chunks.append((np.sort(np.column_stack((a[y, x], b[y, x])), axis=1), midpoints))
    ids, xy = (np.concatenate(items) for items in zip(*chunks))
    keys, inv = np.unique(ids, axis=0, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    return {tuple(map(int, k)): xy[split] for k, split in zip(keys, np.split(order, np.cumsum(np.bincount(inv))[:-1]))}


def end_support(raw, prediction_points, resolution):
    if len(prediction_points) < 3:
        return None
    center = prediction_points.mean(axis=0)
    centered = prediction_points - center
    eig, axes = np.linalg.eigh(centered.T @ centered)
    # Avoid regarding a winding or isotropic whole boundary as one straight segment.
    if eig[1] == 0 or eig[1] < 9 * eig[0]:
        return None
    t = axes[:, 1]
    # eigenvectors have arbitrary sign; pick a fixed direction.
    if t[np.argmax(np.abs(t))] < 0:
        t = -t
    n = np.array([-t[1], t[0]])
    projections = centered @ t
    if (projections.max() - projections.min()) * resolution < .15:
        return None

    forward = np.arange(0, math.ceil(.45 / resolution) + 1)
    lateral = np.arange(-math.ceil(.10 / resolution), math.ceil(.10 / resolution) + 1)
    samples = []
    for sign, stop in ((-1, projections.min()), (1, projections.max())):
        grid = (center + (stop + sign * forward[:, None, None]) * t
                + lateral[None, :, None] * n)
        x, y = np.floor(grid + .5).astype(int).transpose(2, 0, 1)
        valid = (x >= 0) & (x < raw.shape[1]) & (y >= 0) & (y < raw.shape[0])
        values = np.full(valid.shape, 205, np.uint8)
        values[valid] = raw[y[valid], x[valid]]
        # 205 and intermediate grayscale are unknown, not wall. If any
        # traversed row is wholly unknown/out of bounds it cannot certify absence.
        wall = (values <= 64).any(axis=1)
        known = ((values <= 64) | (values >= 254)).any(axis=1)
        hits = np.flatnonzero(wall[:math.floor(.20 / resolution + 1e-9) + 1])
        if not len(hits):
            score = 0. if known.all() else None
        else:
            i = hits[0]
            tail = slice(i, i + math.ceil(.25 / resolution) + 1)
            score = float(wall[tail].mean()) if known[tail].all() else None
        samples.append(score)
    return samples


def dominant(truth, mask):
    labels, counts = np.unique(truth[mask], return_counts=True)
    i = np.argmax(np.where(labels != 0, counts, -1))
    return int(labels[i]), float(counts[i] / mask.sum())


def inspect(raw, pred, truth, resolution):
    if raw.shape != pred.shape or pred.shape != truth.shape or not (0 < resolution <= .1):
        raise ValueError("incompatible benchmark rasters or unsupported sampling resolution")
    edges = interfaces(pred)
    # Features never depend on reference labels or purity.
    measured = {pair: end_support(raw, xy, resolution) for pair, xy in edges.items()}
    ds = {label: dominant(truth, pred == label) for label in {v for p in edges for v in p}}
    rows = []
    for (a, b), support in measured.items():
        ra, pa = ds[a]
        rb, pb = ds[b]
        same = ra == rb if ra and rb and min(pa, pb) >= .85 else None
        candidate = support is not None and None not in support and max(support) < .75
        rows.append(dict(a=a, b=b, refs=[ra, rb], purity=[pa, pb], same_ref=same,
                         edge_steps=len(edges[a,b]), support=support, no_supported_end=candidate))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--trace", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    rows = {}
    for truth_path in sorted(args.archives.glob("*/dataset/*/*/truth.png")):
        case = truth_path.parent
        corpus = case.parent.name
        name = f"{corpus}/{case.name}"
        read = lambda path: cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        pred = read(case.parents[2] / "results" / name / "run1/prediction.png")
        run = args.trace / name if args.trace is not None else None
        if run is not None and not np.array_equal(pred, read(run / "prediction.png")):
            raise ValueError(f"baseline mismatch {name}")
        resolution = float(re.search(r"^resolution:\s*([0-9.]+)", (case/"input.yaml").read_text(), re.M)[1])
        data = inspect(read(case/"input.pgm"), pred, read(truth_path), resolution)
        if run is not None:
            first = {}
            for label, iteration in re.findall(r"^LATE extract (\d+) (\d+) \d+$", (run / "geomlog").read_text(), re.M):
                first.setdefault(int(label), int(iteration))
            for r in data:
                r["late"] = max(first.get(r["a"], 0), first.get(r["b"], 0))
        rows[name] = data
    population = Counter(key.split("/")[0] for key in rows)
    if population != {"ipa":78, "synthetic":32}:
        raise ValueError(f"wrong benchmark population: {population}")
    args.out.write_text(json.dumps(rows, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
