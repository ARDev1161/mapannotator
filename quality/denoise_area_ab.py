"""Isolate the existing occupied-component area filter in the real CLI."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from evaluate import ROOT, score


def config_with_area_off(source):
    # The pinned corpus has no denoise override. Fail closed on new input, so
    # baseline and treatment cannot inadvertently share or override a profile.
    if re.search(r"^\s*denoise\s*:", source, flags=re.MULTILINE):
        raise ValueError("fixture already specifies denoise settings")
    return source.rstrip("\n") + "\ndenoise:\n  comp_out_min_area_m2: 0.0\n"


def pixel_changes(on, off):
    if on.shape != off.shape or not all(x.dtype == np.uint8 and
            np.isin(x, [0, 255]).all() for x in (on, off)):
        raise ValueError("expected same-size binary rank rasters")
    return {"opened": int(((on != 0) & (off == 0)).sum()),
            "closed": int(((on == 0) & (off != 0)).sum())}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_digest(a):
    h = hashlib.sha256(f"{a.dtype}:{a.shape}:".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def measure(binary, case, workspace, repeat, timeout):
    raw = cv2.imread(str(case / "input.pgm"), cv2.IMREAD_GRAYSCALE)
    truth = cv2.imread(str(case / "truth.png"), cv2.IMREAD_UNCHANGED)
    meta = json.loads((case / "meta.json").read_text())
    resolution = meta["resolution"]
    external = meta.get("source", "").startswith("http")
    env = {**os.environ, "MAPANNOTATOR_HEADLESS": "1", "QT_QPA_PLATFORM": "offscreen",
           "MAPANNOTATOR_RULES_PATH": str(ROOT / "config/rules.yaml")}
    have_config = case / "input.yaml"
    off_yaml = workspace / "only-obstacle-area-disabled.yaml"
    off_yaml.write_text(config_with_area_off(have_config.read_text()))
    configs = {"default": have_config, "obstacle_area_off": off_yaml}
    results, rank = {}, {}
    for name, cfg in configs.items():
        seen = []
        for n in range(repeat):
            wd = workspace / f"{name}-{n}"
            wd.mkdir()
            r = subprocess.run([str(binary), str(case / "input.pgm"), str(cfg)],
                               env=env, cwd=wd, check=False, capture_output=True,
                               text=True, timeout=timeout)
            if r.returncode:
                raise RuntimeError(f"{case.name}/{name}: CLI {r.returncode}: {r.stderr[-2000:]}")
            pred = cv2.imread(str(wd / "prediction.png"), cv2.IMREAD_UNCHANGED)
            pre = cv2.imread(str(wd / "preprocessed.png"), cv2.IMREAD_UNCHANGED)
            if pred is None or pred.dtype != np.uint16 or pre is None or pre.dtype != np.uint8:
                raise ValueError(f"{case.name}/{name} missing prediction or rank")
            seen.append((array_digest(pred), array_digest(pre)))
            if n == 0:
                metrics, _ = score(raw, truth, pred, external, max(1, round(.1 / resolution)))
                overlap = (wd / "quality_graph.tsv").read_text().splitlines()[0].split("\t")
                if overlap[0] != "overlap":
                    raise ValueError("missing overlap measure")
                results[name] = {**metrics, "overlap_pixels": int(overlap[1]),
                                 "label_sha256": seen[0][0], "rank_sha256": seen[0][1]}
                rank[name] = pre
        results[name]["exact_label_and_rank_repeat"] = len(set(seen)) == 1
    result = dict(resolution_m=resolution, input_sha256=digest(case / "input.pgm"),
                  truth_sha256=digest(case / "truth.png"), baseline_yaml_sha256=digest(have_config),
                  repeats=repeat, **results)
    result["default_minus_disabled_rank"] = pixel_changes(rank["default"], rank["obstacle_area_off"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("dataset", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--case", action="append", default=[])
    args = p.parse_args()
    if args.repeat < 2 or not 0 <= args.shard < args.shards:
        p.error("two repeats and a valid shard are required")
    cv2.setNumThreads(1)
    root = args.dataset.resolve()
    selected = sorted(m.parent for m in root.rglob("meta.json"))
    if args.case:
        selected = [c for c in selected if c.name in args.case]
        if {c.name for c in selected} != set(args.case):
            p.error("unknown case")
    selected = selected[args.shard::args.shards]
    if not selected:
        p.error("no cases")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    for case in selected:
        with TemporaryDirectory(prefix="map-area-ab-") as folder:
            row = measure(args.binary.resolve(), case, Path(folder), args.repeat, args.timeout)
        results[case.relative_to(root).as_posix()] = row
        print(case.name, row["default_minus_disabled_rank"],
              *(round(row[n]["miou"], 6) for n in ("default", "obstacle_area_off")), flush=True)
        args.report.write_text(json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n")
    if any(not row[k]["exact_label_and_rank_repeat"] for row in results.values()
           for k in ("default", "obstacle_area_off")):
        raise SystemExit("Output was not repeatable")


if __name__ == "__main__":
    main()
