"""Counterfactual room-label unions; never writes product labels or parameters."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate import score
from late_room_saddle_audit import inspect as inspect_saddle
from room_corpus import meets_gate


def union(pred, pairs):
    groups = {}

    def root(a):
        while a in groups:
            a = groups[a]
        return a

    for a, b in pairs:
        a, b = sorted((root(a), root(b)))
        if a != b:
            groups[b] = a
    lut = np.arange(65536, dtype=np.uint16)
    for p in groups:
        lut[p] = root(p)
    return lut[pred]


def stats(pair_rows):
    measured = [r for r in pair_rows if r["support"] is not None and None not in r["support"]]
    result = {}
    for expected, name in ((True, "same"), (False, "different"), (None, "unknown_ref")):
        result[name] = {"n": sum(r["same_ref"] is expected for r in pair_rows),
                        "measured": sum(r["same_ref"] is expected for r in measured),
                        "flagged": sum(r["same_ref"] is expected and r["no_supported_end"] for r in measured)}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path)
    p.add_argument("seam_rows", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--trace", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    rows = json.loads(args.seam_rows.read_text())
    tables = {}
    read = lambda a: cv2.imread(str(a), cv2.IMREAD_UNCHANGED)
    for f in sorted(args.archives.glob("*/dataset/*/*/truth.png")):
        k = "/".join(f.parts[-3:-1])
        arch = f.parents[3] / "results" / k
        baseline = read(arch / "run1/prediction.png")
        repeat = read(arch / "run2/prediction.png")
        if baseline is None or repeat is None:
            raise ValueError(f"missing one of the two archived repeats: {k}")
        truth = read(f)
        raw = read(f.parent / "input.pgm")
        data = rows[k]
        strata = {"all": data}
        if args.trace is not None:
            saddle = inspect_saddle(f.parent, args.trace / k, arch / "run1")
            eligible = {(r["a"], r["b"]) for r in saddle}
            both = {(r["a"], r["b"]) for r in saddle if r["connected"] and r["raw_connected"]}
            strata["late_eligible"] = [r for r in data if (r["a"], r["b"]) in eligible]
            strata["late_both"] = [r for r in data if (r["a"], r["b"]) in both]
        arms = {"baseline": []} | {k: [(r["a"], r["b"]) for r in v if r["no_supported_end"]]
                                  for k, v in strata.items()}
        scored = {}
        cache = {}
        for arm, pairs in arms.items():
            new = union(baseline, pairs)
            # Repeat the feature-selected union on the second verified equal
            # raster; this is offline transformation, not a C++ candidate run.
            key = tuple(pairs)
            if key not in cache:
                cache[key], _ = score(raw, truth, new, external=k.startswith("ipa/"))
            result = dict(cache[key])
            result.update(status="ok", overlap_pixels=0,
                          exact_label_determinism=bool(np.array_equal(baseline, repeat)
                               and np.array_equal(new, union(repeat, list(reversed(pairs))))))
            result["gate"] = meets_gate(result)
            result["changed_pixels"] = int(np.count_nonzero(new != baseline))
            scored[arm] = result
        tables[k] = {"strata": {k: stats(v) for k,v in strata.items()}, "scored":scored}
    args.out.write_text(json.dumps(tables, sort_keys=True, indent=2) + "\n")
    for corpus in ("synthetic", "ipa"):
        ts = [t for k,t in tables.items() if k.startswith(corpus+"/")]
        for arm in ts[0]["scored"]:
            m = [t["scored"][arm] for t in ts]
            print(corpus, arm, {k: sum(r[k] for r in m) for k in
                   ("gate","missed_rooms","split_excess","merge_excess","exact_label_determinism")},
                  f"map-average mIoU {sum(r['miou'] for r in m)/len(m):.8f}",
                  f"changed maps {sum(bool(r['changed_pixels']) for r in m)}")
            if arm != "baseline":
                for kind in ("same", "different", "unknown_ref"):
                    print(" ", kind, {k: sum(t["strata"][arm][kind][k] for t in ts)
                                       for k in ("n","measured","flagged")})
                conf = Counter((t["scored"]["baseline"]["gate"], t["scored"][arm]["gate"]) for t in ts)
                print(" ", "pass->fail", conf[True,False], "fail->pass", conf[False,True])


if __name__ == "__main__":
    main()
