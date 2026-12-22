"""End-to-end check against an independently drawn two-room fixture."""
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


def run(binary, config, edit=None):
    truth = np.zeros((240, 360), np.uint8)
    truth[20:220, 20:155] = 1
    truth[20:220, 205:340] = 2
    raw = np.where(truth, 254, 0).astype(np.uint8)
    if edit:
        edit(raw)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "config").symlink_to(Path(config).parent / "config", target_is_directory=True)
        assert cv2.imwrite(str(path / "input.pgm"), raw)
        (path / "input.yaml").write_text("resolution: 0.05\norigin: [2.0, -3.0, 0.3]\n")
        subprocess.run([binary, "input.pgm", config], cwd=tmp, check=True,
                       env={**os.environ, "MAPANNOTATOR_HEADLESS": "1"},
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
        actual = cv2.imread(str(path / "prediction.png"), cv2.IMREAD_UNCHANGED)
        graph = (path / "quality_graph.tsv").read_text().splitlines()
    assert actual is not None and actual.shape == truth.shape
    return truth, actual, graph


def main():
    binary, config = (str(Path(p).resolve()) for p in sys.argv[1:3])
    truth, actual, graph = run(binary, config)
    assert np.array_equal(truth > 0, actual > 0), (
        f"expected {np.count_nonzero(truth)} observed room cells, got {np.count_nonzero(actual)}"
    )
    owners = [np.unique(actual[truth == label]).tolist() for label in (1, 2)]
    assert all(len(labels) == 1 for labels in owners) and owners[0] != owners[1], owners
    assert graph.count("overlap\t0") == 1 and not any(x.startswith("edge\t") for x in graph), graph
    nodes = [line.split("\t") for line in graph if line.startswith("node\t")]
    assert {int(n[1]) for n in nodes} == {owners[0][0], owners[1][0]}, nodes
    for _, label, x, y, *_ in nodes:
        rows, cols = np.nonzero(actual == int(label))
        # Independent raw cell-centre projection; graph output uses default
        # iostream precision, hence a sub-millimetre tolerance here.
        u = (math.floor(float(cols.mean()) + 0.5) + 0.5) * 0.05
        v = (truth.shape[0] - math.floor(float(rows.mean()) + 0.5) - 0.5) * 0.05
        assert abs(float(x) - (2 + u * math.cos(0.3) - v * math.sin(0.3))) < 0.0001
        assert abs(float(y) - (-3 + u * math.sin(0.3) + v * math.cos(0.3))) < 0.0001
    _, repeat, _ = run(binary, config)
    assert np.array_equal(actual, repeat), "unstable room ids"
    _, unknown_rim, _ = run(binary, config, lambda raw: raw.__setitem__((19, 80), 205))
    if os.environ.get("MAPANNOTATOR_METHOD", "clearance") == "gaussian":
        # No seed and no fallback: the gaussian method yields no zone at all.
        assert not np.any(unknown_rim), "fallback inferred a wall from unknown"
    else:
        # The clearance method still segments the room the crop kept; the
        # fallback must not bring back the second room.
        rooms = [label for label in (1, 2) if np.any(unknown_rim[truth == label])]
        assert len(rooms) <= 1, "fallback inferred a wall from unknown"
    print("Two disjoint rooms: exact masks, deterministic IDs, no overlap/edge; unknown rim rejected.")


if __name__ == "__main__":
    main()
