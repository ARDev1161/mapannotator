"""Verify that disabling the diagnostic PNG does not change semantic output."""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

binary = Path(sys.argv[1]).resolve()
env = {**os.environ, "MAPANNOTATOR_HEADLESS": "1",
       "QT_QPA_PLATFORM": "offscreen",
       "MAPANNOTATOR_RULES_PATH": str(Path(__file__).resolve().parents[1] / "config/rules.yaml")}

w, h = 160, 112
raster = bytes(254 if 8 <= x < w-8 and 8 <= y < h-8 else 0
               for y in range(h) for x in range(w))
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    for tracking in (False, True):
        outcomes = []
        for enabled in (True, False):
            folder = root / (str(tracking)+"-"+str(enabled))
            folder.mkdir()
            (folder / "map.pgm").write_bytes(f"P5\n{w} {h}\n255\n".encode() + raster)
            (folder / "map.yaml").write_text("resolution: 0.05\norigin: [0, 0, 0]\n")
            (folder / "config.yaml").write_text(
                "diagnostics:\n  graph_files: true\n  overlay: " + str(enabled).lower() + "\n"
                "tracking:\n  enabled: " + str(tracking).lower() + "\n  map_id: overlay-test\n  path: zones.json\n")
            r = subprocess.run([str(binary), "map.pgm", "config.yaml"], cwd=folder,
                               env=env, check=True, capture_output=True, timeout=30)
            pddl = re.search(rb"\(define \(problem PROBLEM_NAME\).*?^\)$", r.stderr, re.M | re.S)
            assert pddl, r.stderr
            assert (folder / "segmentation_overlay.png").exists() == enabled
            outcomes.append((pddl.group(), (folder / "graph.dot").read_bytes(),
                             (folder / "zones.json").read_bytes() if tracking else None))
        assert outcomes[0] == outcomes[1], "overlay changed semantic/tracking output"
print("Overlay on/off: identical PDDL, graph and tracking state; image only when enabled.")
