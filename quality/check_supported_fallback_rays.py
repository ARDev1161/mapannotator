"""Check the opt-in CLI profile where detached furniture split a room."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from evaluate import ROOT, score


def check(binary, source):
    case = source/"furnished_office"
    raw = cv2.imread(str(case/"input.pgm"),0)
    truth = cv2.imread(str(case/"truth.png"),cv2.IMREAD_UNCHANGED)
    config0=(case/"input.yaml").read_text()
    env={**os.environ,"MAPANNOTATOR_HEADLESS":"1","QT_QPA_PLATFORM":"offscreen",
         "MAPANNOTATOR_RULES_PATH":str(ROOT/"config/rules.yaml")}
    with tempfile.TemporaryDirectory(prefix="room-profile-") as tmp:
        results = {}
        for mode in ("default","disabled","enabled"):
            cwd=Path(tmp)/mode
            cwd.mkdir()
            tail="" if mode=="default" else (
                "\nsegmentation:\n  supported_fallback_rays: " + ("true" if mode=="enabled" else "false")+"\n")
            conf=cwd/"profile.yaml"
            conf.write_text(config0+tail)
            # We require the normal instrumented CLI, not a source-mutated variant.
            passes=[]
            for _ in range(2):
                subprocess.run([binary,case/"input.pgm",conf],env=env,cwd=cwd,
                               stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                               timeout=90,check=True)
                label=cv2.imread(str(cwd/"prediction.png"),cv2.IMREAD_UNCHANGED)
                assert label is not None and label.dtype==np.uint16
                passes.append(label)
            assert np.array_equal(*passes), f"nondeterministic {mode}"
            results[mode]=passes[0]
    assert np.array_equal(results["default"],results["disabled"])
    default,_=score(raw,truth,results["default"])
    proposed,_=score(raw,truth,results["enabled"])
    assert default["pred_zones"]>truth.max()
    assert proposed["pred_zones"]==proposed["truth_zones"]==2
    assert proposed["missed_rooms"]==proposed["split_excess"]==proposed["merge_excess"]==0
    assert proposed["miou"]>=.99
    print(f"supported fallback profile, furnished office: zones "
          f"{default['pred_zones']}→{proposed['pred_zones']}, "
          f"IoU {default['miou']:.5f}→{proposed['miou']:.5f}; "
          "default and explicit off equal, two repeats per arm.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("instrumented_product",type=Path)
    p.add_argument("synthetic_root",type=Path)
    a=p.parse_args()
    check(a.instrumented_product.resolve(), a.synthetic_root.resolve())
