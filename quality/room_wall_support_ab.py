"""Run explicit C++ candidate executables against independently pinned masks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
from pathlib import Path
import subprocess

import cv2
import numpy as np
from evaluate import ROOT, score


def compare(job):
    (case, ref, binary, out, repeats, supported) = job
    src=case/"input.pgm"
    raw=cv2.imread(str(src),0)
    truth=cv2.imread(str(case/"truth.png"),cv2.IMREAD_UNCHANGED)
    meta=json.loads((case/"meta.json").read_text())
    external=meta.get("source","").startswith("http")
    env={**os.environ,"MAPANNOTATOR_HEADLESS":"1","QT_QPA_PLATFORM":"offscreen",
         "MAPANNOTATOR_RULES_PATH":str(ROOT/"config/rules.yaml"),
         "OPENCV_FOR_THREADS_NUM":"1","OMP_NUM_THREADS":"1"}
    images=[]
    profile="supported" if supported else "default"
    for i in range(repeats):
        cwd=out/case.parent.name/case.name/binary.name/profile/str(i)
        cwd.mkdir(parents=True,exist_ok=True)
        conf=case/"input.yaml"
        if supported:
            config=conf.read_text()
            if re.search(r"^segmentation\s*:",config,re.MULTILINE):
                raise ValueError(f"Refusing to overwrite an existing segmentation section: {conf}")
            conf=cwd/"profile.yaml"
            conf.write_text(config+"\nsegmentation:\n  supported_fallback_rays: true\n")
        with (cwd/"run.log").open("w") as log:
            subprocess.run([binary,src,conf],cwd=cwd,env=env,
                stdout=log,stderr=subprocess.STDOUT,timeout=600,check=True)
        pred=cv2.imread(str(cwd/"prediction.png"),cv2.IMREAD_UNCHANGED)
        if pred is None or pred.dtype!=np.uint16 or pred.shape!=truth.shape:
            raise ValueError(f"invalid labels: {cwd}")
        images.append(pred)
    metrics,_=score(raw,truth,images[0],external,max(1,round(.1/meta["resolution"])))
    base=cv2.imread(str(ref/"run1"/"prediction.png"),cv2.IMREAD_UNCHANGED)
    base_metrics=json.loads((ref/"metrics.json").read_text())
    with (cwd/"quality_graph.tsv").open() as f:
        matches=[int(line.split("\t")[1]) for line in f if line.startswith("overlap\t")]
    if len(matches)!=1:
        raise ValueError(f"missing overlap count: {cwd}")
    return {"case":case.parent.name+"/"+case.name,"profile":profile,"baseline":base_metrics,
            "prediction_matches_baseline":np.array_equal(images[0],base),
            "candidate":dict(metrics, overlap_pixels=matches[0], status="ok",
                             exact_label_determinism=(all(np.array_equal(images[0],i) for i in images[1:])
                                                      if repeats>=2 else None))}


IPA_CASES=("Freiburg52_scan","Freiburg101_scan","lab_a_scan","lab_a_scan_furnitures",
           "lab_c_scan","lab_c_scan_trashbins","lab_ipa","lab_ipa_furnitures","NLB","NLB_furnitures",
           "office_f_furnitures","office_i_furnitures")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path)
    p.add_argument("baseline_results",type=Path)
    p.add_argument("candidate",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--ipa-holdout",action="store_true")
    p.add_argument("--supported-fallback",action="store_true",help="Enable the real CLI opt-in; fixture config is copied")
    a=p.parse_args()
    cases=sorted(f.parent for f in a.dataset.resolve().glob("**/truth.png"))
    if a.ipa_holdout:
        cases=[case for case in cases if case.name in IPA_CASES]
        if {case.name for case in cases}!=set(IPA_CASES):
            raise ValueError("missing declared IPA holdout cases")
    if not cases or a.repeats<1 or a.workers<1:
        p.error("need valid cases, repeats and workers")
    jobs=[(case,a.baseline_results.resolve()/case.parent.name/case.name,a.candidate.resolve(),
           a.out.resolve(),a.repeats,a.supported_fallback) for case in cases]
    a.out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(a.workers) as pool, (a.out/"rows.jsonl").open("w") as f:
        for row in pool.map(compare,jobs):
            f.write(json.dumps(row,sort_keys=True)+"\n")
            f.flush()
