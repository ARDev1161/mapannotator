"""Compare original-grid room maps from a fixed C++ fallback ablation."""
import argparse
import concurrent.futures as cf
import json
from pathlib import Path
import os
import subprocess

import cv2
import numpy as np
from evaluate import ROOT, score


def compare(task):
    case, binaries, out, repeats, timeout=task
    raw=cv2.imread(str(case/"input.pgm"),0)
    truth=cv2.imread(str(case/"truth.png"),cv2.IMREAD_UNCHANGED)
    meta=json.loads((case/"meta.json").read_text())
    external=meta.get("source","").startswith("http")
    env={**os.environ,"MAPANNOTATOR_HEADLESS":"1","QT_QPA_PLATFORM":"offscreen",
         "MAPANNOTATOR_RULES_PATH":str(ROOT/"config/rules.yaml"),"OPENCV_FOR_THREADS_NUM":"1","OMP_NUM_THREADS":"1"}
    rows={}
    for binary in binaries:
        preds=[]
        for i in range(repeats):
            folder=out/case.parent.name/case.name/binary.name/str(i)
            folder.mkdir(parents=True,exist_ok=True)
            with (folder/"log").open("w") as log:
                subprocess.run([binary,case/"input.pgm",case/"input.yaml"],cwd=folder,
                        env=env,stdout=log,stderr=subprocess.STDOUT,timeout=timeout,check=True)
            preds.append(cv2.imread(str(folder/"prediction.png"),cv2.IMREAD_UNCHANGED))
        metrics,_=score(raw,truth,preds[0],external,max(1,round(.1/meta["resolution"])))
        with (folder/"quality_graph.tsv").open() as f:
            overlap=[int(s.split("\t")[1]) for s in f if s.startswith("overlap\t")]
        if len(overlap)!=1:
            raise ValueError(f"missing overlap count: {folder}")
        metrics["overlap_pixels"]=overlap[0]
        rows[binary.name]=dict(metrics,case=case.parent.name+"/"+case.name,status="ok",
                exact_label_determinism=(all(np.array_equal(p,preds[0]) for p in preds[1:])
                                         if repeats>=2 else None))
    rows["candidate_matches_baseline"]=np.array_equal(
        cv2.imread(str(out/case.parent.name/case.name/binaries[0].name/"0"/"prediction.png"),cv2.IMREAD_UNCHANGED),
        cv2.imread(str(out/case.parent.name/case.name/binaries[1].name/"0"/"prediction.png"),cv2.IMREAD_UNCHANGED))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("src",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("baseline",type=Path)
    p.add_argument("capped",type=Path)
    p.add_argument("--workers",default=4,type=int)
    p.add_argument("--timeout",default=600,type=int)
    p.add_argument("--repeats",default=2,type=int)
    a=p.parse_args()
    if a.repeats < 1 or a.workers < 1 or a.timeout < 1:
        p.error("at least one repeat and worker required")
    a.src=a.src.resolve()
    a.out=a.out.resolve()
    binaries=[a.baseline.resolve(),a.capped.resolve()]
    if binaries[0].name==binaries[1].name:
        p.error("use distinct executable names for report keys")
    a.out.mkdir(parents=True,exist_ok=True)
    cases=sorted(p.parent for p in a.src.glob("**/truth.png"))
    if not cases:
        p.error("no reference rasters")
    jobs=[(case,binaries,a.out,a.repeats,a.timeout) for case in cases]
    with cf.ThreadPoolExecutor(a.workers) as pool, (a.out/"rows.jsonl").open("w") as f:
        for row in pool.map(compare,jobs):
            f.write(json.dumps(row,sort_keys=True)+"\n");f.flush()
