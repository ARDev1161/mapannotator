"""Run instrumented CLI on each case and evaluate independently in source pixels."""
import argparse
import csv
import html
import json
import os
from pathlib import Path
import subprocess
import time

from room_gate import reference_hold

import cv2
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent

def edges(a):
    result=set()
    for x,y in [(a[:,:-1],a[:,1:]),(a[:-1,:],a[1:,:])]:
        valid=(x>0)&(y>0)&(x!=y)
        result.update(tuple(sorted(map(int,p))) for p in np.unique(np.stack([x[valid],y[valid]],axis=1),axis=0))
    return result

def boundary(a):
    b=np.zeros(a.shape,bool)
    for x,y,out in [(a[:,:-1],a[:,1:],b[:,:-1]),(a[:-1,:],a[1:,:],b[:-1,:])]:
        out |= (x>0)&(y>0)&(x!=y)
    return b

def prf(tp, pred, truth):
    p=tp/pred if pred else float(not truth)
    r=tp/truth if truth else float(not pred)
    return p,r,2*p*r/(p+r) if p+r else 0.

def score(raw,truth,pred,external=False,tolerance=2):
    if raw.shape!=truth.shape or truth.shape!=pred.shape:
        raise ValueError("raster shape mismatch")
    valid=truth>0
    if not valid.any(): raise ValueError("empty reference")
    # IPA separator lines are not obstacle pixels; ignore them in instance matching.
    domain=valid | (raw<250 if external else np.ones(raw.shape,bool))
    tids=np.unique(truth[valid]); pids=np.unique(pred[(pred>0)&domain])
    ta=np.array([(truth==t).sum() for t in tids])
    pa=np.array([((pred==p)&domain).sum() for p in pids])
    inter=np.zeros((len(tids),len(pids)),np.int64)
    if len(pids):
        v=valid&(pred>0)
        np.add.at(inter,(np.searchsorted(tids,truth[v]),np.searchsorted(pids,pred[v])),1)
    iou=inter/np.maximum(1,ta[:,None]+pa[None,:]-inter)
    rr,cc=linear_sum_assignment(-iou)
    match={int(pids[c]):int(tids[r]) for r,c in zip(rr,cc) if inter[r,c]>0}
    # Unmatched references count as zero. Extra predictions are penalized separately.
    miou=float(iou[rr,cc].sum()/len(tids))
    room_ious={int(t):0.0 for t in tids}
    for r,c in zip(rr,cc):
        room_ious[int(tids[r])]=float(iou[r,c])
    min_room_iou=min(room_ious.values())
    missed_rooms=sum(v<.5 for v in room_ious.values())
    pq_matches=[(r,c) for r,c in zip(rr,cc) if iou[r,c]>.5]
    tp=len(pq_matches)
    pq=float(sum(iou[r,c] for r,c in pq_matches)/(tp+.5*(len(tids)+len(pids)-2*tp)))
    coverage=float((valid&(pred>0)).sum()/valid.sum())
    # For synthetic noise, isolated black pixels inside intended space are not true obstacles.
    leakage=float(((pred>0)&~valid&(raw<100)).sum()/max(1,(pred>0).sum()))
    unknown=float(((pred>0)&~valid&(raw>=100)&(raw<250)).sum()/max(1,(pred>0).sum()))
    significant=inter>=np.maximum(1,ta[:,None]*.05)
    split=int(np.maximum(0,significant.sum(axis=1)-1).sum())
    merged=int(np.maximum(0,significant.sum(axis=0)-1).sum())
    tb=boundary(truth); pb=boundary(pred)&valid
    if tb.any() and pb.any():
        precision=float((ndimage.distance_transform_edt(~tb)[pb]<=tolerance).mean())
        recall=float((ndimage.distance_transform_edt(~pb)[tb]<=tolerance).mean())
        bf=2*precision*recall/(precision+recall) if precision+recall else 0.
    else:
        bf=float(not tb.any() and not pb.any())
    disconnected=sum(ndimage.label(pred==p)[1]>1 for p in pids)
    return {"miou":miou,"min_room_iou":min_room_iou,"missed_rooms":missed_rooms,"room_ious":room_ious,"pq":pq,"coverage":coverage,"boundary_f1":bf if not external else None,
            "obstacle_leakage":leakage,"unknown_leakage":unknown,"split_excess":split,
            "merge_excess":merged,"truth_zones":len(tids),"pred_zones":len(pids),
            "disconnected_zones":int(disconnected)},match

def graph_score(path,truth,match,external):
    nodes=set(); es=set(); overlap=None
    for row in csv.reader(path.open(),delimiter="\t"):
        if row[0]=="overlap": overlap=int(row[1])
        elif row[0]=="node": nodes.add(int(row[1]))
        elif row[0]=="edge": es.add(tuple(sorted(map(int,row[1:3]))))
    if overlap is None: raise ValueError("missing overlap counter")
    expected=edges(truth)
    mapped={tuple(sorted([match[a],match[b]])) for a,b in es if a in match and b in match}
    p,r,f=prf(len(mapped&expected),len(es),len(expected))
    return {"graph_nodes":len(nodes),"graph_edges":len(es),"overlap_pixels":overlap,
            "graph_precision":None if external else p,"graph_recall":None if external else r,
            "graph_f1":None if external else f,"graph_dangling_edges":sum(a not in nodes or b not in nodes for a,b in es)}

def colorize(raw,labels):
    rgb=cv2.cvtColor(raw,cv2.COLOR_GRAY2BGR)
    for k in np.unique(labels):
        if k:
            rng=np.random.default_rng(int(k))
            rgb[labels==k]=rng.integers(65,235,3)
    return rgb

def panels(out,raw,truth,pred,match):
    parts=[cv2.cvtColor(raw,cv2.COLOR_GRAY2BGR),colorize(raw,truth),colorize(raw,pred)]
    labels=["Input","Reference" if match is not None else "Raw segments (not scored)","Prediction"]
    if match is not None:
        mapped=np.zeros_like(pred)
        for p,t in match.items(): mapped[pred==p]=t
        error=cv2.cvtColor(raw,cv2.COLOR_GRAY2BGR)
        error[(truth>0)&(mapped!=truth)]=(30,30,240)
        error[(truth==0)&(pred>0)]=(230,70,200)
        parts.append(error)
        labels.append("Errors: red / magenta")
    for part,label in zip(parts,labels):
        cv2.rectangle(part,(0,0),(part.shape[1],22),(30,30,30),-1)
        cv2.putText(part,label,(5,16),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
    cv2.imwrite(str(out/"comparison.png"),np.concatenate(parts,axis=1))
    cv2.imwrite(str(out/"reference.png"),truth)
    cv2.imwrite(str(out/"reference_preview.png"),colorize(raw,truth))

def run(binary,case,out,timeout,repeat):
    out.mkdir(parents=True,exist_ok=True)
    raw=cv2.imread(str(case/"input.pgm"),0)
    truth=cv2.imread(str(case/"truth.png"),cv2.IMREAD_UNCHANGED)
    meta=json.loads((case/"meta.json").read_text())
    external=meta.get("source","").startswith("http")
    env={**os.environ,"MAPANNOTATOR_HEADLESS":"1","QT_QPA_PLATFORM":"offscreen",
         "MAPANNOTATOR_RULES_PATH":str(ROOT/"config/rules.yaml")}
    result={"status":"error"}
    try:
        predictions=[]; graphs=[]; times=[]
        for i in range(repeat):
            wd=out/f"run{i+1}"
            wd.mkdir(exist_ok=True)
            t=time.monotonic()
            with (wd/"stdout.log").open("w") as stdout,(wd/"stderr.log").open("w") as stderr:
                r=subprocess.run([str(binary),str(case/"input.pgm"),str(case/"input.yaml")],
                    cwd=wd,env=env,stdout=stdout,stderr=stderr,timeout=timeout)
            times.append(time.monotonic()-t)
            if r.returncode: raise RuntimeError(f"CLI exit {r.returncode}")
            pred=cv2.imread(str(wd/"prediction.png"),cv2.IMREAD_UNCHANGED)
            if pred is None or pred.dtype!=np.uint16: raise ValueError("missing 16-bit prediction")
            predictions.append(pred)
            graphs.append(wd/"quality_graph.tsv")
        pred=predictions[0]
        deterministic=all(np.array_equal(pred,p) for p in predictions)
        result={"status":"ok","reference_source":meta.get("reference"),
                "runtime_sec":round(float(np.median(times)),3),
                "exact_label_determinism":deterministic,"warnings":[]}
        if reference_hold(result):
            result["reference_status"]="held_unreliable"
            panels(out,raw,truth,pred,None)
        else:
            metrics,match=score(raw,truth,pred,external,max(1,round(.1/meta["resolution"])))
            metrics.update(graph_score(graphs[0],truth,match,external))
            result.update(metrics)
            panels(out,raw,truth,pred,match)
            if result["miou"]<.85: result["warnings"].append("low mean IoU")
            if result["min_room_iou"]<.75: result["warnings"].append("individual room IoU below 0.75")
            if result["missed_rooms"]: result["warnings"].append("missed rooms")
            if result["pred_zones"]!=result["truth_zones"]: result["warnings"].append("zone count mismatch")
            if result["split_excess"] or result["merge_excess"]: result["warnings"].append("split/merge error")
            if not external and result["graph_f1"]<.95: result["warnings"].append("graph mismatch")
            if result["coverage"]<.95: result["warnings"].append("low coverage")
            if result["obstacle_leakage"]>.01: result["warnings"].append("obstacle leakage")
            if result["overlap_pixels"]: result["warnings"].append("overlapping masks")
        if not deterministic: result["warnings"].append("label raster changed between runs")
    except Exception as e:
        result={"status":"error","error":str(e)}
    (out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result

def report(out,rows):
    published = []
    for row in rows:
        held = reference_hold(row)
        record = ({k: row.get(k) for k in ("case", "status", "reference_source",
                                           "exact_label_determinism")} if held else row)
        published.append({**record, "reference_status": "held_unreliable" if held else "provisional"})
    (out/"summary.json").write_text(json.dumps(published,indent=2,allow_nan=False))
    fields=sorted({k for r in published for k in r if k!="warnings"})
    with (out/"summary.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        writer.writeheader();writer.writerows(published)
    blocks=[]
    for row in sorted(rows,key=lambda r:r.get("miou",-1)):
        name=row["case"]
        held=reference_hold(row)
        shown=row if not held else {"status":row["status"],"reference_source":row.get("reference_source"),
                                    "note":"Unreliable room annotation: metrics excluded pending label review"}
        caption=html.escape(json.dumps(shown,ensure_ascii=False))
        image=f'<img loading="lazy" src="{html.escape(name)}/comparison.png">' if row["status"]=="ok" else ""
        if held and image:
            image='<p>Raw reference fragments shown for diagnosis only.</p>'+image
        blocks.append(f"<section><h2>{html.escape(name)}</h2><pre>{caption}</pre>{image}</section>")
    (out/"index.html").write_text('<!doctype html><meta charset="utf-8"><title>Map quality</title>'
      '<style>body{font:15px sans-serif;background:#fff;color:#222;margin:24px}img{max-width:100%;height:auto}pre{white-space:pre-wrap}section{border-bottom:1px solid #ddd;padding:12px}</style>'
      '<h1>MapAnnotator quality — worst IoU first</h1>'+"".join(blocks))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--timeout",type=int,default=120)
    p.add_argument("--repeat",type=int,default=2)
    p.add_argument("--baseline",type=Path,help="Compare with recorded pre-fix measurements")
    p.add_argument("--strict",action="store_true",help="Fail provisional quality warnings as well as execution failures")
    a=p.parse_args()
    if a.repeat<2: p.error("repeat must be at least 2")
    a.out.mkdir(parents=True,exist_ok=True)
    cases=sorted(a.dataset.rglob("meta.json"))
    if not cases: raise SystemExit("No dataset cases")
    rows=[]
    for meta in cases:
        case=meta.parent
        name=case.relative_to(a.dataset).as_posix()
        r=run(a.binary.resolve(),case.resolve(),a.out/name,a.timeout,a.repeat)
        rows.append({"case":name,**r})
        print(name,r,flush=True)
        report(a.out,rows)
    if a.baseline:
        baseline=json.loads(a.baseline.read_text())["cases"]
        held={row["case"] for row in rows if reference_hold(row)}
        comparisons=[]
        for row in rows:
            previous=baseline.get(row["case"])
            if previous and row["status"]=="ok" and row["case"] not in held:
                comparisons.append({"case":row["case"],"before":previous,
                    "after":{k:row[k] for k in previous if k in row},
                    "delta_miou":row["miou"]-previous["miou"]})
        expected=len(baseline.keys()-held)
        if not expected or len(comparisons)!=expected:
            print("Baseline coverage mismatch",len(comparisons),expected,flush=True)
            return 1
        result={"cases":comparisons,
                "mean_before":float(np.mean([r["before"]["miou"] for r in comparisons])),
                "mean_after":float(np.mean([r["after"]["miou"] for r in comparisons])),
                "regressions":[r["case"] for r in comparisons if r["delta_miou"]<-.05]}
        (a.out/"baseline_comparison.json").write_text(json.dumps(result,indent=2))
        print("BASELINE:",result["mean_before"],"->",result["mean_after"],"regressions:",result["regressions"],flush=True)
    if any(r["status"]!="ok" for r in rows): return 1
    if a.strict and any(r.get("warnings") for r in rows): return 1
    return 0

if __name__=="__main__": raise SystemExit(main())
