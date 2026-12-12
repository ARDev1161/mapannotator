"""Offline audit: hypothesis-screening, not a segmentation change."""
import json, sys
from collections import Counter
from pathlib import Path
import cv2
import numpy as np

def adjacent(pred):
    pairs=set()
    for a,b in ((pred[1:,:],pred[:-1,:]),(pred[:,1:],pred[:,:-1])):
        mask=(a!=b)&(a!=0)&(b!=0)
        pairs.update(tuple(map(int,p)) for p in np.unique(np.sort(np.column_stack((a[mask],b[mask])),axis=1),axis=0))
    return sorted(pairs)

def dominant(truth,pred,label):
    vals,cts=np.unique(truth[pred==label],return_counts=True)
    valid=vals!=0
    if not np.any(valid):
        return 0,0.
    vals,cts=vals[valid],cts[valid]
    i=cts.argmax()
    return int(vals[i]),float(cts[i]/(pred==label).sum())

def distances(free):
    return cv2.distanceTransform(np.pad(free.astype(np.uint8),1),
                                 cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1]


def connected_at_ratio(dt, p, q, cache, ratio):
    if any(not (0<=y<dt.shape[0] and 0<=x<dt.shape[1]) for y,x in (p,q)):
        return None
    h=float(min(dt[p],dt[q]))
    if h<=0:
        return None
    key=h*ratio
    if key not in cache:
        _,cache[key]=cv2.connectedComponents((dt>=key).astype(np.uint8),connectivity=4)
    cc=cache[key]
    return bool(cc[p] and cc[p]==cc[q])


def inspect(case, run, archived, ratio=.95, min_iteration=31, purity=.85):
    truth=cv2.imread(str(case/'truth.png'),-1)
    pred=cv2.imread(str(run/'prediction.png'),-1)
    baseline=cv2.imread(str(archived/'prediction.png'),-1)
    rank=cv2.imread(str(run/'rank.png'),0)
    if any(r is None for r in (truth, pred, baseline, rank)):
        raise ValueError(f"Missing raster: {case}")
    if not np.array_equal(pred,baseline):
        raise ValueError(f'Observer mismatch {case}')
    dt=distances(rank>0)
    raw=cv2.imread(str(case/'input.pgm'),0)
    raw_dt=distances(raw>=254) if raw is not None else None
    seeds={}
    raw_seeds={}
    first={}
    for line in (run/'geomlog').read_text().splitlines():
        if line.startswith("LATE start "):
            i,x,y=map(int,line.split()[2:])
            seeds[i]=(y,x)
        elif line.startswith("LATE raw "):
            i,x,y=map(int,line.split()[2:])
            raw_seeds[i]=(y,x)
        elif line.startswith("LATE extract "):
            i,iteration,n=map(int,line.split()[2:])
            first.setdefault(i,iteration)
    masks={}
    raw_masks={}
    rows=[]
    for a,b in adjacent(pred):
        if max(first.get(a,0),first.get(b,0))<min_iteration or a not in seeds or b not in seeds:
            continue
        connected=connected_at_ratio(dt,seeds[a],seeds[b],masks,ratio)
        if connected is None:
            continue
        raw_connected=None
        if raw_dt is not None and a in raw_seeds and b in raw_seeds:
            raw_connected=connected_at_ratio(raw_dt,raw_seeds[a],raw_seeds[b],raw_masks,ratio)
        ra,pa=dominant(truth,pred,a)
        rb,pb=dominant(truth,pred,b)
        same=ra==rb if ra and rb and min(pa,pb)>=purity else None
        rows.append(dict(a=a,b=b,late=max(first.get(a,0),first.get(b,0)),
                         a_truth=ra,b_truth=rb,a_purity=pa,b_purity=pb,
                         same_ref=same,connected=connected,raw_connected=raw_connected))
    return rows

if __name__=="__main__":
    root,data,out=map(Path,sys.argv[1:])
    cv2.setNumThreads(1)
    results={}
    inputs=sorted(data.glob('*/dataset/*/*/truth.png'))
    populations=Counter(f.parents[1].name for f in inputs)
    if populations!={'synthetic':32,'ipa':78}:
        raise ValueError(f"Unexpected corpus population: {populations}")
    for f in inputs:
        corpus=f.parents[1].name
        case=f.parent.name
        results[f'{corpus}/{case}']=inspect(f.parent,root/corpus/case,
                                           f.parents[3]/'results'/corpus/case/'run1')
    out.write_text(json.dumps(results,sort_keys=True,indent=2)+'\n')
    for c in ('synthetic','ipa'):
        for field in ("connected","raw_connected"):
            print(c,field,Counter((row['same_ref'],row[field]) for k,v in results.items() if k.startswith(c+'/') for row in v))
