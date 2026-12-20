"""Strict raster parity for the narrow main port, with one audited exception."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

OUTPUTS = ("prediction.png", "prediction_aligned.png", "preprocessed.png")

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def compare_case(name, base, candidate, fixtures, recovering):
    paths=[d/name / f"run{i}" for d in (base,candidate) for i in (1,2)]
    signatures=[[digest(p/f) for f in OUTPUTS] for p in paths]
    if signatures[0]!=signatures[1] or signatures[2]!=signatures[3]:
        return 'regression', 'raster changed on repeat'
    old,new=signatures[0],signatures[2]
    if old==new:
        if name=="single_room" and recovering:
            return 'regression', 'the expected single-room fix did not activate'
        return 'identical', ''
    if name!="single_room" or not recovering:
        return 'regression', 'changed: '+', '.join(f for f,a,b in zip(OUTPUTS,old,new) if a!=b)
    if old[2]!=new[2]:
        return 'regression', 'single-room preprocessing changed'
    truth=cv2.imread(str(fixtures/name/'truth.png'),cv2.IMREAD_UNCHANGED)
    a=cv2.imread(str(paths[0]/OUTPUTS[0]),cv2.IMREAD_UNCHANGED)
    b=cv2.imread(str(paths[2]/OUTPUTS[0]),cv2.IMREAD_UNCHANGED)
    if truth is None or a is None or b is None or a.shape!=truth.shape or b.shape!=truth.shape:
        return 'regression', 'single-room raster is invalid'
    if np.any(a) or np.unique(b[b!=0]).size!=1 or not np.array_equal(b>0,truth>0):
        return 'regression', 'single-room change must fill exactly the empty reference room'
    return 'rescued', 'one recovered room matches the reference pixel-for-pixel'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path);p.add_argument('candidate',type=Path);p.add_argument('dataset',type=Path)
    p.add_argument('--expect-count',type=int,required=True);p.add_argument('--allow-single-room-recovery',action='store_true')
    p.add_argument('--report',type=Path,required=True)
    a=p.parse_args()
    def cases(root):
        return {r['case']:r for r in json.loads((root/'summary.json').read_text())}
    l,r=cases(a.base),cases(a.candidate)
    expected={f.parent.relative_to(a.dataset).as_posix() for f in a.dataset.rglob('meta.json')}
    if len(expected)!=a.expect_count or set(l)!=expected or set(r)!=expected:
        raise SystemExit(f'Unexpected coverage: fixtures={len(expected)}, base={len(l)}, candidate={len(r)}')
    rows=[]
    for name in sorted(expected):
        if l[name]['status']!='ok' or r[name]['status']!='ok':
            result,why='regression','CLI failed'
        else:
            result,why=compare_case(name,a.base,a.candidate,a.dataset,a.allow_single_room_recovery)
        rows.append([name,result,why])
    a.report.parent.mkdir(parents=True,exist_ok=True)
    with a.report.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['map','result','detail']);w.writerows(rows)
    counts={k:sum(row[1]==k for row in rows) for k in ('identical','rescued','regression')}
    print(counts)
    for name,result,why in rows:
        if result=='regression':print(name,why)
    return int(counts['regression']!=0)

if __name__=='__main__': raise SystemExit(main())
