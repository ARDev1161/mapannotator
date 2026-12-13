from pathlib import Path
from collections import Counter
import argparse, json, math

p=argparse.ArgumentParser()
p.add_argument('results',type=Path)
p.add_argument('--count',type=int,required=True); a=p.parse_args()
rows=[json.loads(path.read_text()) for path in sorted(a.results.glob("*/*.json"))]
assert len(rows)==a.count and len({(r["group"],r["case"]) for r in rows})==len(rows)
threshold=1e-12
def compare(x,y):
    return 'up' if y>x+threshold else 'down' if y<x-threshold else 'equal'
def strict(m):
    return (m['miou']>=.90 and m['min_room_iou']>=.75 and m['coverage']>=.98 and
            m['truth_zones']==m['pred_zones'] and
            not any(m[k] for k in ('missed_rooms','merge_excess','split_excess','overlap_pixels')))
report={}
for g in ['ipa','synthetic']:
    rr=[r for r in rows if r['group']==g]
    if not rr: continue
    metrics=['miou','merge_excess','split_excess','missed_rooms','overlap_pixels']
    assert all(r['exact_repeat'] and r['candidate']['rank_sha256']==r['r3']['rank_sha256'] for r in rr)
    report[g]=dict(n=len(rr), unchanged_labels=sum(r['unchanged'] for r in rr),
                   proposals=sum(len(r['proposals']) for r in rr),
                   strict_passes={arm:sum(strict(r[arm]) for r in rr) for arm in ['r3','candidate']},
                   mIoU_direction=dict(Counter(compare(r['r3']['miou'],r['candidate']['miou']) for r in rr)),
                   metric_means={arm:{k:sum(r[arm][k] for r in rr)/len(rr) for k in metrics} for arm in ['r3','candidate']},
                   metric_totals={arm:{k:sum(r[arm][k] for r in rr) for k in metrics[1:]} for arm in ['r3','candidate']})
    changed=[]
    for r in rr:
        if r['unchanged']: continue
        x,y=(r[arm]['room_ious'] for arm in ['r3','candidate'])
        assert x.keys()==y.keys()
        room={n:[x[n],y[n]] for n in x if compare(x[n],y[n])!='equal'}
        changed.append(dict(case=r['case'],proposals=r['proposals'],
                            metrics={k:[r[arm][k] for arm in ['r3','candidate']] for k in metrics},
                            iou_deltas=room,
                            regressions=sum(compare(b,c)=='down' for b,c in room.values()),
                            improvements=sum(compare(b,c)=='up' for b,c in room.values())))
    report[g]['changed']=changed
print(json.dumps(report,sort_keys=True,indent=2,allow_nan=False))
