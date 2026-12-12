"""Score projected ownership and first-marker counterfactuals in Office G."""
from pathlib import Path
import argparse,json
import cv2
import numpy as np

from evaluate import score

def img(p):
    im=cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
    if im is None or im.ndim!=2:
        raise ValueError(str(p))
    return im

def counts(m):
    v,n=np.unique(m,return_counts=True)
    return dict(zip(map(int,v),map(int,n)))

def projection(trace):
    rows=[l.split()[2:] for l in trace if l.startswith("OFF crop ")]
    if len(rows)!=1 or len(rows[0])!=7:
        raise ValueError("expected one exact alignment record")
    row=rows[0]
    w,h,aw,ah,x,y=map(int,row[:6])
    matrix=cv2.getRotationMatrix2D((w/2,h/2),float(row[-1]),1.)
    def convert(crop):
        aligned=np.zeros((ah,aw),dtype=crop.dtype)
        aligned[y:y+crop.shape[0],x:x+crop.shape[1]]=crop
        return cv2.warpAffine(aligned,matrix,(w,h),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
    return convert

def analyze(path,name,archive,refs=(2,19)):
    dataset=archive/'dataset/ipa'/name
    truth=img(dataset/'truth.png')
    raw=img(dataset/'input.pgm')
    archived=img(archive/'results/ipa'/name/'run1'/'prediction.png')
    runs=(path/'trace').read_text().splitlines()
    to_raw=projection(runs)
    labels={int(l[2]):tuple(map(int,l[3:])) for line in runs if (l:=line.split())[:2]==['LATE','raw']}
    attempts={int(l[2]):tuple(map(int,l[3:])) for line in runs if (l:=line.split())[:2]==['OFF','attempt']}
    gauss={int(l[2]):tuple(map(int,l[3:])) for line in runs if (l:=line.split())[:2]==['LATE','extract']}
    restored={int(l[2]):tuple(map(int,l[3:])) for line in runs if (l:=line.split())[:2]==['LATE','restore']}
    areas={(l[2],int(l[3])):int(l[4]) for line in runs if (l:=line.split())[:2]==['OFF','area']}
    fallback={int(l[2]):int(l[3]) for line in runs if (l:=line.split())[:2]==['LATE','fallback']}
    final=img(path/'prediction.png')
    stages={f.stem.removeprefix('owners-'):to_raw(img(f)) for f in sorted(path.glob('owners-*.png'))}
    stages['final']=final
    overlap={}
    occupied=path/'fallback-occupied.png'
    if occupied.exists():
        _, comps = cv2.connectedComponents((img(occupied)==0).astype('uint8'),connectivity=4)
        comps=to_raw(comps.astype('uint16'))
    else:
        comps=None
    _, raw_components=cv2.connectedComponents((raw>=254).astype('uint8'),connectivity=4)
    _, rank_components=cv2.connectedComponents((img(path/'rank.png')>0).astype('uint8'),connectivity=4)
    rank_components=to_raw(rank_components.astype('uint16'))
    metric,_=score(raw,truth,final,external=True)
    for i in refs:
        m=truth==i
        overlap[i]={'area':int(m.sum()),'stages':{key:counts(im[m]) for key,im in stages.items()}}
        overlap[i]['raw_components']=counts(raw_components[m])
        overlap[i]['rank_components']=counts(rank_components[m])
        overlap[i]['seeds']={k:dict(raw=p,gauss=gauss.get(k),fallback=fallback.get(k),attempt=attempts.get(k),
          restored=k in restored,after_finalize=areas.get(('after-finalize',k),0),after_singletons=areas.get(('after-singletons',k),0)) for k,p in labels.items() if 0<=p[1]<truth.shape[0] and 0<=p[0]<truth.shape[1] and m[p[1],p[0]]}
        if comps is not None:overlap[i]['free_components_before_fallback']=counts(comps[m])
    return dict(archived_labels_equal=bool(np.array_equal(final,archived)),rooms=overlap,
        score=metric, fallback=fallback, final_equal_projected_label_arrays=bool(np.array_equal(final,stages['after-singletons'])))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    p.add_argument('runs',type=Path)
    a=p.parse_args()
    out={}
    for name in ('office_g','office_g_furnitures','office_g_trashbins','office_g_furnitures_trashbins'):
        baseline=analyze(a.runs/name/'control',name,a.archive)
        counter=analyze(a.runs/name/'first',name,a.archive)
        if not baseline['archived_labels_equal'] or not all(
            b['final_equal_projected_label_arrays'] for b in (baseline,counter)
        ):
            raise ValueError(f"{name}: baseline or coordinate projection mismatch")
        out[name]=dict(baseline=baseline,first=counter)
    print(json.dumps(out,indent=2,sort_keys=True))
