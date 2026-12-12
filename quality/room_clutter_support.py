"""Offline room splitting with a conservative enclosed-clutter sensitivity screen."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate import score
from room_clearance_witness import EROSION_RADIUS_M, MIN_CORE_M2, eroded_watershed, read

# Physical bound fixed before Office G/H/F replay. No annotated geometry is
# used in the split. This identifies compact islands, not semantic objects.
MAX_DETACHED_SPAN_M = 2.


def enclosed_compact_obstacles(raw, pred, resolution):
    _, labels, stats, _=cv2.connectedComponentsWithStats((raw<254).astype("uint8"),connectivity=8)
    owners=np.zeros_like(pred)
    for cid,(x,y,w,h,_) in enumerate(stats[1:],1):
        if (max(w,h)*resolution>MAX_DETACHED_SPAN_M or x==0 or y==0
                or x+w>=raw.shape[1] or y+h>=raw.shape[0]):
            continue
        sl=np.s_[y-1:y+h+1,x-1:x+w+1]
        component=(labels[sl]==cid)
        ring=cv2.dilate(component.astype("uint8"),np.ones((3,3),np.uint8)).astype(bool)&~component
        if not ring.any() or (raw[sl][ring]<254).any():
            continue
        owner=np.unique(pred[sl][ring])
        if len(owner)==1 and owner[0]>0 and np.isin(pred[sl][component],[0,owner[0]]).all():
            owners[sl][component]=owner[0]
    return owners


def deepest(mask):
    dt=cv2.distanceTransform(np.pad(mask.astype("uint8"),1),cv2.DIST_L2,
                             cv2.DIST_MASK_PRECISE)[1:-1,1:-1]
    return np.rint(dt.astype("float64")**2).astype("int32")


def split_with_support(raw,pred,resolution,owner_support=None):
    from skimage.segmentation import watershed
    cl=enclosed_compact_obstacles(raw,pred,resolution) if owner_support is None else owner_support
    out=pred.astype("int32",copy=True)
    plain=eroded_watershed(raw,pred,resolution)
    next_label=int(out.max())+1
    min_pixels=int(np.ceil(MIN_CORE_M2/resolution**2))
    radius2=int(np.ceil((EROSION_RADIUS_M/resolution)**2-1e-9))
    areas, ns=np.unique(pred,return_counts=True)
    grouped=0
    for owner,n in zip(areas,ns):
        if owner==0 or n<2*min_pixels:
            continue
        y,x=np.nonzero((pred==owner)|(cl==owner))
        sl=np.s_[y.min():y.max()+1,x.min():x.max()+1]
        original=pred[sl]==owner
        known=original & (raw[sl]>=254)
        dt=deepest(known)
        _, cores, stats, _=cv2.connectedComponentsWithStats((dt>=radius2).astype("uint8"),connectivity=4)
        chosen=[i for i in range(1,len(stats)) if stats[i,cv2.CC_STAT_AREA]>=min_pixels]
        if len(chosen)<2:
            continue
        _, clean=cv2.connectedComponents(
            (deepest(known|(cl[sl]==owner))>=radius2).astype("uint8"),connectivity=4)
        groups={}
        for k in chosen:
            v=np.unique(clean[cores==k])
            if len(v)!=1 or not v[0]:
                raise ValueError("support expansion cannot divide or lose an eroded core")
            groups.setdefault(int(v[0]),[]).append(k)
        grouped+=len(chosen)-len(groups)
        if len(groups)<2:
            continue
        seeds=np.zeros_like(cores)
        order=sorted(groups.values(),key=lambda ids:(-sum(int(stats[i,cv2.CC_STAT_AREA]) for i in ids),min(ids)))
        for i, ids in enumerate(order,1):
            seeds[np.isin(cores,ids)]=i
        divided=watershed(-dt,markers=seeds,mask=original,connectivity=1)
        for i in range(2,len(order)+1):
            out[sl][divided==i]=next_label
            next_label+=1
    if not np.array_equal(out>0,pred>0):
        raise ValueError("hypothetical cleaning leaked into output occupancy")
    return out,plain,dict(removed_for_support_pixels=int(np.count_nonzero(cl)),grouped_cores=grouped)


def paired_provenance(bare, furnished, pred):
    """Oracle using a second registered bare input solely to group cores."""
    from scipy.ndimage import distance_transform_edt
    if bare.shape!=furnished.shape or furnished.shape!=pred.shape:
        raise ValueError("paired rasters must share native dimensions")
    make_free=(bare>=254) & (furnished<254)
    nearest=distance_transform_edt(pred==0,return_distances=False,return_indices=True)
    owners=np.zeros_like(pred)
    owners[make_free]=pred[tuple(q[make_free] for q in nearest)]
    return owners


def oracle(ipa):
    rows={}
    for d in sorted((ipa/"dataset"/"ipa").iterdir()):
        n=d.name
        if "_furnitures" not in n or not (d/"input.pgm").is_file():
            continue
        bare=d.with_name(n.replace("_furnitures",""))
        if not (bare/"input.pgm").is_file():
            rows[n]=dict(excluded="missing corresponding bare variant")
            continue
        if (d/"input.yaml").read_bytes()!=(bare/"input.yaml").read_bytes():
            rows[n]=dict(excluded="different declared grid")
            continue
        raw,truth=read(d/"input.pgm"),read(d/"truth.png")
        bare_raw=read(bare/"input.pgm")
        if bare_raw.shape!=raw.shape:
            rows[n]=dict(excluded="different native dimensions")
            continue
        pred=read(ipa/"results"/"ipa"/n/"run1/prediction.png")
        r=float(next(x.split(':',1)[1] for x in (d/"input.yaml").read_text().splitlines() if x.startswith("resolution:")))
        provenance=paired_provenance(bare_raw,raw,pred)
        trial,plain,counts=split_with_support(raw,pred,r,owner_support=provenance)
        arms={}
        cache={}
        for arm,img in (("baseline",pred),("unconditional",plain),("paired_oracle",trial)):
            digest=hashlib.sha256(img.astype('<i4',copy=False).tobytes()).hexdigest()
            if digest not in cache:
                cache[digest]=score(raw,truth,img,external=True)[0]
            arms[arm]=dict(sha256=digest,**cache[digest])
        rows[n]=dict(notes=counts,arms=arms)
    return rows


def replay(synthetic,ipa):
    out={}
    for root,suite in ((synthetic,"synthetic"),(ipa,"ipa")):
        for d in sorted((root/"dataset"/suite).iterdir()):
            if not (d/"truth.png").is_file():
                continue
            raw,truth=read(d/"input.pgm"),read(d/"truth.png")
            pred=read(root/"results"/suite/d.name/"run1/prediction.png")
            r=float(next(x.split(':',1)[1] for x in (d/"input.yaml").read_text().splitlines() if x.startswith("resolution:")))
            screened,plain,counts=split_with_support(raw,pred,r)
            arms={}
            cache={}
            for key,img in (("baseline",pred),("unconditional",plain),("screened",screened)):
                digest=hashlib.sha256(img.astype('<i4',copy=False).tobytes()).hexdigest()
                if digest not in cache:
                    cache[digest]=score(raw,truth,img,external=suite=="ipa")[0]
                arms[key]=dict(sha256=digest,**cache[digest])
            out[f"{suite}/{d.name}"]=dict(notes=counts,arms=arms)
    if len(out)!=110:
        raise ValueError("need pinned 32 synthetic and 78 IPA maps")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("synthetic","ipa","output"):
        p.add_argument(k,type=Path)
    p.add_argument("--paired-oracle",action="store_true")
    a=p.parse_args()
    cv2.setNumThreads(1)
    a.output.write_text(json.dumps(oracle(a.ipa) if a.paired_oracle else replay(a.synthetic,a.ipa),sort_keys=True,indent=2)+"\n")
