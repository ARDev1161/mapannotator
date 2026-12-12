"""Forensic max-min clearance between labeled room cores, not a splitter."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate import score


def analyze(free, region_a, region_b, resolution):
    """Use evaluator-chosen anchors to quantify an upper-width path."""
    if free.shape != region_a.shape or free.shape != region_b.shape:
        raise ValueError("same-grid room and free-space masks required")
    anchors = [free & region for region in (region_a, region_b)]
    if not all(m.any() for m in anchors):
        return None
    distance = cv2.distanceTransform(np.pad(free.astype("uint8"), 1),
                                    cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1,1:-1]
    a, b = [np.unravel_index(np.argmax(np.where(m,distance,0)),free.shape)
            for m in anchors]
    def connected(threshold):
        _, tags = cv2.connectedComponents((free & (distance>=threshold)).astype("uint8"),
                                           connectivity=4)
        return tags[a]!=0 and tags[a]==tags[b]
    if not connected(0):
        return {"connected":False}
    cap = min(float(distance[a]),float(distance[b]))
    levels = np.unique(distance[free & (distance<=cap)])
    low,high=0,len(levels)
    while high-low>1:
        mid=(low+high)//2
        if connected(levels[mid]): low=mid
        else: high=mid
    neck=float(levels[low])
    return dict(connected=True, anchors_yx=[[int(i) for i in xy] for xy in (a,b)],
                core_clearance_px=[float(distance[a]),float(distance[b])],
                merge_clearance_px=neck, effective_diameter_m=2*resolution*neck,
                neck_to_core=neck/cap)


# Fixed before the blind replay, based on the physical scale and the
# independently checked control openings, not the target IoU.
EROSION_RADIUS_M = .75
MIN_CORE_M2 = 2.


def eroded_watershed(raw, pred, resolution):
    from skimage.segmentation import watershed
    out = pred.astype('int32',copy=True)
    next_label = int(out.max()) + 1
    min_pixels = int(np.ceil(MIN_CORE_M2/resolution**2))
    owners, sizes = np.unique(pred,return_counts=True)
    for owner,n in zip(owners,sizes):
        if owner == 0 or n < 2*min_pixels:
            continue
        ys,xs = np.nonzero(pred==owner)
        sl = np.s_[ys.min():ys.max()+1,xs.min():xs.max()+1]
        mask = pred[sl]==owner
        free = (raw[sl]>=254) & mask
        dt = cv2.distanceTransform(np.pad(free.astype('uint8'),1),cv2.DIST_L2,
                                    cv2.DIST_MASK_PRECISE)[1:-1,1:-1]
        # Grid squared distances are integers. Quantize away floating
        # last-bit variation so equal-cost watershed points stay ties.
        dy2=np.rint(dt.astype('float64')**2).astype('int32')
        _, cores, stats, _ = cv2.connectedComponentsWithStats(
            (dy2>=int(np.ceil((EROSION_RADIUS_M/resolution)**2 - 1e-9))).astype('uint8'),connectivity=4)
        chosen=sorted((i for i in range(1,len(stats)) if stats[i,cv2.CC_STAT_AREA]>=min_pixels),
                      key=lambda i:(-int(stats[i,cv2.CC_STAT_AREA]),i))
        if len(chosen)<2:
            continue
        seeds=np.zeros_like(cores)
        for i,label in enumerate(chosen,1):
            seeds[cores==label]=i
        divided=watershed(-dy2,markers=seeds,mask=mask,connectivity=1)
        # Keep old labels in components with no eroded seed and in the main core.
        dst=out[sl]
        for i in range(2,len(chosen)+1):
            dst[divided==i]=next_label
            next_label+=1
    if not np.array_equal(out>0,pred>0):
        raise ValueError("the trial may not alter free-space coverage")
    return out


def read(p):
    img=cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim!=2:
        raise ValueError(str(p))
    return img


def case(archive,name):
    p=archive/"dataset/ipa"/name
    raw,truth=read(p/"input.pgm"),read(p/"truth.png")
    pred=read(archive/"results/ipa"/name/"run1/prediction.png")
    resolution=float(next(line.split(':',1)[1] for line in
                     (p/"input.yaml").read_text().splitlines() if line.startswith("resolution:")))
    assert 0<resolution<1
    return raw,truth,pred,resolution


def audit(archive):
    out={}
    for tag in ("office_g","office_g_trashbins","office_g_furnitures","office_g_furnitures_trashbins",
                "office_b","office_b_furnitures","office_e","lab_a_scan_furnitures"):
        raw,truth,pred,r=case(archive,tag)
        free=raw>=254
        if tag.startswith("office_g"):
            a,b=2,19
            owner=int(np.argmax(np.bincount(pred[truth==b])))
            out[tag]=dict(kind="merged_reference_pair",references=[a,b],owner=owner,
                          raw=analyze(free,truth==a,truth==b,r),
                          raw_inside_owner=analyze(free & (pred==owner),truth==a,truth==b,r))
        else:
            m,_=score(raw,truth,pred,external=True)
            ids,counts=np.unique(truth[truth>0],return_counts=True)
            well=[int(i) for i in ids[np.argsort(-counts,kind="stable")] if m["room_ious"][i]>=.85]
            a,b=well[:2]
            pts=np.argwhere(truth==a); dim=int(np.argmax(np.ptp(pts,axis=0)))
            lo,hi=int(pts[:,dim].min()),int(pts[:,dim].max())
            half=np.indices(free.shape)[dim]<(lo+hi)//2
            out[tag]=dict(kind="comparison",references=[a,b],selected_ious=[m["room_ious"][a],m["room_ious"][b]],
                distinct=analyze(free,truth==a,truth==b,r),
                same=analyze(free, (truth==a)&half, (truth==a)&~half,r),
                same_inside_reference=analyze(free & (truth==a), (truth==a)&half, (truth==a)&~half,r))
    return out


def replay(archives):
    output={}
    for archive,suite in zip(archives,("synthetic","ipa")):
        root=archive/"dataset"/suite
        for directory in sorted(root.iterdir()):
            if not (directory/"truth.png").is_file():
                continue
            raw=read(directory/"input.pgm")
            truth=read(directory/"truth.png")
            pred=read(archive/"results"/suite/directory.name/"run1/prediction.png")
            r=float(next(line.split(':',1)[1] for line in
                         (directory/"input.yaml").read_text().splitlines() if line.startswith("resolution:")))
            new=eroded_watershed(raw,pred,r)
            before,_=score(raw,truth,pred,external=suite=="ipa")
            after,_=score(raw,truth,new,external=suite=="ipa") if not np.array_equal(new,pred) else (before,None)
            output[f"{suite}/{directory.name}"]=dict(before=before,after=after,changed=not np.array_equal(new,pred),
                trial_labels_sha256=hashlib.sha256(new.astype('<i4',copy=False).tobytes()).hexdigest())
    if len(output)!=110:
        raise ValueError("expected complete 32+78 pinned corpus")
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--synthetic-archive",type=Path)
    a=p.parse_args()
    cv2.setNumThreads(1)
    a.output.write_text(json.dumps(replay((a.synthetic_archive,a.archive)) if a.synthetic_archive else audit(a.archive),indent=2,sort_keys=True)+"\n")
