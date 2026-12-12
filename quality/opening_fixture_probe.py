"""Original-grid cross-section controls. Placement/orientation supplied; no room inference."""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage

OCCUPIED, UNKNOWN, FREE = 0, 205, 255
CONNECTIVITY = ndimage.generate_binary_structure(2, 1)


@dataclass(frozen=True)
class Fixture:
    kind: str
    resolution: float
    angle_deg: int

    @property
    def name(self):
        return f"{self.kind}@{self.resolution:g}m/{self.angle_deg:+d}deg"


def fixture_matrix():
    return [Fixture(k, scale, angle)
            for k in ("wide_door", "offset_door", "elbow", "unknown_shoulder",
                      "furniture", "two_doors", "closed_wall", "same_occupancy")
            for scale in (0.025, 0.05, 0.10)
            for angle in (-32, 0, 17)]


def axes(shape, scale, angle):
    ys, xs = np.ogrid[:shape[0], :shape[1]]
    x = (xs-(shape[1]-1)/2)*scale
    y = (ys-(shape[0]-1)/2)*scale
    s,c = math.sin(math.radians(angle)),math.cos(math.radians(angle))
    return x*c+y*s, -x*s+y*c


def render(case):
    # Analytic construction at each target resolution; no resize or interpolation.
    meters=case.resolution
    size=2*math.ceil(7/meters)+1
    u,v=axes((size,size),meters,case.angle_deg)
    span=.95 if case.kind!="offset_door" else .75
    delta=.35 if case.kind=="offset_door" else 0.
    v=v+delta
    inside=(np.abs(u)<4.10)&(np.abs(v)<4.5)
    wall=(np.abs(u)<=.18)&(np.abs(v)>span)
    if case.kind=="elbow":
        inside &= (u<0) | (v<.8)
        wall &= False
    if case.kind=="furniture":
        wall &= np.abs(v)<1.95
    if case.kind=="closed_wall":
        wall = np.abs(u)<=.18
    if case.kind=="two_doors":
        wall &= np.abs(v-2.75)>.56
    raw=np.full((size,size),OCCUPIED,np.uint8)
    raw[inside&~wall]=FREE
    if case.kind=="unknown_shoulder":
        raw[inside&wall&(v>span)]=UNKNOWN
    return raw, meters


def observe(raw, resolution, angle_deg, *, offset_xy_m=(0.,0.),
            trace_reach=None, trace_length_m=None):
    """Inspect the supplied center and bearing in raw geometry, without truth labels."""
    if raw.ndim!=2 or min(raw.shape)<3 or not np.isfinite(resolution) or resolution<=0:
        raise ValueError("need a 2-D occupancy map and positive metric cell size")
    c,s=math.cos(math.radians(angle_deg)),math.sin(math.radians(angle_deg))
    dx,dy=offset_xy_m
    if not all(np.isfinite(x) for x in (dx,dy,angle_deg)):
        raise ValueError("candidate coordinates and bearing must be finite")
    center=((raw.shape[0]-1)/2+dy/resolution,(raw.shape[1]-1)/2+dx/resolution)

    def point(u,v):
        return (round(center[0]+(u*s+v*c)/resolution),
                round(center[1]+(u*c-v*s)/resolution))

    def cell(u,v):
        y,x=point(u,v)
        return raw[y,x] if 0<=y<raw.shape[0] and 0<=x<raw.shape[1] else UNKNOWN

    if cell(0,0)!=FREE:
        return {"wall_backed":False,"cut":"center_blocked","width_m":None}
    # Physical window frozen for the fixtures, including widths above the
    # older blind seam witness's 1.40 m maximum. Nearest-center sampling.
    step=resolution/3
    ends=[]
    for sign in (-1,1):
        for n in range(1,math.ceil(1.35/step)+1):
            d=n*step
            k=cell(0,sign*d)
            if k!=FREE:
                ends.append((sign*d,k))
                break
    if len(ends)!=2 or any(k!=OCCUPIED for _,k in ends):
        return {"wall_backed":False,"cut":"no_known_shoulders","width_m":None}
    left,right=(e[0] for e in ends)
    width=right-left
    shoulder_fractions=[]
    for bound,sign in ((left,-1),(right,1)):
        vv=bound+sign*np.linspace(.12,.58,9)
        samples=[bool(cell(u,v)==OCCUPIED) for v in vv for u in (-.08,0.,.08)]
        shoulder_fractions.append(sum(samples)/len(samples))
    adjacent=[cell(u,v)==FREE for u in (-.60,.60) for v in (0.,left/2,right/2)]
    reach = []
    if trace_reach is not None:
        reach = [trace_reach(raw, resolution, point(0, bound), c, s, sign)
                 for bound, sign in ((left, -1), (right, 1))]
    sustained = (min(shoulder_fractions) >= .80 if not reach else
                 min(reach) >= trace_length_m - resolution / 2)
    wall_backed = sustained and all(adjacent)
    result={"wall_backed":wall_backed,"width_m":round(width,6),
            "shoulders":[round(x,6) for x in shoulder_fractions],"cut":"untested"}
    if reach:
        result["observed_trace_m"] = [round(x, 6) for x in reach]
    if not wall_backed:
        return result
    free=raw==FREE
    a,b=point(-.60,0),point(.60,0)
    connected,_=ndimage.label(free,structure=CONNECTIVITY)
    if not connected[a] or connected[a]!=connected[b]:
        result["cut"]="already_disconnected"
        return result
    u,v=axes(raw.shape,resolution,angle_deg)
    u=u-dx*c-dy*s
    v=v+dx*s-dy*c
    # Thick enough to span the rasterized cut; cannot label unknown as free.
    cut=(np.abs(u)<=1.5*resolution)&(v>=left-2.*resolution)&(v<=right+2.*resolution)
    after,_=ndimage.label(free&~cut,structure=CONNECTIVITY)
    result["cut"]="alternate" if after[a] and after[a]==after[b] else "disconnects"
    return result


def score_case(case):
    return {"name":case.name,"kind":case.kind,
            **observe(*render(case),case.angle_deg)}


def evaluate():
    return [score_case(case) for case in fixture_matrix()]


def neighborhood(raw, resolution, angle_deg, offset_xy_m):
    """Sample a fixed candidate neighborhood, never a room label or reference."""
    matches=[]
    for da in (0,-5,5,-10,10):
        for delta in (0.,-.05,.05,-.10,.10):
            a=math.radians(angle_deg+da)
            offset=(offset_xy_m[0]+delta*math.cos(a),
                    offset_xy_m[1]+delta*math.sin(a))
            row=observe(raw,resolution,angle_deg+da,offset_xy_m=offset)
            if row["wall_backed"]:
                matches.append((da,delta,row))
    if not matches:
        return {"wall_backed":False,"cut":"no_candidate","support_count":0}
    da,delta,row=min(matches,key=lambda k:(k[2]["cut"]!="disconnects", abs(k[0]),
                                         abs(k[1]), k[2]["width_m"]))
    # Favorable witness, not a calibrated confidence or negative assertion.
    return {**row,"estimated_angle_delta_deg":da,"estimated_normal_delta_m":delta,
            "support_count":len(matches)}


def pose_sensitivity():
    """Fixed candidate perturbations; not a blind-search accuracy estimate."""
    rows=[]
    for degrees, shift in ((0,0.), (5,.05), (12,.10), (25,.20)):
        for case in fixture_matrix():
            if case.kind not in ("wide_door","offset_door","elbow"):
                continue
            raw,res=render(case)
            angle=math.radians(case.angle_deg)
            offset=(shift*math.cos(angle),shift*math.sin(angle))
            result=observe(raw,res,case.angle_deg+degrees,offset_xy_m=offset)
            result["neighborhood"]=neighborhood(raw,res,case.angle_deg+degrees,offset)
            rows.append({"name":case.name,"kind":case.kind,"perturb_deg":degrees,
                         "shift_m":shift,**result})
    return rows


def export_cases(root):
    """Generate authored room labels independently of the diagnostic observations."""
    from datasets import save

    for case in fixture_matrix():
        raw, meters = render(case)
        normal,_=axes(raw.shape,meters,case.angle_deg)
        labels=(raw==FREE).astype(np.uint16)
        if case.kind in ("wide_door","offset_door","two_doors","closed_wall"):
            labels[(raw==FREE)&(normal>0)]=2
        # Unknown-shoulder is a sensing control, not a complete room reference.
        if case.kind=="unknown_shoulder":
            continue
        name=case.name.replace("/","_")
        save(root,name,raw,labels,{"resolution":meters,
             "source":"analytic local opening control",
             "review":"authored; not portal acceptance",
             "fixture":case.kind,"candidate_angle_deg":case.angle_deg})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export",type=Path,help="write editable room references and original occupancy maps")
    p.add_argument("--pose-sensitivity",action="store_true")
    a=p.parse_args()
    if a.export:
        export_cases(a.export)
    else:
        print(json.dumps(pose_sensitivity() if a.pose_sensitivity else evaluate(),indent=2,sort_keys=True))
