"""Audit local disk clearance without changing geometry proposals or references."""
import argparse
import json
import math
from pathlib import Path

from blind_opening_probe import angle_distance, score
import ipa_blind_door_audit as ipa
from opening_clearance import assess
from opening_fixture_probe import fixture_matrix, render
from wall_trace_probe import trace_observer


def audit_fixtures(radius):
    rows = []
    for case in fixture_matrix():
        report = score(case, observer=trace_observer)
        raw, resolution = render(case)
        proposals = assess(raw, resolution, report.pop("candidates"), radius)
        expected_v = {"wide_door":(0.,), "offset_door":(-.35,),
                      "two_doors":(0.,2.75)}.get(case.kind,())
        a = math.radians(case.angle_deg)
        unused = set(range(len(proposals)))
        hit = 0
        for v in expected_v:
            target = (-math.sin(a)*v,math.cos(a)*v)
            matches = sorted((math.dist(target, proposals[i]["candidate"]["xy_m"]), i)
                             for i in unused
                             if angle_distance(a*180/math.pi,proposals[i]["candidate"]["bearing_deg"])<=15)
            if matches and matches[0][0]<=.22:
                i = matches[0][1]
                unused.remove(i)
                hit += proposals[i]["traversable"]
        rows.append({**report,"certified_labeled":hit,
                     "certified_extras":sum(proposals[i]["traversable"] for i in unused),
                     "evaluations":proposals})
    return rows


def audit_ipa(folder, radius, *, holdout=False):
    config=json.loads(Path(__file__).with_name("ipa_door_landmarks.json").read_text())
    rows=[]
    specs = ([json.loads(Path(__file__).with_name("lab_a_opening_holdout.json").read_text())]
             if holdout else config["maps"])
    for spec in specs:
        gray=ipa.read_pinned(folder,spec)
        for mode in ("certain","anchors190_230"):
            res=config["resolution_m_assumed"]
            report=ipa.score(gray,spec,res,config["matching"],mode,observer=trace_observer)
            labeled=[d for d in report["doors"] if d["match"] is not None]
            for door, verdict in zip(labeled,assess(ipa.normalize(gray,mode),res,
                                                    [d["match"] for d in labeled],radius),strict=True):
                door["local_disk_certified"]=verdict["traversable"]
            if holdout:
                # Localizer bypass, evaluated separately: manually supplied pose
                # and known-free row span are NOT offered to the blind producer.
                origin_x = (gray.shape[1]-1) / 2
                origin_y = (gray.shape[0]-1) / 2
                poses = [{"xy_m":[(x-origin_x)*res,(y-origin_y)*res],"bearing_deg":a,
                          "width_m":spec["local_evaluation_width_px"]*res}
                         for _,x,y,a in spec["openings"]]
                checks=assess(ipa.normalize(gray,mode),res,poses,radius)
                for door, verdict in zip(report["doors"],checks,strict=True):
                    door["manual_pose_local_disk_certified"]=verdict["traversable"]
            rows.append(report)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite",choices=("fixtures","ipa","lab-a-holdout"))
    parser.add_argument("--radius-m",type=float,default=.30)
    parser.add_argument("--maps",type=Path)
    args=parser.parse_args()
    if args.suite!="fixtures" and args.maps is None:
        parser.error("IPA audit requires exact pinned rasters via --maps")
    rows=(audit_fixtures(args.radius_m) if args.suite=="fixtures" else
          audit_ipa(args.maps,args.radius_m,holdout=args.suite=="lab-a-holdout"))
    print(json.dumps({"radius_m":args.radius_m,"results":rows},sort_keys=True,indent=2))


if __name__=="__main__":
    main()
