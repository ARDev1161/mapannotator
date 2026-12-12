"""Score pinned opening controls without changing the deployed segmentation."""
import argparse
import json
from pathlib import Path

import blind_opening_probe as blind
import ipa_blind_door_audit as ipa
from jamb_probe import observe_jamb
from opening_clearance import assess
from opening_fixture_probe import fixture_matrix
from wall_trace_probe import trace_observer


def run(suite,maps,arm):
    observer = trace_observer if arm=="straight" else observe_jamb
    if suite=="fixtures":
        rows=[blind.score(case,observer=observer) for case in fixture_matrix()]
        return {"rows":rows,"thin":ipa.thin_wall_controls(observer=observer)}
    path=Path(__file__).with_name
    old=json.loads(path("ipa_door_landmarks.json").read_text())
    if suite=="lab-a":
        specs=[json.loads(path("lab_a_opening_holdout.json").read_text())]
    else:
        specs=old["maps"]
    rows=[]
    for spec in specs:
        gray=ipa.read_pinned(maps,spec)
        for mode in ("certain","anchors190_230"):
            scale=old["resolution_m_assumed"]
            row=ipa.score(gray,spec,scale,old["matching"],mode,observer=observer)
            if suite=="lab-a":
                candidates=[door["match"] for door in row["doors"] if door["match"]]
                row["locally_certified_matches"]=sum(result["traversable"] for result in
                        assess(ipa.normalize(gray,mode),scale,candidates,.30))
            rows.append(row)
    return {"rows":rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite",choices=("fixtures","lab-a","ipa"))
    p.add_argument("arm",choices=("straight","return"))
    p.add_argument("--maps",type=Path)
    args=p.parse_args()
    if args.suite!="fixtures" and args.maps is None:
        p.error("IPA tests require pinned rasters supplied via --maps")
    print(json.dumps(run(args.suite,args.maps,args.arm),sort_keys=True,indent=2))


if __name__=="__main__":
    main()
