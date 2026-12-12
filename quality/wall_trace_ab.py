"""Reproduce the fixed-fixture and pinned IPA A/B, without changing segmentation."""
import argparse
import json
from pathlib import Path

import blind_opening_probe as blind
import ipa_blind_door_audit as ipa
from opening_fixture_probe import fixture_matrix, observe
from wall_trace_probe import trace_observer


def compare(maps, suite):
    result = {}
    for name, observer in (("thickness", observe), ("trace", trace_observer)):
        if suite == "fixtures":
            result[name] = {
                "opening": [blind.score(case, observer=observer) for case in fixture_matrix()],
                "thin": ipa.thin_wall_controls(observer=observer),
            }
            continue
        config = json.loads(Path(__file__).with_name("ipa_door_landmarks.json").read_text())
        rows = []
        for spec in config["maps"]:
            gray = ipa.read_pinned(maps, spec)
            for mode in ("certain", "anchors190_230"):
                rows.append(ipa.score(gray, spec, config["resolution_m_assumed"],
                                      config["matching"], mode, observer=observer))
        result[name] = rows
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("fixtures", "ipa"))
    parser.add_argument("--maps", type=Path)
    args = parser.parse_args()
    if args.suite == "ipa" and args.maps is None:
        parser.error("IPA requires --maps with the exact manifest rasters")
    print(json.dumps(compare(args.maps, args.suite), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
