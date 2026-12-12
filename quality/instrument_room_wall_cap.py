"""Create a temporary CLI and core for one metric fallback ablation.

Cap synthetic wall growth at 1.25 m per source endpoint, leaving seed
generation, original walls, labels, and all other stages unchanged.
"""
import argparse
from pathlib import Path


def replace_once(source, old, new):
    if source.count(old)!=1:
        raise ValueError(f"unexpected baseline: {old}")
    return source.replace(old,new,1)


def instrument(cli, core, out):
    main = replace_once(cli, "using namespace mapping;",
                        "using namespace mapping;\nextern double roomAuditWallCapPx;")
    main = replace_once(main, "    auto zones = segmentByGaussianThreshold(rank, labels, segParams);",
                        "    roomAuditWallCapPx = 1.25 / resolution;\n"
                        "    auto zones = segmentByGaussianThreshold(rank, labels, segParams);")
    proc = replace_once(core, "using namespace mapping;",
                        "using namespace mapping;\n"
                        "double roomAuditWallCapPx = std::numeric_limits<double>::infinity();")
    proc = replace_once(proc, "epInfo.maxDistanceAlong,",
                        "std::min(epInfo.maxDistanceAlong, static_cast<float>(roomAuditWallCapPx)),")
    out.mkdir(parents=True,exist_ok=True)
    (out/"cli_cap.cpp").write_text(main)
    (out/"core_cap.cpp").write_text(proc)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("instrumented_cli",type=Path)
    p.add_argument("core",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    instrument(a.instrumented_cli.read_text(),a.core.read_text(),a.out)
