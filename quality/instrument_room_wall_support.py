"""One opt-in C++ wall support diagnostic, compiled in temporary sources."""
import argparse
from pathlib import Path

from instrument_room_wall_cap import replace_once


def instrument(cli, core, out, experiment):
    main = replace_once(cli,"using namespace mapping;",
                        "using namespace mapping;\nextern double roomAuditPairPx;\nextern double roomAuditSlenderPx;\nextern bool roomAuditAssembly;")
    main = replace_once(main,"    auto zones = segmentByGaussianThreshold(rank, labels, segParams);",
                        f"    roomAuditPairPx = {'1.50 / resolution' if experiment!='anchored' else '0.0'};\n"
                        f"    roomAuditSlenderPx = {'1.0 / resolution' if experiment in ('slender','assembly') else '0.0'};\n"
                        f"    roomAuditAssembly = {'true' if experiment=='assembly' else 'false'};\n"
                        "    auto zones = segmentByGaussianThreshold(rank, labels, segParams);")
    proc = replace_once(core,"using namespace mapping;",
                        '#include "segmentation/room_wall_support.hpp"\nusing namespace mapping;\n'
                        "double roomAuditPairPx = 0.;\ndouble roomAuditSlenderPx = 0.;\nbool roomAuditAssembly = false;")
    token="  const int maxSteps = result.rows + result.cols;"
    block=r"""
  // Original occupied geometry, before any ray writes.
  auto supported = room_wall_support::exteriorConnected(wallMask);
  if (roomAuditSlenderPx>0)
    cv::bitwise_or(supported,room_wall_support::wallShaped(wallMask,roomAuditSlenderPx,roomAuditAssembly),supported);
  std::vector<room_wall_support::Ray> measured;
  measured.reserve(active.size());
  for (const auto &e : active) {
    const cv::Point p(cvRound(e.start.x),cvRound(e.start.y));
    measured.push_back({e.start,e.dir,supported(p)!=0});
  }
  std::vector<ActiveEndpoint> kept;
  kept.reserve(active.size());
  for (size_t i=0; i<active.size(); ++i) {
    if (measured[i].exterior) {
      kept.push_back(active[i]);
    } else if (roomAuditPairPx>0) {
      const auto reach=room_wall_support::pairReach(measured[i],measured,roomAuditPairPx);
      if (reach) {
        auto candidate=active[i];
        candidate.maxDistance=std::min(candidate.maxDistance,*reach);
        kept.push_back(candidate);
      }
    }
  }
  active.swap(kept);
"""
    proc=replace_once(proc,token,block+token)
    out.mkdir(parents=True,exist_ok=True)
    (out/"cli_support.cpp").write_text(main)
    (out/"core_support.cpp").write_text(proc)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("instrumented_cli",type=Path)
    p.add_argument("core",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("experiment",choices=("anchored","paired","slender","assembly"))
    a=p.parse_args()
    instrument(a.instrumented_cli.read_text(),a.core.read_text(),a.out,a.experiment)
