"""Generate a diagnostic-only source copy that traces selected seeds and actual component ancestry."""
import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
s = args.source.read_text()
if s.count("  int stallIters = 0;") != 1:
    raise ValueError("expected a single stall counter anchor")
s=s.replace("  int stallIters = 0;","  int stallIters = 0;\n  cv::Mat1i probePrevious;")
needle="""    for (auto &z : zones) {
      cv::dilate(z.mask, z.mask, kernel, cv::Point(-1, -1), iter + 1);"""
if s.count(needle) != 1:
    raise ValueError("expected a single extraction loop anchor")
s='#include <set>\n'+s.replace(needle,r'''    cv::Mat1i probeComponents;
    cv::connectedComponents(bin, probeComponents, 4, CV_32S);
    std::map<int,std::map<int,int>> probeChildren;
    std::map<int,int> probeAreas, probeParentAreas, probeActive, probeColumnOverlap;
    std::set<int> probeParents, probeTracked;
    if (!probePrevious.empty()) {
      for (const auto &z : zones) {
        int prior=probePrevious(todo.at(z.label));
        if (prior) probeParents.insert(prior);
      }
      for (int y=0; y<bin.rows; ++y) for (int x=0; x<bin.cols; ++x) {
        const int p=probePrevious(y,x), c=probeComponents(y,x);
        if (probeParents.count(p)) {
          ++probeParentAreas[p];
          if (c) {
            ++probeChildren[p][c];
            probeTracked.insert(c);
          }
        }
      }
      // Count full current area only for selected descendants. Sum of
      // overlaps with ALL previous foreground, including unselected parents,
      // distinguishes regained pixels from contribution of another parent.
      for (int y=0; y<bin.rows; ++y) for (int x=0; x<bin.cols; ++x) {
        const int c=probeComponents(y,x);
        if (probeTracked.count(c)) {
          ++probeAreas[c];
          if (probePrevious(y,x)) ++probeColumnOverlap[c];
        }
      }
      for (const auto &[id,point] : todo) ++probeActive[probeComponents(point)];
    }
    for (const auto &z : zones) {
      const auto point=todo.at(z.label);
      const int prior=probePrevious.empty()?0:probePrevious(point);
      std::cerr<<"SEEDTRACE iter="<<iter+1<<" id="<<z.label<<" n="<<todo.size()<<" area="<<cv::countNonZero(z.mask)<<" prior="<<prior<<" siblings=";
      if (prior) for (const auto &[label,p] : std::map<int,cv::Point>(todo.begin(),todo.end())) {
        if(label!=z.label && probePrevious(p)==prior)
          std::cerr<<label<<":"<<(probeComponents(p)==0?"gone":(probeComponents(p)==probeComponents(point)?"same":"split"))<<",";
      }
      std::cerr<<'\n';
      if (prior) {
        const int chosen=probeComponents(point);
        std::cerr<<"COMPTRACE iter="<<iter+1<<" id="<<z.label
                 <<" parent_px="<<probeParentAreas[prior]<<" chosen="<<chosen<<" children=";
        for (const auto &[child,overlap] : probeChildren[prior])
          std::cerr<<child<<":"<<overlap<<":"<<probeAreas[child]
                   <<":"<<probeActive[child]<<":"<<probeColumnOverlap[child]<<",";
        std::cerr<<'\n';
      }
    }
    probePrevious=probeComponents;

''' + needle)

# Observe removal by dilation and the fallback masks separately; the
# pending map itself is never mutated by this diagnostic.
for before, after in [
    ("""      allZones.push_back(std::move(z));
      todo.erase(z.label);""",
     r"""      for (const auto &[peer,pos] : std::map<int,cv::Point>(todo.begin(),todo.end()))
        if (peer!=z.label && z.mask(pos))
          std::cerr<<"DILATECOVER iter="<<iter+1<<" id="<<z.label<<" peer="<<peer<<'\n';
      allZones.push_back(std::move(z));
      todo.erase(z.label);"""),
    ("""          if (occ(point) == 0) {""",
     r"""          std::cerr<<"FALLBACKTRACE id="<<id<<" blocked="<<int(occ(point)!=0)
                   <<" source_wall="<<int(src255(point)==0)
                   <<" extended_wall="<<int(extended(point)!=0)<<'\n';
          if (occ(point) == 0) {"""),
    ("""              checkMatCompatibility(occ, z.mask);""",
     r"""              std::cerr<<"FLOODTRACE id="<<id<<" area="<<cv::countNonZero(z.mask)<<'\n';
              checkMatCompatibility(occ, z.mask);"""),
    ("""  labels = buildLabelsFromZones(allZones);""",
     r"""  for (const auto &z : allZones)
    std::cerr<<"FINALTRACE id="<<z.label<<" area="<<cv::countNonZero(z.mask)<<'\n';
  labels = buildLabelsFromZones(allZones);"""),
]:
    if s.count(before) != 1:
        raise ValueError(f"expected an exact unique trace anchor: {before!r}")
    s = s.replace(before, after)
args.output.write_text(s)
