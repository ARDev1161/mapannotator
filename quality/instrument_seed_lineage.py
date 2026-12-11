"""Generate a diagnostic-only source copy that traces selected seeds."""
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
s=s.replace(needle,r'''    cv::Mat1i probeComponents;
    cv::connectedComponents(bin, probeComponents, 4, CV_32S);
    for (const auto &z : zones) {
      const auto point=todo.at(z.label);
      const int prior=probePrevious.empty()?0:probePrevious(point);
      std::cerr<<"SEEDTRACE iter="<<iter+1<<" id="<<z.label<<" n="<<todo.size()<<" area="<<cv::countNonZero(z.mask)<<" prior="<<prior<<" siblings=";
      if (prior) for (const auto &[label,p] : std::map<int,cv::Point>(todo.begin(),todo.end())) {
        if(label!=z.label && probePrevious(p)==prior)
          std::cerr<<label<<":"<<(probeComponents(p)==0?"gone":(probeComponents(p)==probeComponents(point)?"same":"split"))<<",";
      }
      std::cerr<<'\n';
    }
    probePrevious=probeComponents;

''' + needle)
args.output.write_text(s)
