from pathlib import Path
import sys
source, target=map(Path,sys.argv[1:])
s=source.read_text()
a='  const int maxSteps = result.rows + result.cols;'
assert s.count(a)==1
s=s.replace(a,'''  std::unordered_set<int> served;
  if (std::getenv("MAP_ROOM_LOCAL_GAP")) {
    for (const auto &e : active) {
      served.insert(cvRound(e.start.y) * result.cols + cvRound(e.start.x));
    }
  }
'''+a)
a='  return result;\n}\n\n//--------------------------------------------------------------------------'
assert s.count(a)==1
s=s.replace(a,r'''
  if (std::getenv("MAP_ROOM_LOCAL_GAP")) {
    CV_Assert(std::getenv("MAP_AREA_GEOMETRY_R0") && supportedFallbackResolution == 0.0);
    // This benchmark wrapper explicitly provides the input resolution.
    const double res=std::stod(std::getenv("MAP_ROOM_LOCAL_GAP_RESOLUTION"));
    CV_Assert(std::isfinite(res) && res>0.);
    auto support=room_wall_support::exteriorConnected(wallMask);
    cv::bitwise_or(support,room_wall_support::wallShaped(wallMask,1.0/res,true),support);
    std::vector<std::vector<cv::Point>> proposals;
    for (const auto &p : endpoints) {
      if (served.count(p.y*result.cols+p.x)) continue;
      auto addition=local_gap::bridge(skeleton,wallMask,support,priorOccupied,result,p,1.0/res);
      if (addition.empty()) continue;
      std::cerr << "LOCALGAP " << p.x << ' ' << p.y << ' '
                << addition.back().x << ' ' << addition.back().y << ' '
                << addition.size() << '\n';
      proposals.push_back(std::move(addition));
    }
    for (const auto &segment : proposals)
      for (const auto &p : segment) result(p)=255;
  }
'''+a)
target.write_text('#include "quality/local_gap_wall_probe.hpp"\n'+s)
