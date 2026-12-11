"""Diagnostic fallback: replace an invalid average only with an actual same-cluster peak."""
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text()
def insert(anchor,text):
    global s
    if s.count(anchor)!=1: raise ValueError(anchor)
    s=s.replace(anchor,text+anchor)
insert("int LabelMapping::addCornerCirclesHarris",
       "static thread_local const cv::Mat1b *probeEligible=nullptr;\n")
insert("    return labelInfo;",r'''
    if (probeEligible && std::getenv("MAPANNOTATOR_REPAIR_MARKER_PROBE")) {
      for (auto &[id,p] : labelInfo.centroids) {
        if ((*probeEligible)(p)) continue;
        cv::Point best(-1,-1);
        double bestD=std::numeric_limits<double>::infinity();
        for (int y=0; y<labels.rows; ++y) for(int x=0; x<labels.cols; ++x) {
          if (probeClusters(y,x)!=id || !labels.at<uchar>(y,x) || !(*probeEligible)(y,x)) continue;
          cv::Point q(x,y); const auto d=q-p;
          const double score=double(d.x)*d.x+double(d.y)*d.y;
          if(score<bestD) {bestD=score; best=q;}
        }
        if (best.x>=0) {
          if(labelInfo.centroidLabels(p)==id) labelInfo.centroidLabels(p)=0;
          std::cerr<<"PEAK_REPAIR "<<id<<" "<<p.x<<" "<<p.y<<" "<<best.x<<" "<<best.y<<"\n";
          p=best;
          labelInfo.centroidLabels(p)=id;
        }
      }
    }
''')
insert("    LabelsInfo labels = getSeeds(dist, 2, 9);","    probeEligible=&backgroundMask;\n")
insert("    labels.centroidLabels.setTo(-1, backgroundMask == 0);","    probeEligible=nullptr;\n")
Path(sys.argv[2]).write_text("#include <limits>\n"+s)
