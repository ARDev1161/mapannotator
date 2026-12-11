"""Generate temporary observed CLI and marker-label sources, without changing segmentation."""
import argparse
from pathlib import Path

from instrument import DUMP, MARK


def inject(source: str, anchor: str, snippet: str) -> str:
    if source.count(anchor) != 1:
        raise ValueError(f"expected one anchor: {anchor!r}")
    return source.replace(anchor, snippet + anchor)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path)
    parser.add_argument("markers", type=Path)
    parser.add_argument("cli_out", type=Path)
    parser.add_argument("markers_out", type=Path)
    args = parser.parse_args()
    cli = args.cli.read_text()
    if cli.count(MARK) != 1:
        raise ValueError("expected one graph anchor")
    cli = cli.replace(MARK, MARK + "\n" + DUMP)
    cli = inject(cli, "    // Этап сегментации", r'''
    auto probeTransform = cv::getRotationMatrix2D(
        cv::Point2f(raw.cols / 2.0F, raw.rows / 2.0F), alignmentAngle, 1.0);
    cv::invertAffineTransform(probeTransform, probeTransform);
    cv::Mat probePad, probeClearance;
    cv::copyMakeBorder(raw>=254,probePad,1,1,1,1,cv::BORDER_CONSTANT,0);
    cv::distanceTransform(probePad,probeClearance,cv::DIST_L2,cv::DIST_MASK_PRECISE);
    for (const auto &[id,p] : std::map<int,cv::Point>(labels.centroids.begin(),labels.centroids.end())) {
      const int cx=p.x+cropInfo.left, cy=p.y+cropInfo.top;
      auto q=[&](int row){return cvRound(probeTransform.at<double>(row,0)*cx +
                                  probeTransform.at<double>(row,1)*cy +
                                  probeTransform.at<double>(row,2));};
      const int x=q(0), y=q(1);
      const bool valid=x>=0 && x<raw.cols && y>=0 && y<raw.rows;
      std::cerr<<"MARKER_ORIGINAL "<<id<<" "<<p.x<<" "<<p.y<<" "<<x<<" "<<y<<" "
               <<(valid?int(raw.at<uchar>(y,x)):-1)<<" "
               <<(valid?double(probeClearance.at<float>(y+1,x+1))*mapInfo.resolution:-1)<<"\n";
    }
''')
    markers = inject(args.markers.read_text(), "    LabelsInfo labelInfo = getCentroids(dilated);", r'''
    cv::Mat1i probeIslands, probeClusters;
    const int nProbeIslands=cv::connectedComponents(labels,probeIslands,8,CV_32S);
    const int nProbeClusters=cv::connectedComponents(dilated,probeClusters,8,CV_32S);
    std::vector<int> probeRaw(nProbeClusters), probeSize(nProbeClusters);
    std::vector<std::set<int>> probeSources(nProbeClusters);
    for(int y=0;y<dilated.rows;++y) for(int x=0;x<dilated.cols;++x) {
      int c=probeClusters(y,x), i=probeIslands(y,x);
      if(c) {
        ++probeSize[c];
        if(i) {++probeRaw[c]; probeSources[c].insert(i);}
      }
    }
    std::cerr<<"PEAK_COUNT "<<nProbeIslands-1<<" "<<nProbeClusters-1<<"\n";
''')
    out = "    return labelInfo;"
    markers = inject(markers,out,r'''
    for(const auto &[id,p] : std::map<int,cv::Point>(labelInfo.centroids.begin(),labelInfo.centroids.end()))
      std::cerr<<"PEAK_CLUSTER "<<id<<" "<<probeSize[id]<<" "<<probeRaw[id]
               <<" "<<probeSources[id].size()<<" "<<probeClusters(p)<<" "
               <<p.x<<" "<<p.y<<"\n";
''')
    markers = inject(markers, "        if (p.x < 0 || p.y < 0 || p.x >= backgroundMask.cols",r'''
        const bool inside=p.x>=0 && p.y>=0 && p.x<backgroundMask.cols && p.y<backgroundMask.rows;
        std::cerr<<"MARKER_INITIAL "<<it->first<<" "<<(inside?int(backgroundMask(p)!=0):-1)
                 <<" "<<(inside?int(binaryDilated(p)!=0):-1)<<"\n";
''')
    args.cli_out.write_text("#include <map>\n"+cli)
    args.markers_out.write_text("#include <map>\n"+markers)


if __name__ == "__main__":
    main()
