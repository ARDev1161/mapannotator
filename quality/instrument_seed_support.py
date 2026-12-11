"""Generate temporary CLI/segmenter copies for an original-grid seed-support A/B."""
import argparse
from pathlib import Path

def before(s, needle, text):
    if s.count(needle) != 1:
        raise ValueError(f"expected one anchor: {needle!r}")
    return s.replace(needle, text + needle)

CLI = r'''
    // Geometry comes exclusively from the unmodified occupancy raster.
    cv::Mat1b padded, free = raw >= 254;
    cv::copyMakeBorder(free,padded,1,1,1,1,cv::BORDER_CONSTANT,0);
    cv::Mat1f rawClearance;
    cv::distanceTransform(padded,rawClearance,cv::DIST_L2,cv::DIST_MASK_PRECISE);
    cv::Mat1i rawComponents;
    cv::connectedComponents(free,rawComponents,4,CV_32S);
    cv::Mat1b footprint=(rawClearance(cv::Rect(1,1,raw.cols,raw.rows)) >
                         0.30/mapInfo.resolution);
    cv::Mat1i clearComponents;
    cv::connectedComponents(footprint,clearComponents,4,CV_32S);
    auto M=cv::getRotationMatrix2D(cv::Point2f(raw.cols/2.0F,raw.rows/2.0F), alignmentAngle,1.0);
    cv::invertAffineTransform(M,M);
    probeAnchors.clear();
    for (const auto &[id,p] : std::map<int,cv::Point>(labels.centroids.begin(),labels.centroids.end())) {
      const double x=p.x+cropInfo.left, y=p.y+cropInfo.top;
      const cv::Point q(cvRound(M.at<double>(0,0)*x+M.at<double>(0,1)*y+M.at<double>(0,2)),
                        cvRound(M.at<double>(1,0)*x+M.at<double>(1,1)*y+M.at<double>(1,2)));
      if (q.x<0 || q.y<0 || q.x>=raw.cols || q.y>=raw.rows) {
        probeAnchors[id]={0,0};
        std::cerr<<"SUPPORT_ANCHOR "<<id<<" outside "<<q.x<<" "<<q.y<<"\n";
      } else {
        probeAnchors[id]={rawComponents(q),clearComponents(q)};
        std::cerr<<"SUPPORT_ANCHOR "<<id<<" "<<q.x<<" "<<q.y<<" "
                 <<rawComponents(q)<<" "<<clearComponents(q)<<" "
                 <<rawClearance(q.y+1,q.x+1)*mapInfo.resolution<<"\n";
      }
    }
'''
OBSERVE = r'''
    for (const auto &[id,p] : std::map<int,cv::Point>(todo.begin(),todo.end())) {
      if (bin.at<uchar>(p)) continue;
      if (iter && !priorSupport(p)) continue;
      std::cerr<<"SUPPORT_LOSS "<<iter+1<<" "<<id<<" "
               <<int(eroded(p)!=0)<<" "
               <<int(blurred.at<uchar>(p)!=0)<<"\n";
    }
    bin.copyTo(priorSupport);
'''
ADMIT = r'''
      bool block=false;
      bool blurBlock=false;
      const auto a=probeAnchors.at(z.label);
      for (const auto &[peer,p] : std::map<int,cv::Point>(todo.begin(),todo.end())) {
        if (peer==z.label || bin.at<uchar>(p) || !z.mask(p)) continue;
        const auto b=probeAnchors.at(peer);
        const bool distinct = (a.first && b.first && a.first!=b.first) ||
                              (a.second && b.second && a.second!=b.second);
        std::cerr<<"SUPPORT_RESERVE "<<iter+1<<" "<<z.label<<" "<<peer
                 <<" "<<a.first<<" "<<b.first<<" "<<a.second<<" "<<b.second
                 <<" "<<distinct<<"\n";
        block |= distinct;
        if (!preBlur.empty() && eroded(p) && preBlur(todo.at(z.label)) &&
            preBlur(todo.at(z.label))==preBlur(p)) {
          blurBlock=true;
          std::cerr<<"SUPPORT_BLUR_VETO "<<iter+1<<" "<<z.label<<" "<<peer<<"\n";
        }
      }
      if (block && std::getenv("MAPANNOTATOR_SUPPORT_GUARD")) continue;
      if (blurBlock) continue;
'''
def generate(cli,seg):
    anchor_type="std::map<int,std::pair<int,int>> probeAnchors;\n"
    cli="#include <map>\nextern "+anchor_type+before(
        cli,"    auto zones = segmentByGaussianThreshold(rank, labels, segParams);",CLI)
    seg="#include <cstdlib>\n#include <map>\n"+anchor_type+before(
        seg,"  const int stallLimit = 42;","  cv::Mat1b priorSupport;\n")
    erode="    cv::erode(eroded, eroded, kernel, cv::Point(-1, -1), 1);"
    seg=before(seg,erode,r'''    if (std::getenv("MAPANNOTATOR_SUPPORT_ZERO_BORDER"))
      cv::erode(eroded, eroded, kernel, cv::Point(-1,-1), 1,
                cv::BORDER_CONSTANT, cv::Scalar(0));
    else
''')
    seg=before(seg,"    // TODO: maybe add downsample for optimization?",OBSERVE)
    seg=before(seg,"    for (auto &z : zones) {\n      cv::dilate(z.mask",
               r'''    cv::Mat1i preBlur;
    if (std::getenv("MAPANNOTATOR_SUPPORT_BLUR_VETO"))
      cv::connectedComponents(eroded,preBlur,4,CV_32S);
''')
    seg=before(seg,"      allZones.push_back(std::move(z));\n      todo.erase(z.label);",ADMIT)
    return cli,seg

def generate_seed_border(source):
    old="    cv::distanceTransform(backgroundMask, dist, cv::DIST_L2, cv::DIST_MASK_3);"
    return "#include <cstdlib>\n"+before(source,old,r'''    if (std::getenv("MAPANNOTATOR_SUPPORT_PAD_SEED_DISTANCE")) {
        cv::Mat1b padded;
        cv::Mat paddedDist;
        cv::copyMakeBorder(backgroundMask,padded,1,1,1,1,cv::BORDER_CONSTANT,0);
        cv::distanceTransform(padded,paddedDist,cv::DIST_L2,cv::DIST_MASK_3);
        dist=paddedDist(cv::Rect(1,1,backgroundMask.cols,backgroundMask.rows)).clone();
    } else
''')

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("cli", "segmenter", "cli_out", "segmenter_out"):
        p.add_argument(name,type=Path)
    p.add_argument("--seed-source", type=Path)
    p.add_argument("--seed-out", type=Path)
    a=p.parse_args()
    if {a.cli.resolve(),a.segmenter.resolve()} & {a.cli_out.resolve(),a.segmenter_out.resolve()}:
        p.error("write temporary copies only")
    cli,seg=generate(a.cli.read_text(),a.segmenter.read_text())
    a.cli_out.write_text(cli)
    a.segmenter_out.write_text(seg)
    if a.seed_source or a.seed_out:
        if not a.seed_source or not a.seed_out or a.seed_source.resolve()==a.seed_out.resolve():
            p.error("use --seed-source and a distinct --seed-out together")
        a.seed_out.write_text(generate_seed_border(a.seed_source.read_text()))
