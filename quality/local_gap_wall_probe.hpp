#pragma once
#include <opencv2/core.hpp>
#include <algorithm>
#include <cmath>
#include <vector>
namespace local_gap {
inline std::vector<cv::Point> bridge(const cv::Mat1b& skeleton,const cv::Mat1b& walls,
    const cv::Mat1b& support,const cv::Mat1b& prior,const cv::Mat1b& hough,
    cv::Point end,double pxPerMetre)
{
    if (!(std::isfinite(pxPerMetre) && pxPerMetre>0)) return {};
    const cv::Rect bounds(0,0,walls.cols,walls.rows);
    if (!bounds.contains(end) || !support(end) || !skeleton(end)) return {};
    const int cap=static_cast<int>(std::min(std::floor(pxPerMetre),
                      double(std::max(walls.rows,walls.cols))));
    const double straight=std::max(4.,std::ceil(.20*pxPerMetre-1e-8));
    if (straight>=std::max(walls.rows,walls.cols)) return {};
    for (const cv::Point d : {cv::Point(1,0),{-1,0},{0,1},{0,-1}}) {
        const cv::Point across(-d.y,d.x);
        bool straightStem=true;
        for (int i=0;i<=int(straight);++i) {
            const cv::Point p=end-i*d;
            if (!bounds.contains(p) || !skeleton(p) || !walls(p)) {
                straightStem=false; break;
            }
            for (int side : {-1,1}) {
                const cv::Point v=p+side*across;
                if (!bounds.contains(v) || skeleton(v)) straightStem=false;
            }
        }
        if (!straightStem) continue;
        std::vector<cv::Point> gap;
        for (int i=1;i<=cap;++i) {
            const cv::Point p=end+i*d;
            if (!bounds.contains(p)) break;
            if (walls(p)) {
                const cv::Point next=p+d;
                if (!gap.empty() && bounds.contains(next) &&
                    walls(next) && support(p) && support(next)) return gap;
                break;
            }
            if (hough(p) || prior(p)) break;
            gap.push_back(p);
        }
    }
    return {};
}
}
