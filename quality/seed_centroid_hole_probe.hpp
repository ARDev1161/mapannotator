#pragma once
#include <opencv2/imgproc.hpp>
#include <limits>
#include <map>
#include <cstdint>
#include <tuple>
#include <unordered_map>
#include <vector>

inline std::map<int, cv::Point> repairBlockedPeakCentroids(
        const cv::Mat1b &peaks, const cv::Mat1b &dilated, const cv::Mat1f &distance,
        const std::unordered_map<int, cv::Point> &anchors, bool holesOnly)
{
    cv::Mat1i labels, stats;
    cv::Mat centroid;
    cv::connectedComponentsWithStats(dilated,labels,stats,centroid,8,CV_32S);
    cv::Mat1b occupied(peaks.size(),uchar(0));
    for (const auto &[id,p] : anchors)
        if (distance(p)>0.f) occupied(p)=255;
    std::map<int, cv::Point> moves;
    for (const auto &[id,p] : std::map<int,cv::Point>(anchors.begin(),anchors.end())) {
        if (distance(p)>0.f) continue;
        const cv::Rect bounds(stats(id,cv::CC_STAT_LEFT),stats(id,cv::CC_STAT_TOP),
                              stats(id,cv::CC_STAT_WIDTH),stats(id,cv::CC_STAT_HEIGHT));
        if (holesOnly) {
            cv::Mat1b complement = labels(bounds) != id;
            cv::Mat1b padded;
            cv::copyMakeBorder(complement,padded,1,1,1,1,cv::BORDER_CONSTANT,255);
            cv::floodFill(padded,{0,0},127,nullptr,cv::Scalar(),cv::Scalar(),4);
            if (padded(p-bounds.tl()+cv::Point(1,1))!=255) continue;
        }
        float best=-1.f;
        std::int64_t nearest=std::numeric_limits<std::int64_t>::max();
        cv::Point chosen(-1,-1);
        for (int y=bounds.y;y<bounds.br().y;++y) for(int x=bounds.x;x<bounds.br().x;++x) {
            const cv::Point q(x,y);
            if (labels(q)!=id || !peaks(q) || occupied(q) || distance(q)<=0.f) continue;
            const auto dx=std::int64_t(x)-p.x, dy=std::int64_t(y)-p.y;
            const auto d=dx*dx+dy*dy;
            if (distance(q)>best || (distance(q)==best && d<nearest)) {
                best=distance(q); nearest=d; chosen=q;
            }
        }
        if (chosen.x>=0) { occupied(chosen)=255; moves.emplace(id,chosen); }
    }
    return moves;
}
