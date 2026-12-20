#pragma once
#include "../segmentation/labelmapping.hpp"

namespace tracking {
// Recover tightly cropped rooms only when the source proves that every
// component has a continuous free inner rim and an occupied outer rim.
// Unknown space is distinct from occupancy. Interior obstacles stay blocked.
inline bool recoverEnclosures(const cv::Mat1b& raw, const cv::Mat1b& unknown,
                              double resolution, double minArea, double clearance,
                              int erosion, cv::Mat& rank, LabelsInfo& labels,
                              std::vector<ZoneMask>& zones) {
    if (raw.empty() || unknown.size()!=raw.size() || !(resolution>0) ||
        !std::isfinite(resolution) || erosion<0) return false;
    cv::Mat1b free = (raw >= 250) & (unknown == 0);
    if (!zones.empty() && cv::countNonZero(free) <= cv::countNonZero(rank)) return false;
    cv::Mat1i ids, stats;
    cv::Mat centres;
    const int n = cv::connectedComponentsWithStats(free,ids,stats,centres,8);
    if (n < 2 || n > 17 || (!zones.empty() && n-1 <= int(zones.size()))) return false;

    std::vector<ZoneMask> recovered;
    LabelsInfo points;
    points.numLabels = n;
    points.centroidLabels = cv::Mat1i::zeros(raw.size());
    cv::Mat1b result(raw.size(),uchar(0));
    for (int i=1; i<n; ++i) {
        const int* s = stats.ptr<int>(i);
        cv::Rect box(s[cv::CC_STAT_LEFT],s[cv::CC_STAT_TOP],
                     s[cv::CC_STAT_WIDTH],s[cv::CC_STAT_HEIGHT]);
        if (box.width<3 || box.height<3 || box.x<1 || box.y<1 ||
            box.br().x>=raw.cols || box.br().y>=raw.rows ||
            s[cv::CC_STAT_AREA]<0.90*box.area() || cv::countNonZero(unknown(box)))
            return false;
        const cv::Rect outer = box + cv::Size(2,2) - cv::Point(1,1);
        cv::Mat1b ring(outer.size(),uchar(1));
        ring(cv::Rect(1,1,box.width,box.height)).setTo(0);
        if (cv::countNonZero(ring & ((raw(outer)>65) | (unknown(outer)!=0)))) return false;
        cv::Mat1b inner(box.size(),uchar(1));
        inner(cv::Rect(1,1,box.width-2,box.height-2)).setTo(0);
        if (cv::countNonZero(inner & (ids(box)!=i))) return false;

        cv::Mat1b mask = ids == i;
        if (erosion) cv::erode(mask,mask,cv::Mat(),cv::Point(-1,-1),erosion);
        const int area = cv::countNonZero(mask);
        if (!area || area*resolution*resolution<minArea) return false;
        cv::Mat1i parts;
        if (cv::connectedComponents(mask,parts,8)!=2) return false;
        cv::Mat1f dist;
        cv::distanceTransform(mask,dist,cv::DIST_L2,5);
        double radius;
        cv::Point seed;
        cv::minMaxLoc(dist,nullptr,&radius,nullptr,&seed);
        if (radius<clearance) return false;
        points.centroids.emplace(i,seed);
        points.centroidLabels(seed)=i;
        result.setTo(1,mask);
        recovered.push_back({i,mask});
    }
    rank=result;
    labels=std::move(points);
    zones=std::move(recovered);
    return true;
}
} // namespace tracking
