// Geometric support for opt-in room fallback wall continuation.
#pragma once
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

namespace room_wall_support {
struct Ray {
    cv::Point2f start, direction; // Unit Hough direction.
    bool exterior;
};

inline cv::Mat1b exteriorConnected(const cv::Mat1b &occupied)
{
    cv::Mat1i labels;
    const int n=cv::connectedComponents(occupied,labels,8,CV_32S);
    std::vector<uchar> attached(n,0);
    for (int x=0; x<labels.cols; ++x) {
        attached[labels(0,x)]=255;
        attached[labels(labels.rows-1,x)]=255;
    }
    for (int y=0; y<labels.rows; ++y) {
        attached[labels(y,0)]=255;
        attached[labels(y,labels.cols-1)]=255;
    }
    attached[0]=0;
    cv::Mat1b exterior(labels.size());
    for (int y=0; y<labels.rows; ++y)
        for (int x=0; x<labels.cols; ++x)
            exterior(y,x)=attached[labels(y,x)];
    return exterior;
}

// Admit long, slender detached observations independently of raster heading.
// Filled-wall length estimate (uniform line variance = L^2/12); relative
// slenderness allows raster noise while rejecting compact obstacles.
inline cv::Mat1b wallShaped(const cv::Mat1b &occupied,double minLengthPx, bool preserveAssembly=false)
{
    cv::Mat1i labels;
    const int n=cv::connectedComponents(occupied,labels,8,CV_32S);
    struct Moment { double n=0,x=0,y=0,xx=0,yy=0,xy=0; };
    std::vector<Moment> moments(n);
    for (int y=0; y<labels.rows; ++y) {
        for (int x=0; x<labels.cols; ++x) {
            const auto id=labels(y,x);
            if (!id) continue;
            auto &m=moments[id];
            ++m.n; m.x+=x; m.y+=y; m.xx+=double(x)*x; m.yy+=double(y)*y; m.xy+=double(x)*y;
        }
    }
    std::vector<uchar> supported(n,0);
    for (int id=1; id<n; ++id) {
        const auto &m=moments[id];
        if (m.n<2) continue;
        const double a=m.xx/m.n-std::pow(m.x/m.n,2), d=m.yy/m.n-std::pow(m.y/m.n,2);
        const double b=m.xy/m.n-(m.x/m.n)*(m.y/m.n);
        const double gap=std::hypot(a-d,2*b);
        const double hi=.5*(a+d+gap), lo=std::max(0.,.5*(a+d-gap));
        const bool slender=12*hi>=minLengthPx*minLengthPx && hi>=16*std::max(lo,1./12);
        // A detached bank of partitions may be wide in both axes. Whole
        // component slenderness alone incorrectly drops its internal rays.
        const bool assembly=preserveAssembly &&
            12*hi>=16*minLengthPx*minLengthPx && 12*lo>=4*minLengthPx*minLengthPx;
        if (slender || assembly)
            supported[id]=255;
    }
    cv::Mat1b out(labels.size());
    for (int y=0; y<labels.rows; ++y)
        for (int x=0; x<labels.cols; ++x)
            out(y,x)=supported[labels(y,x)];
    return out;
}

inline std::optional<float> pairReach(const Ray &from, const std::vector<Ray> &ends, float maxDistance)
{
    constexpr float angleCos=.9659258f; // 15 degrees.
    constexpr float transverse=1.5f; // Same cell tolerance as original Hough endpoint support.
    float best=std::numeric_limits<float>::infinity();
    for (const auto &to : ends) {
        if (!to.exterior || from.direction.dot(to.direction)>-angleCos) continue;
        const auto delta=to.start-from.start;
        const auto along=delta.dot(from.direction);
        if (along<=0 || along>=best || delta.dot(delta)>maxDistance*maxDistance) continue;
        const auto acrossFrom=delta.x*from.direction.y-delta.y*from.direction.x;
        const auto acrossTo=delta.x*to.direction.y-delta.y*to.direction.x;
        if (std::abs(acrossFrom)>transverse || std::abs(acrossTo)>transverse) continue;
        if ((-delta).dot(to.direction)<=0) continue;
        best=along;
    }
    return std::isfinite(best) ? std::optional<float>{best} : std::nullopt;
}
// A detached wall can meet an earlier isolated room over a short gap even
// if the target has no opposing Hough endpoint. Never extend into open space
// on this evidence: check the same raster steps and distance cap as the grower.
inline std::optional<float> priorRoomReach(
    const Ray &from, const cv::Mat1b &walls, const cv::Mat1b &priorOccupied,
    double lineLengthPx, double pxPerMetre, float originalLimit)
{
    if (priorOccupied.empty() || lineLengthPx < 2.0*pxPerMetre)
        return std::nullopt;
    const float maximum=std::min(originalLimit, static_cast<float>(.5*pxPerMetre));
    if (!(maximum>=1.0f)) return std::nullopt;
    auto pos=from.start;
    auto cell=cv::Point(cvRound(pos.x),cvRound(pos.y));
    const cv::Rect bounds(0,0,walls.cols,walls.rows);
    if (!bounds.contains(cell) || !walls(cell)) return std::nullopt;
    bool crossedFree=false;
    // Include the original grower's own repeated rounded-cell stop.
    for (int count=0;count<walls.rows+walls.cols;++count) {
        pos+=from.direction;
        const float along=(pos-from.start).dot(from.direction);
        if (along>maximum) break;
        const cv::Point next(cvRound(pos.x),cvRound(pos.y));
        if (next==cell || !bounds.contains(next)) break;
        cell=next;
        if (walls(cell)) {
            if (crossedFree) break;
        } else if (priorOccupied(cell)) {
            return crossedFree ? std::optional<float>{along} : std::nullopt;
        } else {
            crossedFree=true;
        }
    }
    return std::nullopt;
}
} // namespace room_wall_support
