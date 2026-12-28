#pragma once
#include "../segmentation/run_components.hpp"
#include <cmath>
#include <optional>
#include <vector>

namespace crop_components {

// Gray-island removal only changes some nonzero/nonwhite pixels to 255.
// If every such pixel already thresholds like 255, that traversal and its
// output raster cannot affect the binary result.
inline bool grayThresholdEquivalent(const cv::Mat1b& a,double threshold) {
    if(!std::isfinite(threshold))return false;
    if(threshold<0||threshold>=255)return true;
    for(int y=0;y<a.rows;++y){
        const auto*p=a.ptr<uchar>(y);
        for(int x=0;x<a.cols;++x)
            if(p[x]!=0&&p[x]!=255&&p[x]<=threshold)return false;
    }
    return true;
}


// Prove the dominant exterior contour without tracing it. Each unit square
// whose four corners are foreground pixels lies inside that component's
// exterior contour, so the number of these disjoint squares is a lower
// bound on its exterior contour area. Every other component's exterior
// contour area is at most its pixel-centre bounding-box area. A strict
// separation proves the same winner as RETR_EXTERNAL + contourArea, including
// nested components: an enclosing component's upper bound would be larger.
// Ambiguous shapes, ties and overly fragmented inputs use the original
// contour algorithm instead.
inline std::optional<cv::Rect> dominantCrop(const cv::Mat1b& source,double threshold) {
    if(source.empty()||!std::isfinite(threshold))return std::nullopt;
    std::vector<uchar> row(source.cols);
    const size_t limit=std::min(source.total(),size_t(128)*1024*1024);
    auto cc=run_components::Components::buildRows(source.size(),8,[&](int y){
        const auto*p=source.ptr<uchar>(y);
        for(int x=0;x<source.cols;++x)row[x]=p[x]>threshold?255:0;
        return row.data();
    },limit);
    if(!cc)return std::nullopt;
    const auto& components=cc->components();
    if(components.empty())return cv::Rect{};
    const auto& runs=cc->runs();
    std::vector<int64_t> lower(components.size(),0);
    int prevStart=0,prevEnd=0,previousY=-2;
    for(int start=0;start<int(runs.size());){
        const int y=runs[start].y;
        int end=start+1;while(end<int(runs.size())&&runs[end].y==y)++end;
        if(previousY+1==y){
            int i=prevStart,j=start;
            while(i<prevEnd&&j<end){
                const auto&a=runs[i];const auto&b=runs[j];
                int length=std::min(a.end,b.end)-std::max(a.begin,b.begin);
                if(length>1){
                    CV_Assert(a.parent==b.parent);
                    lower[a.parent]+=length-1;
                }
                if(a.end<=b.end)++i;else ++j;
            }
        }
        prevStart=start;prevEnd=end;previousY=y;start=end;
    }
    const int winner=std::max_element(lower.begin(),lower.end())-lower.begin();
    if(!lower[winner])return std::nullopt;
    for(int c=0;c<int(components.size());++c)if(c!=winner){
        const auto& b=components[c].bounds;
        const int64_t upper=int64_t(std::max(0,b.width-1))*std::max(0,b.height-1);
        if(upper>=lower[winner])return std::nullopt;
    }
    return components[winner].bounds;
}
}
