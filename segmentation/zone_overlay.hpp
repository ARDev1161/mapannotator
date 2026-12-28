#pragma once
#include "zone_runs.hpp"
#include <opencv2/imgproc.hpp>

namespace zone_overlay {
// Paint only the zone runs into one destination image. A tiny per-colour
// LUT uses OpenCV's own rounding and saturation, exactly matching
// addWeighted, without a second full-size colour canvas.
template<class Color>
void render(const std::vector<ZoneMask>& zones,const cv::Mat& base,
            cv::Rect roi,double alpha,Color color,cv::Mat& dst) {
    CV_Assert(base.type()==CV_8UC1 || base.type()==CV_8UC3);
    CV_Assert(roi.width>0&&roi.height>0);
    const auto src=base(roi);
    dst.create(roi.size(),CV_8UC3);
    if(src.channels()==1)cv::cvtColor(src,dst,cv::COLOR_GRAY2BGR);
    else src.copyTo(dst);
    alpha=std::clamp(alpha,0.,1.);
    if(alpha==0.)return;
    cv::Mat3b levels(1,256),ink(1,256),blend;
    for(int v=0;v<256;++v)levels(0,v)=cv::Vec3b(v,v,v);
    for(const auto& zone:zones){
        CV_Assert(zone.size()==roi.size());
        ink.setTo(color(zone.label));
        cv::addWeighted(levels,1.-alpha,ink,alpha,0.,blend);
        const auto* lut=blend.ptr<cv::Vec3b>();
        for(const auto& r:zone.runs()){
            auto* out=dst.ptr<cv::Vec3b>(r.y);
            if(src.channels()==1){
                const auto* row=src.ptr<uchar>(r.y);
                for(int x=r.x0;x<r.x1;++x)out[x]=lut[row[x]];
            }else{
                const auto* row=src.ptr<cv::Vec3b>(r.y);
                for(int x=r.x0;x<r.x1;++x){
                    const auto b=row[x];
                    out[x]=cv::Vec3b(lut[b[0]][0],lut[b[1]][1],lut[b[2]][2]);
                }
            }
        }
    }
}
}
