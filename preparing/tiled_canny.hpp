#pragma once
#include <algorithm>
#include <queue>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace tiled_canny {

// Exact Canny on thresholded grayscale. Equal low/high thresholds expose
// nonmaximum-suppressed candidates at each level. Global hysteresis is then
// an 8-connected flood from strong candidates through weak candidates.
inline cv::Mat1b edges(const cv::Mat& raw, double low, double high,
                       int aperture, bool l2, int tileSide=1024) {
    CV_Assert(!raw.empty()&&raw.channels()==1&&tileSide>0);
    CV_Assert(aperture==-1||aperture==3||aperture==5||aperture==7);
    if (low>high)std::swap(low,high);
    const int halo=(aperture==-1?1:aperture/2)+1;
    // With binary 0/255 samples and unscaled integer 3/5 Sobel kernels,
    // every nonzero gradient magnitude is >=255 (also for the L2 norm).
    // Thus no weak candidates can exist at these thresholds. Otherwise run
    // both thresholds and reconcile weak connectivity globally.
    const bool noWeak=(aperture==3||aperture==5)&&low>=0&&high<255;
    cv::Mat1b out(raw.size()),binary,lo,hi;
    for(int y=0;y<raw.rows;y+=tileSide)for(int x=0;x<raw.cols;x+=tileSide){
        const cv::Rect tile(x,y,std::min(tileSide,raw.cols-x),std::min(tileSide,raw.rows-y));
        const int x0=std::max(0,x-halo),y0=std::max(0,y-halo);
        const int x1=std::min(raw.cols,tile.br().x+halo),y1=std::min(raw.rows,tile.br().y+halo);
        const cv::Rect window(x0,y0,x1-x0,y1-y0),inner=tile-window.tl();
        if(raw.type()==CV_8U)
            cv::threshold(raw(window),binary,128,255,cv::THRESH_BINARY);
        else {
            raw(window).convertTo(binary,CV_8U,255.0);
            cv::threshold(binary,binary,128,255,cv::THRESH_BINARY);
        }
        if(noWeak) {
            cv::Canny(binary,lo,low,high,aperture,l2);
            lo(inner).copyTo(out(tile));
        } else {
            cv::Canny(binary,lo,low,low,aperture,l2);
            cv::Canny(binary,hi,high,high,aperture,l2);
            for(int r=0;r<tile.height;++r){
                const auto* a=lo.ptr<uchar>(inner.y+r)+inner.x;
                const auto* b=hi.ptr<uchar>(inner.y+r)+inner.x;
                auto* dst=out.ptr<uchar>(tile.y+r)+tile.x;
                for(int c=0;c<tile.width;++c)dst[c]=b[c]?2:a[c]?1:0;
            }
        }
    }
    if(noWeak)return out;
    // Mark weak runs reachable from strong pixels. Horizontal runs avoid a
    // per-pixel queue even when long edges span many tile boundaries.
    struct Run{int y,x0,x1;};
    std::queue<Run> pending;
    auto seed=[&](int y,int x){
        auto* p=out.ptr<uchar>(y);
        if(p[x]!=1)return x+1;
        int a=x,b=x+1;
        while(a>0&&p[a-1]==1)--a;
        while(b<out.cols&&p[b]==1)++b;
        std::fill(p+a,p+b,uchar(2));
        pending.push({y,a,b});
        return b;
    };
    auto seedRange=[&](int y,int a,int b){
        if(y<0||y>=out.rows)return;
        a=std::max(a,0);b=std::min(b,out.cols);
        while(a<b)a=seed(y,a);
    };
    for(int y=0;y<out.rows;++y){
        const auto* p=out.ptr<uchar>(y);
        for(int x=0;x<out.cols;){
            if(p[x]!=2){++x;continue;}
            int a=x++;
            while(x<out.cols&&p[x]==2)++x;
            if(a>0)seed(y,a-1);
            if(x<out.cols)seed(y,x);
            seedRange(y-1,a-1,x+1);seedRange(y+1,a-1,x+1);
        }
    }
    while(!pending.empty()){
        const auto r=pending.front();pending.pop();
        seedRange(r.y-1,r.x0-1,r.x1+1);
        seedRange(r.y+1,r.x0-1,r.x1+1);
    }
    for(int y=0;y<out.rows;++y){
        auto* p=out.ptr<uchar>(y);
        for(int x=0;x<out.cols;++x)p[x]=p[x]==2?255:0;
    }
    return out;
}
}
