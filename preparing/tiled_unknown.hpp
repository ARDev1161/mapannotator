#pragma once
#include <algorithm>
#include <limits>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace tiled_unknown {
constexpr uchar black=190,white=230,gray=205;

// Every path in OpenCV's 3x3 L2 chamfer metric takes a horizontal, vertical,
// or diagonal step with cost >= 0.955 per unit in either coordinate. Use
// the conservative 0.95 bound and strict inequality so omitted sources
// cannot change the winning class, including float-rounding ties.
template<class Source>
inline cv::Mat1b dissolveMixedByTiles(const Source& src,int tileSide=1024,cv::Mat1b dst={}) {
    CV_Assert(!src.empty()&&tileSide>0);
    if(dst.empty())dst.create(src.size());
    cv::Mat1b scratch;
    cv::Mat1f distance;
    std::vector<float> blackAtGray;
    for(int y0=0;y0<src.rows;y0+=tileSide)for(int x0=0;x0<src.cols;x0+=tileSide){
        cv::Rect core(x0,y0,std::min(tileSide,src.cols-x0),std::min(tileSide,src.rows-y0));
        int left=core.br().x,top=core.br().y,right=core.x,bottom=core.y;
        size_t count=0;
        for(int y=core.y;y<core.br().y;++y){
            const auto* row=src.template ptr<uchar>(y);auto* out=dst.ptr<uchar>(y);
            for(int x=core.x;x<core.br().x;++x){
                const uchar v=row[x];
                if(v<=black)out[x]=0;
                else if(v>=white)out[x]=254;
                else{
                    ++count;
                    left=std::min(left,x);top=std::min(top,y);
                    right=std::max(right,x+1);bottom=std::max(bottom,y+1);
                }
            }
        }
        if(!count)continue; // No distance transform at all on fully known tiles.
        const cv::Rect target(left,top,right-left,bottom-top);
        int halo=64;
        blackAtGray.reserve(count);
        for(;;){
            const int x0=std::max(0,target.x-halo),y0=std::max(0,target.y-halo);
            const int x1=std::min(src.cols,target.br().x+halo),y1=std::min(src.rows,target.br().y+halo);
            const cv::Rect roi(x0,y0,x1-x0,y1-y0);
            cv::compare(src(roi),black,scratch,cv::CMP_GT);
            cv::distanceTransform(scratch,distance,cv::DIST_L2,3);
            blackAtGray.clear();
            for(int y=target.y;y<target.br().y;++y){
                const auto* row=src.template ptr<uchar>(y);const auto* d=distance.ptr<float>(y-roi.y);
                for(int x=target.x;x<target.br().x;++x)
                    if(row[x]>black&&row[x]<white)blackAtGray.push_back(d[x-roi.x]);
            }
            cv::compare(src(roi),white,scratch,cv::CMP_LT);
            cv::distanceTransform(scratch,distance,cv::DIST_L2,3);
            size_t i=0;float maxNearest=0.f;
            for(int y=target.y;y<target.br().y;++y){
                const auto* row=src.template ptr<uchar>(y);const auto* d=distance.ptr<float>(y-roi.y);
                auto* out=dst.ptr<uchar>(y);
                for(int x=target.x;x<target.br().x;++x)if(row[x]>black&&row[x]<white){
                    const float db=blackAtGray[i++], dw=d[x-roi.x];
                    out[x]=db<=dw?0:254;
                    maxNearest=std::max(maxNearest,std::min(db,dw));
                }
            }
            int bound=std::numeric_limits<int>::max();
            if(roi.x>0)bound=std::min(bound,target.x-roi.x+1);
            if(roi.y>0)bound=std::min(bound,target.y-roi.y+1);
            if(roi.br().x<src.cols)bound=std::min(bound,roi.br().x-target.br().x+1);
            if(roi.br().y<src.rows)bound=std::min(bound,roi.br().y-target.br().y+1);
            if(roi.size()==src.size() || double(maxNearest)<.95*bound)break;
            const int limit=std::max(src.rows,src.cols);
            halo=halo>=limit/2?limit:halo*2;
        }
    }
    return dst;
}

// Process complete unknown components. A path from a gray component to
// any known source must first reach its boundary. If that boundary has
// only one known class, the other class cannot be nearer. For mixed
// components the one-pixel enlarged bounding box contains every
// possible first known source; nearest-class comparison is unchanged.
template<class Source>
inline cv::Mat1b dissolveMixed(const Source& src,int tileSide=1024,cv::Mat1b dst={}) {
    constexpr uchar Unseen=205, InComponent=206;
    constexpr size_t scratchBudget=32*1024*1024;
    struct Run {int y,x0,x1;};
    if(dst.empty())dst.create(src.size());
    for(int y=0;y<src.rows;++y){
        const auto* row=src.template ptr<uchar>(y);auto* out=dst.ptr<uchar>(y);
        for(int x=0;x<src.cols;++x)out[x]=row[x]<=black?0:row[x]>=white?254:Unseen;
    }
    std::vector<Run> runs;
    std::vector<float> blackAtGray;
    cv::Mat1b scratch;cv::Mat1f dist;
    // The conservatively bounded dimension avoids saturation of OpenCV's
    // fixed-point chamfer transform when a white-only component is huge.
    const bool noSaturation = 0.955 * (double(src.rows)+src.cols) < 65000.;
    for(int y=0;y<src.rows;++y)for(int x=0;x<src.cols;++x){
        if(dst(y,x)!=Unseen)continue;
        runs.clear();
        bool hasBlack=false,hasWhite=false,tooMany=false;
        int left=src.cols,top=src.rows,right=0,bottom=0;
        size_t pixels=0;
        auto boundary=[&](int yy,int xx){
            if(yy<0||yy>=src.rows||xx<0||xx>=src.cols)return;
            const uchar v=src(yy,xx);
            if(v<=black)hasBlack=true;
            else if(v>=white)hasWhite=true;
        };
        auto visit=[&](int yy,int xx)->int{
            auto* row=dst.ptr<uchar>(yy);
            if(row[xx]!=Unseen)return xx+1;
            int a=xx,b=xx+1;
            while(a>0&&row[a-1]==Unseen)--a;
            while(b<src.cols&&row[b]==Unseen)++b;
            std::fill(row+a,row+b,InComponent);
            runs.push_back({yy,a,b});
            if(runs.size()>scratchBudget/sizeof(Run))tooMany=true;
            left=std::min(left,a);right=std::max(right,b);
            top=std::min(top,yy);bottom=std::max(bottom,yy+1);
            pixels+=b-a;
            return b;
        };
        visit(y,x);
        for(size_t i=0;i<runs.size()&&!tooMany;++i){
            const auto r=runs[i];
            boundary(r.y,r.x0-1);boundary(r.y,r.x1);
            for(int yy:{r.y-1,r.y+1}){
                if(yy<0||yy>=src.rows)continue;
                const int end=std::min(src.cols,r.x1+1);
                int xx=std::max(0,r.x0-1);
                while(xx<end&&!tooMany){
                    if(dst(yy,xx)==Unseen)xx=visit(yy,xx);
                    else{boundary(yy,xx);++xx;}
                }
            }
        }
        if(tooMany){
            // A pathologically fragmented component is better handled
            // by the bounded tile sweep than by retaining millions of runs.
            std::vector<Run>().swap(runs);
            return dissolveMixedByTiles(src,tileSide,std::move(dst));
        }
        if((hasBlack&&!hasWhite)||(!hasBlack&&hasWhite&&noSaturation)){
            const uchar value=hasBlack?0:254;
            for(const auto& r:runs)std::fill(dst.ptr<uchar>(r.y)+r.x0,dst.ptr<uchar>(r.y)+r.x1,value);
            continue;
        }
        const int x0=std::max(0,left-1),y0=std::max(0,top-1);
        cv::Rect roi(x0,y0,std::min(src.cols,right+1)-x0,std::min(src.rows,bottom+1)-y0);
        if(9ULL*roi.area()+4ULL*pixels>scratchBudget){
            // Preserve the exact adaptive-halo behavior for genuinely wide
            // mixed-color components without making a large dense scratch.
            std::vector<Run>().swap(runs);
            scratch.release();dist.release();std::vector<float>().swap(blackAtGray);
            return dissolveMixedByTiles(src,tileSide,std::move(dst));
        }
        cv::compare(src(roi),black,scratch,cv::CMP_GT);
        cv::distanceTransform(scratch,dist,cv::DIST_L2,3);
        blackAtGray.clear();blackAtGray.reserve(pixels);
        for(const auto& r:runs){
            const auto* row=dist.ptr<float>(r.y-roi.y);
            blackAtGray.insert(blackAtGray.end(),row+r.x0-roi.x,row+r.x1-roi.x);
        }
        cv::compare(src(roi),white,scratch,cv::CMP_LT);
        cv::distanceTransform(scratch,dist,cv::DIST_L2,3);
        size_t i=0;
        for(const auto& r:runs){
            const auto* row=dist.ptr<float>(r.y-roi.y);auto* out=dst.ptr<uchar>(r.y);
            for(int xx=r.x0;xx<r.x1;++xx)out[xx]=blackAtGray[i++]<=row[xx-roi.x]?0:254;
        }
    }
    return dst;
}

// Standalone entry point used for equivalence tests and callers without a
// prior classification summary.
inline cv::Mat1b dissolve(const cv::Mat1b& src,int tileSide=1024) {
    bool b=false,w=false,g=false;
    for(int y=0;y<src.rows;++y){const auto* row=src.template ptr<uchar>(y);
        for(int x=0;x<src.cols;++x){
            const uchar v=row[x];if(v<=black)b=true;else if(v>=white)w=true;else g=true;
        }
    }
    if(!g)return src.clone();
    if(!b||!w)return cv::Mat1b(src.size(),b?uchar(0):w?uchar(254):gray);
    return dissolveMixed(src,tileSide);
}
}
