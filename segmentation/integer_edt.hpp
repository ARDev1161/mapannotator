#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>
#include <opencv2/core.hpp>

namespace integer_edt {

// Exact squared Euclidean distance on a finite ROI. First find the closest
// occupied cell along each column, then compute the integer lower envelope
// of the resulting one-dimensional parabolas. No rounded intersection;
// ties select either equal-distance site. Return false for ROIs whose
// dimensions or absent obstacles require the existing OpenCV fallback.
struct Scratch {
    cv::Mat1w vertical;
    std::vector<int> last,sites,cost,starts;
};
inline bool transform(const cv::Mat1b& src,cv::Mat1i& out,Scratch& scratch){
    const int h=src.rows,w=src.cols;
    if(h<=0||w<=0||h>=65535||int64_t(h)*h+int64_t(w)*w>=std::numeric_limits<int>::max()/2)return false;
    scratch.vertical.create(src.size());
    scratch.last.assign(w,-1);
    bool hasWall=false;
    for(int y=0;y<h;++y){
        const auto* row=src.ptr<uchar>(y);auto* d=scratch.vertical.ptr<uint16_t>(y);
        for(int x=0;x<w;++x){
            if(!row[x]){scratch.last[x]=y;hasWall=true;}
            const int p=scratch.last[x];d[x]=p<0?65535:uint16_t(y-p);
        }
    }
    if(!hasWall)return false;
    std::fill(scratch.last.begin(),scratch.last.end(),h);
    for(int y=h-1;y>=0;--y){
        const auto* row=src.ptr<uchar>(y);auto* d=scratch.vertical.ptr<uint16_t>(y);
        for(int x=0;x<w;++x){
            if(!row[x])scratch.last[x]=y;
            const int p=scratch.last[x];
            if(p<h)d[x]=std::min(d[x],uint16_t(p-y));
        }
    }
    out.create(src.size());
    scratch.sites.resize(w);scratch.starts.resize(w);scratch.cost.resize(w);
    auto floor_div=[](int n,int d){return n>=0?n/d:-((-n+d-1)/d);};
    for(int y=0;y<h;++y){
        const auto* d=scratch.vertical.ptr<uint16_t>(y);auto* dest=out.ptr<int>(y);
        int end=-1;
        for(int q=0;q<w;++q){
            if(d[q]==65535)continue;
            const int fq=int(d[q])*d[q];int start=0;
            while(end>=0){
                const int p=scratch.sites[end];
                const int num=fq+q*q-scratch.cost[end]-p*p;
                const int cross=floor_div(num,2*(q-p))+1;
                if(cross>scratch.starts[end]){start=cross;break;}
                --end;
            }
            if(start>=w)continue;
            ++end;scratch.sites[end]=q;scratch.starts[end]=start;scratch.cost[end]=fq;
        }
        CV_Assert(end>=0);
        int k=0;
        for(int x=0;x<w;++x){
            if(k<end&&scratch.starts[k+1]<=x)++k;
            const int dx=x-scratch.sites[k];dest[x]=scratch.cost[k]+dx*dx;
        }
    }
    return true;
}
}
