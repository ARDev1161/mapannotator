#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace mapping {

// Immutable original observed free cells. Row spans are normally compact;
// fragmented input falls back to one bit per cell. No retained dense image.
// Coordinates for clearance are continuous pixel-corner coordinates.
class ObservedFree {
    struct Span { int begin, end; };
    cv::Size size_;
    std::vector<Span> spans_;
    std::vector<size_t> offsets_;
    std::vector<uint64_t> bits_;

    const Span* containing(int x,int y) const {
        auto begin=spans_.begin()+offsets_[y],end=spans_.begin()+offsets_[y+1];
        auto it=std::upper_bound(begin,end,x,[](int px,const Span& s){return px<s.begin;});
        if(it==begin)return nullptr;
        --it;
        return x<it->end?&*it:nullptr;
    }

    double horizontalClearance(int row,double x,double cap) const {
        const int col=int(std::floor(x));
        if(!freeAt(col,row))return 0.0;
        if(bits_.empty()) {
            const Span* run=containing(col,row);
            return std::min({cap,x-run->begin,run->end-x});
        }
        // Fragmented rows normally hit the next obstacle immediately; stop at
        // the current radius bound even on a long free run.
        double d=cap;
        for(int a=col; a>=0 && x-a<d+1.0; --a) {
            if(!freeAt(a,row)){d=std::min(d,x-(a+1));break;}
            if(a==0)d=std::min(d,x);
        }
        for(int b=col+1;b<size_.width && b-x<d+1.0;++b) {
            if(!freeAt(b,row)){d=std::min(d,b-x);break;}
            if(b+1==size_.width)d=std::min(d,size_.width-x);
        }
        return std::max(0.0,d);
    }

public:
    ObservedFree(const cv::Mat1b& source, uchar threshold):size_(source.size()) {
        CV_Assert(!source.empty());
        const size_t packedWords=(source.total()+63)/64;
        const size_t packedBytes=packedWords*sizeof(uint64_t);
        const size_t fixed=(size_t(source.rows)+1)*sizeof(size_t);
        const size_t limit=packedBytes>fixed?(packedBytes-fixed)/sizeof(Span):0;
        size_t count=0;
        // Count first to avoid temporarily allocating an enormous RLE when
        // the occupancy is highly fragmented.
        for(int y=0;y<source.rows && count<=limit;++y) {
            const auto* p=source.ptr<uchar>(y);
            bool inside=false;
            for(int x=0;x<source.cols;++x) {
                const bool free=p[x]>=threshold;
                if(free&&!inside && ++count>limit)break;
                inside=free;
            }
        }
        if(count<=limit && fixed<=packedBytes) {
            spans_.reserve(count);offsets_.reserve(size_t(source.rows)+1);
            for(int y=0;y<source.rows;++y) {
                offsets_.push_back(spans_.size());
                const auto* p=source.ptr<uchar>(y);
                for(int x=0;x<source.cols;) {
                    while(x<source.cols && p[x]<threshold)++x;
                    const int a=x;
                    while(x<source.cols && p[x]>=threshold)++x;
                    if(a<x)spans_.push_back({a,x});
                }
            }
            offsets_.push_back(spans_.size());
        } else {
            bits_.assign(packedWords,0);
            size_t index=0;
            for(int y=0;y<source.rows;++y) {
                const auto* p=source.ptr<uchar>(y);
                for(int x=0;x<source.cols;++x,++index)
                    if(p[x]>=threshold)bits_[index>>6]|=uint64_t(1)<<(index&63);
            }
        }
    }

    cv::Size size() const {return size_;}
    size_t storageBytes() const {
        return spans_.capacity()*sizeof(Span)+offsets_.capacity()*sizeof(size_t)+bits_.capacity()*sizeof(uint64_t);
    }
    bool freeAt(int x,int y) const {
        if(x<0||y<0||x>=size_.width||y>=size_.height)return false;
        if(bits_.empty())return containing(x,y)!=nullptr;
        const size_t i=size_t(y)*size_.width+x;
        return (bits_[i>>6]>>(i&63))&1;
    }

    // Exact Euclidean distance to the nearest blocked cell square or map
    // exterior, capped at maxRadius. Only rows intersecting the current
    // radius are queried. Unknown and occupied cells are both not observed free.
    double clearance(cv::Point2d p,double maxRadius) const {
        if(p.x<0||p.y<0||p.x>=size_.width||p.y>=size_.height||maxRadius<=0.0)return 0.;
        if(!freeAt(int(std::floor(p.x)),int(std::floor(p.y))))return 0.;
        double best=std::min({maxRadius,p.x,p.y,size_.width-p.x,size_.height-p.y});
        const int lo=std::max(0,int(std::floor(p.y-best)));
        const int hi=std::min(size_.height-1,int(std::floor(p.y+best)));
        for(int y=lo;y<=hi && best>0.;++y) {
            const double dy=std::max({double(y)-p.y,0.,p.y-double(y+1)});
            if(dy>=best)continue;
            const double dx=horizontalClearance(y,p.x,best);
            best=std::min(best,std::hypot(dx,dy));
        }
        return best;
    }
};

// Crop-relative aligned grid coordinates -> original occupancy frame.
// The OpenCV affine transform is expressed in pixel-centre coordinates;
// use half-cell offsets for physical points on shared faces.
class ObservedView {
    const ObservedFree& source_;
    cv::Matx23d inverse_;
    cv::Point crop_;
    bool orthogonal_;
public:
    ObservedView(const ObservedFree& source,double degrees,cv::Point crop)
        : source_(source),crop_(crop),orthogonal_(std::abs(std::remainder(degrees,90.0))<1e-12) {
        auto transform=cv::getRotationMatrix2D(
            cv::Point2f(source.size().width/2.0F,source.size().height/2.0F),degrees,1.0);
        cv::invertAffineTransform(transform,inverse_);
    }
    cv::Point2d toSource(cv::Point2d p) const {
        const auto q=inverse_*cv::Vec3d(p.x+crop_.x-0.5,p.y+crop_.y-0.5,1.0);
        return {q[0]+0.5,q[1]+0.5};
    }
    bool freeAt(int x,int y) const {
        const auto p=toSource({x+0.5,y+0.5});
        return source_.freeAt(int(std::floor(p.x)),int(std::floor(p.y)));
    }
    double clearance(cv::Point2d p,double maxRadius) const {
        return source_.clearance(toSource(p),maxRadius);
    }

    // Crossing is one pixel long, with centre/end samples spaced by half a
    // pixel. On the original orthogonal grid the minimum occurs at a sample.
    // On rotated grids the distance-to-obstacle function is 1-Lipschitz,
    // hence subtract a quarter pixel (maximum distance to the nearest sample)
    // to obtain a conservative bound over the whole centre-to-centre step.
    double crossingClearance(cv::Point2d p,cv::Point2d halfNormal,double maxRadius) const {
        const double margin=orthogonal_?0.:0.25;
        const double cap=maxRadius+margin;
        const double sampled=std::min({clearance(p,cap),
            clearance(p+halfNormal,cap),clearance(p-halfNormal,cap)});
        return std::max(0.,sampled-margin);
    }
};

} // namespace mapping
