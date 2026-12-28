#include "rle_zone_geometry.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace mapping::rle_zone_geometry {
namespace {
using Vertex = uint64_t;
Vertex vertex(int x, int y) {
    return (uint64_t(uint32_t(y)) << 32) | uint32_t(x);
}
cv::Point point(Vertex v) {
    return {int(uint32_t(v)), int(uint32_t(v >> 32))};
}
struct Edge {
    Vertex from, to;
    uint8_t direction; // right, down, left, up (image frame)
};
size_t rowEnd(const std::vector<ZoneRun>& r, size_t first) {
    if (first == r.size()) return first;
    size_t last = first + 1;
    while (last < r.size() && r[last].y == r[first].y) ++last;
    return last;
}

// Difference of the two sorted, disjoint row interval sets, in increasing x.
// Runs in the gap are exactly the horizontal faces exposed on this side.
template<class Emit>
void exposed(const std::vector<ZoneRun>& r, size_t begin, size_t end,
             size_t otherBegin, size_t otherEnd, Emit emit) {
    size_t j = otherBegin;
    for (size_t i=begin; i<end; ++i) {
        int x = r[i].x0;
        const int stop = r[i].x1;
        while (j<otherEnd && r[j].x1<=x) ++j;
        for (size_t k=j; k<otherEnd && r[k].x0<stop; ++k) {
            if (r[k].x0>x) emit(x,std::min(stop,r[k].x0));
            x=std::max(x,r[k].x1);
            if (x>=stop) break;
        }
        if (x<stop) emit(x,stop);
    }
}

} // namespace

Geometry measure(const ZoneMask& zone, const MapInfo& map) {
    if (!(map.resolution>0.0) || !std::isfinite(map.resolution) ||
        zone.size()!=cv::Size(map.width,map.height))
        throw std::invalid_argument("invalid zone geometry frame");
    Geometry result;
    result.area_m2=zone.area()*map.resolution*map.resolution;
    const auto& runs=zone.runs();
    if(runs.empty()) return result;

    // One zone at a time. Horizontal edges are intervals, rather than one
    // object per pixel, and each vertical edge is at a run endpoint.
    std::vector<Edge> edges;
    edges.reserve(std::min<size_t>(runs.size()*2,65536));
    uint64_t faces=0;
    auto add=[&](int x,int y,int nx,int ny,uint8_t dir) {
        if(x==nx && y==ny) return;
        edges.push_back({vertex(x,y),vertex(nx,ny),dir});
        faces += uint64_t(std::abs(nx-x))+uint64_t(std::abs(ny-y));
    };
    size_t previousBegin=0, previousEnd=0;
    for(size_t begin=0;begin<runs.size();) {
        const size_t end=rowEnd(runs,begin);
        const size_t nextEnd=rowEnd(runs,end);
        const int y=runs[begin].y;
        const bool above=previousBegin<previousEnd && runs[previousBegin].y==y-1;
        const bool below=end<nextEnd && runs[end].y==y+1;
        exposed(runs,begin,end,previousBegin,above?previousEnd:previousBegin,
                [&](int a,int b){add(a,y,b,y,0);});
        exposed(runs,begin,end,end,below?nextEnd:end,
                [&](int a,int b){add(b,y+1,a,y+1,2);});
        for(size_t i=begin;i<end;++i) {
            add(runs[i].x0,y+1,runs[i].x0,y,3);
            add(runs[i].x1,y,runs[i].x1,y+1,1);
        }
        previousBegin=begin;previousEnd=end;begin=end;
    }
    result.perimeter_m=double(faces)*map.resolution;

    // Deterministic start and incidence lookup, without a hash table or
    // dense raster. At shared diagonal vertices turn right first so that
    // two corner-touching components remain independent closed rings.
    std::sort(edges.begin(),edges.end(),[](const Edge& a,const Edge& b){
        return std::tie(a.from,a.direction,a.to)<std::tie(b.from,b.direction,b.to);
    });
    std::vector<bool> used(edges.size(),false);
    std::vector<cv::Point2f> localPoints;
    result.min={std::numeric_limits<double>::infinity(),std::numeric_limits<double>::infinity()};
    result.max={-result.min.x,-result.min.y};
    auto append=[&](std::vector<cv::Point2d>& loop,Vertex key) {
        const auto p=point(key);
        localPoints.emplace_back(float(p.x),float(p.y));
        // pixelToWorld accepts pixel centres. Subtract half a cell to map
        // raster vertices to exact cell corners.
        const auto world=pixelToWorld({p.x-0.5,p.y-0.5},map);
        result.min.x=std::min(result.min.x,world.x);
        result.min.y=std::min(result.min.y,world.y);
        result.max.x=std::max(result.max.x,world.x);
        result.max.y=std::max(result.max.y,world.y);
        loop.push_back(world);
    };
    for(size_t i=0;i<edges.size();++i)if(!used[i]) {
        size_t cur=i;
        const Vertex start=edges[i].from;
        const uint8_t firstDir=edges[i].direction;
        uint8_t lastDir=firstDir;
        std::vector<cv::Point2d> loop;
        append(loop,start);
        for(;;) {
            const Edge& edge=edges[cur];
            used[cur]=true;
            if(cur!=i && edge.direction!=lastDir) append(loop,edge.from);
            lastDir=edge.direction;
            if(edge.to==start) break;
            auto first=std::lower_bound(edges.begin(),edges.end(),edge.to,
                [](const Edge& e,Vertex key){return e.from<key;});
            size_t best=edges.size();
            int priority=5;
            for(auto it=first;it!=edges.end()&&it->from==edge.to;++it) {
                const size_t idx=size_t(it-edges.begin());
                if(used[idx])continue;
                const int turn=(it->direction-edge.direction+4)%4;
                const int rank=turn==1?0:turn==0?1:turn==3?2:3;
                if(rank<priority){priority=rank;best=idx;}
            }
            if(best==edges.size()) throw std::runtime_error("open RLE zone contour");
            cur=best;
        }
        if(firstDir==lastDir) loop.erase(loop.begin());
        if(loop.size()<4)throw std::runtime_error("degenerate RLE zone contour");
        loop.push_back(loop.front());
        result.rings.push_back(std::move(loop));
    }
    // Use local grid coordinates for the oriented rectangle, avoiding loss
    // of float precision from a potentially large world origin.
    if(!localPoints.empty()) {
        const auto rect=cv::minAreaRect(localPoints);
        const double w=rect.size.width,h=rect.size.height;
        if(std::min(w,h)>0.0) {
            result.length_m=std::max(w,h)*map.resolution;
            result.width_m=std::min(w,h)*map.resolution;
            result.aspect_ratio=std::max(w,h)/std::min(w,h);
            cv::Point2f corners[4];
            rect.points(corners);
            const auto a=corners[1]-corners[0],b=corners[2]-corners[1];
            const auto v=cv::norm(a)>=cv::norm(b)?a:b;
            // Rotate to world frame using the exact map transformation.
            const double c=std::cos(map.theta),s=std::sin(map.theta);
            const cv::Point2d world{c*v.x+s*v.y,s*v.x-c*v.y};
            const double magnitude=cv::norm(world);
            if(magnitude>0.)result.major_axis=world/magnitude;
        }
    }
    return result;
}
} // namespace mapping::rle_zone_geometry
