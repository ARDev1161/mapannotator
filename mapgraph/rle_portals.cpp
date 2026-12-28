#include "rle_portals.hpp"
#include "../segmentation/zone_row_sweep.hpp"

#include <cstdint>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace mapping::rle_portals {
namespace {
using Key=uint64_t;
struct Face {Key a,b;};
Key key(int x,int y){return (uint64_t(uint32_t(y))<<32)|uint32_t(x);}
cv::Point point(Key v){return {int(uint32_t(v)),int(uint32_t(v>>32))};}

void appendPoint(std::vector<cv::Point>& chain,cv::Point p) {
    if(chain.size()>=2) {
        auto a=chain.back()-chain[chain.size()-2],b=p-chain.back();
        if(int64_t(a.x)*b.y==int64_t(a.y)*b.x && int64_t(a.x)*b.x+int64_t(a.y)*b.y>0) {
            chain.back()=p;
            return;
        }
    }
    chain.push_back(p);
}

// Distance to obstacles is 1-Lipschitz along each straight segment. After
// sampling its midpoint, a subinterval whose upper bound cannot beat the
// current best can be skipped without changing the sampled maximum.
double measuredWidth(const std::vector<cv::Point>& chain,const ObservedView& observed) {
    if(chain.size()<2)return 0.;
    double cap=cv::norm(chain.back()-chain.front());
    if(cap==0.) {
        // A completely enclosed adjacent island has no endpoint chord.
        // Report the best locally open straight portion conservatively.
        for(size_t i=1;i<chain.size();++i)cap=std::max(cap,cv::norm(chain[i]-chain[i-1]));
    }
    const double radius=cap/2.;
    double best=0.;
    for(size_t i=1;i<chain.size() && best<radius;++i) {
        const cv::Point d=chain[i]-chain[i-1];
        const int length=std::abs(d.x)+std::abs(d.y);
        if(!length)continue;
        const cv::Point2d dir(double(d.x)/length,double(d.y)/length);
        const cv::Point2d normal(-dir.y*.5,dir.x*.5);
        const cv::Point2d start=chain[i-1];
        auto sample=[&](int halfStep) {
            const cv::Point2d p=start+dir*(halfStep*.5);
            return observed.crossingClearance(p,normal,radius);
        };
        auto scan=[&](auto&& self,int lo,int hi)->void {
            if(lo>hi||best+1e-12>=radius)return;
            const int mid=lo+(hi-lo)/2;
            const double r=sample(mid);
            best=std::max(best,r);
            if(r+(mid-lo)*.5>best+1e-12)self(self,lo,mid-1);
            if(r+(hi-mid)*.5>best+1e-12)self(self,mid+1,hi);
        };
        scan(scan,0,2*length);
    }
    return 2.*best;
}
} // namespace

std::vector<Portal> measure(const std::vector<ZoneMask>& zones,const MapInfo& map,
                            const ObservedView& observed,double minWidthM) {
    if(!(map.resolution>0.)||!std::isfinite(map.resolution)||
       !std::isfinite(minWidthM)||minWidthM<0.)
        throw std::invalid_argument("invalid portal geometry parameters");
    std::map<std::pair<int,int>,std::vector<Face>> contacts;
    auto add=[&](int a,int b,Key x,Key y) {
        if(a>0&&b>0&&a!=b&&x!=y)contacts[std::minmax(a,b)].push_back({x,y});
    };
    zone_rows::sweep(zones,{map.width,map.height},
        [&](int y,const auto& current,const auto& previous,bool consecutive) {
            for(size_t i=1;i<current.size();++i) {
                const auto& a=current[i-1];const auto& b=current[i];
                const int x=b.start;
                if(a.end==x && a.label!=b.label && observed.freeAt(x-1,y)&&observed.freeAt(x,y))
                    add(a.label,b.label,key(x,y),key(x,y+1));
            }
            if(!consecutive)return;
            size_t j=0;
            for(const auto& a:current) {
                while(j<previous.size()&&previous[j].end<=a.start)++j;
                for(size_t k=j;k<previous.size()&&previous[k].start<a.end;++k) {
                    const auto& b=previous[k];
                    if(a.label==b.label)continue;
                    const int stop=std::min(a.end,b.end);
                    for(int x=std::max(a.start,b.start);x<stop;) {
                        while(x<stop&&(!observed.freeAt(x,y-1)||!observed.freeAt(x,y)))++x;
                        const int begin=x;
                        while(x<stop&&observed.freeAt(x,y-1)&&observed.freeAt(x,y))++x;
                        if(begin<x)add(a.label,b.label,key(begin,y),key(x,y));
                    }
                }
            }
        });
    std::vector<Portal> result;
    for(const auto& [pair,faces]:contacts) {
        // Sorted endpoint incidence, local to one adjacent zone pair. A branch
        // vertex terminates an opening instead of joining distinct doorways.
        std::vector<std::pair<Key,size_t>> incidence;
        incidence.reserve(faces.size()*2);
        for(size_t i=0;i<faces.size();++i) {
            incidence.emplace_back(faces[i].a,i);incidence.emplace_back(faces[i].b,i);
        }
        std::sort(incidence.begin(),incidence.end());
        auto at=[&](Key v){
            auto a=std::lower_bound(incidence.begin(),incidence.end(),std::make_pair(v,size_t(0)));
            auto b=a;
            while(b!=incidence.end()&&b->first==v)++b;
            return std::make_pair(a,b);
        };
        std::vector<bool> used(faces.size(),false);
        auto trace=[&](Key start,size_t edge) {
            std::vector<cv::Point> chain{point(start)};
            Key cur=start;
            for(;;) {
                used[edge]=true;
                const Face& f=faces[edge];
                const Key next=f.a==cur?f.b:f.a;
                appendPoint(chain,point(next));
                auto [a,b]=at(next);
                if(b-a!=2)break;
                size_t choose=faces.size();
                for(auto it=a;it!=b;++it)if(!used[it->second]){choose=it->second;break;}
                if(choose==faces.size())break;
                cur=next;edge=choose;
            }
            const double width=measuredWidth(chain,observed)*map.resolution;
            if(width<=0.||width+1e-9<minWidthM)return;
            Portal p;p.a=pair.first;p.b=pair.second;p.width_m=width;
            for(const auto& q:chain)p.chain_code.push_back(pixelToWorld({q.x-.5,q.y-.5},map));
            result.push_back(std::move(p));
        };
        for(size_t i=0;i<incidence.size();) {
            const Key v=incidence[i].first;
            size_t end=i+1;while(end<incidence.size()&&incidence[end].first==v)++end;
            if(end-i!=2)
                for(size_t j=i;j<end;++j)if(!used[incidence[j].second])trace(v,incidence[j].second);
            i=end;
        }
        for(size_t i=0;i<faces.size();++i)if(!used[i])trace(faces[i].a,i);
    }
    return result;
}
} // namespace mapping::rle_portals
