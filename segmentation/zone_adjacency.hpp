#pragma once
#include "zone_runs.hpp"
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <tuple>

namespace zone_adjacency {
// Sweep the sorted RLE streams in row order; hold only two rows of intervals.
// Support the same last-writer-wins semantics as the old label image on overlap.
inline std::unordered_map<int,std::vector<int>> fromRuns(
    const std::vector<ZoneMask>& zones, cv::Size size, bool diagonals) {
    struct Cursor { int y; size_t zone,run; };
    struct Later {
        bool operator()(const Cursor& a,const Cursor& b)const {
            return std::tie(a.y,a.zone)>std::tie(b.y,b.zone);
        }
    };
    struct Span { int start,end,label; size_t order; };
    std::priority_queue<Cursor,std::vector<Cursor>,Later> heap;
    for(size_t i=0;i<zones.size();++i) {
        CV_Assert(zones[i].size()==size);
        if(!zones[i].runs().empty()) heap.push({zones[i].runs()[0].y,i,0});
    }
    std::unordered_map<int,std::unordered_set<int>> tmp;
    auto connect=[&](int a,int b) {
        if(a>0 && b>0 && a!=b) {tmp[a].insert(b);tmp[b].insert(a);}
    };
    std::vector<Span> previous,current;
    std::vector<int> scratch;
    int prevY=-2;
    while(!heap.empty()) {
        const int y=heap.top().y;
        current.clear();
        do {
            auto c=heap.top();heap.pop();
            const auto& z=zones[c.zone]; const auto& r=z.runs()[c.run];
            current.push_back({r.x0,r.x1,z.label,c.zone});
            if(++c.run<z.runs().size()) {c.y=z.runs()[c.run].y;heap.push(c);}
        } while(!heap.empty() && heap.top().y==y);
        std::sort(current.begin(),current.end(),[](auto a,auto b){return a.start<b.start;});
        bool overlap=false;
        for(size_t i=1;i<current.size();++i)
            if(current[i].start<current[i-1].end) {overlap=true;break;}
        if(overlap) {
            // Normally disjoint. For overlapping or externally supplied masks,
            // reproduce original paint order with a single raster row.
            std::sort(current.begin(),current.end(),[](auto a,auto b){return a.order<b.order;});
            scratch.assign(size.width,0);
            for(auto r:current) std::fill(scratch.begin()+r.start,scratch.begin()+r.end,r.label);
            current.clear();
            for(int x=0;x<size.width;) {
                int start=x,label=scratch[x++];
                while(x<size.width && scratch[x]==label) ++x;
                if(label) current.push_back({start,x,label,0});
            }
        }
        for(size_t i=1;i<current.size();++i)
            if(current[i-1].end==current[i].start)
                connect(current[i-1].label,current[i].label);
        if(y==prevY+1) {
            size_t j=0;
            const int delta=diagonals?1:0;
            for(const auto& a:current) {
                while(j<previous.size() && previous[j].end<=a.start-delta) ++j;
                for(size_t k=j;k<previous.size() && previous[k].start<a.end+delta;++k)
                    connect(a.label,previous[k].label);
            }
        }
        previous.swap(current);
        prevY=y;
    }
    std::unordered_map<int,std::vector<int>> adjacency;
    adjacency.reserve(tmp.size());
    for(auto& [id,set]:tmp) {
        auto& neighbors=adjacency[id];
        neighbors.assign(set.begin(),set.end());
        std::sort(neighbors.begin(),neighbors.end());
    }
    return adjacency;
}
}
