#pragma once

#include "zone_runs.hpp"
#include <algorithm>
#include <queue>
#include <tuple>
#include <vector>

namespace zone_rows {
struct Span { int start,end,label; size_t order; };

// Sweep RLE in row order, retaining only previous/current rows. The overlap
// fallback preserves the original last-writer-wins painting semantics.
template<class Observer>
void sweep(const std::vector<ZoneMask>& zones, cv::Size size, Observer observe) {
    struct Cursor { int y; size_t zone,run; };
    struct Later {
        bool operator()(const Cursor& a,const Cursor& b)const {
            return std::tie(a.y,a.zone)>std::tie(b.y,b.zone);
        }
    };
    std::priority_queue<Cursor,std::vector<Cursor>,Later> heap;
    for(size_t i=0;i<zones.size();++i) {
        CV_Assert(zones[i].size()==size);
        if(!zones[i].runs().empty()) heap.push({zones[i].runs()[0].y,i,0});
    }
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
        observe(y,current,previous,y==prevY+1);
        previous.swap(current);
        prevY=y;
    }
}
} // namespace zone_rows
