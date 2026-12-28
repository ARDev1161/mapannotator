#pragma once
#include "zone_row_sweep.hpp"
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <tuple>

namespace zone_adjacency {
// Sweep the sorted RLE streams in row order; hold only two rows of intervals.
// Support the same last-writer-wins semantics as the old label image on overlap.
inline std::unordered_map<int,std::vector<int>> fromRuns(
    const std::vector<ZoneMask>& zones, cv::Size size, bool diagonals) {
    std::unordered_map<int,std::unordered_set<int>> tmp;
    auto connect=[&](int a,int b) {
        if(a>0 && b>0 && a!=b) {tmp[a].insert(b);tmp[b].insert(a);}
    };
    zone_rows::sweep(zones,size,[&](int, const auto& current, const auto& previous, bool consecutive) {
        for(size_t i=1;i<current.size();++i)
            if(current[i-1].end==current[i].start)
                connect(current[i-1].label,current[i].label);
        if(consecutive) {
            size_t j=0;
            const int delta=diagonals?1:0;
            for(const auto& a:current) {
                while(j<previous.size() && previous[j].end<=a.start-delta) ++j;
                for(size_t k=j;k<previous.size() && previous[k].start<a.end+delta;++k)
                    connect(a.label,previous[k].label);
            }
        }
    });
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
