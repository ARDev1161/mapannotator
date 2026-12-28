#include "../segmentation/zone_adjacency.hpp"
#include <random>
#include <set>
#include <stdexcept>
#include <iostream>

static auto reference(const std::vector<ZoneMask>& zones, cv::Size size, bool diagonals) {
    cv::Mat1i dense(size, 0);
    for (const auto& z : zones) z.paint(dense, z.label);
    std::unordered_map<int, std::set<int>> tmp;
    for (int y=0; y<dense.rows; ++y) for (int x=0; x<dense.cols; ++x) {
        int a=dense(y,x);
        if(a<=0) continue;
        for(int dy=0;dy<=1;++dy) for(int dx=-1;dx<=1;++dx){
            if((dy==0 && dx!=1)|| (!diagonals && dy && dx)) continue;
            if(y+dy>=dense.rows || x+dx<0 || x+dx>=dense.cols) continue;
            int b=dense(y+dy,x+dx);
            if(b>0 && a!=b) {tmp[a].insert(b);tmp[b].insert(a);}
        }
    }
    std::unordered_map<int,std::vector<int>> result;
    for(const auto& [id,nei]:tmp) result[id]={nei.begin(),nei.end()};
    return result;
}
int main() {
    std::mt19937 rng(892342);
    for (int trial=0;trial<1000;++trial) {
        const cv::Size size(1+rng()%37,1+rng()%37);
        std::vector<ZoneMask> zones;
        cv::Mat1i dense(size,0);
        for(int y=0;y<size.height;++y) for(int x=0;x<size.width;++x)
            dense(y,x)=rng()%7;
        for(int j=1;j<=6;++j) {
            cv::Mat1b m=dense==j;
            // Some artificial overlap cases: original raster is last-writer-wins.
            if(trial%3==0) for(int k=0;k<7;++k) m(rng()%size.height,rng()%size.width)=255;
            zones.emplace_back(j*17,m);
        }
        if(trial%2) std::shuffle(zones.begin(),zones.end(),rng);
        for(bool diag:{false,true})
            if (zone_adjacency::fromRuns(zones,size,diag)!=reference(zones,size,diag))
                throw std::runtime_error("RLE adjacency differs from painted reference");
    }
    std::cout << "1000 random maps, 4/8-connectivity and overlap: exact\n";
}
