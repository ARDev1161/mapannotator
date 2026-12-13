#include "map_processing.hpp"
#include <iostream>

int main() {
    cv::setNumThreads(1);
    cv::Mat1b free(2000, 2000, uchar(0));
    LabelsInfo labels{};
    int count = 0;
    for (int y=0; y<2000; y+=100)
        for (int x=0; x<2000; x+=100) {
            free(cv::Rect(x+5,y+5,90,90)).setTo(255);
            labels.centroids[++count] = {x+50,y+50};
        }
    auto zones = segmentByGaussianThreshold(free, labels, {});
    CV_Assert(zones.size() == 400);
    size_t bytes = 0;
    cv::Mat1i ids(free.size(), 0);
    for (const auto &z : zones) {
        bytes += z.mask.total();
        CV_Assert(cv::countNonZero(z.mask)==8100);
        ids(z.bounds()).setTo(z.label,z.mask);
        CV_Assert(z.bounds().contains(labels.centroids.at(z.label)));
    }
    CV_Assert(bytes <= free.total());
    CV_Assert(cv::countNonZero((ids>0)!=free)==0);
    std::cout << "400 zones: " << bytes << " mask bytes versus "
              << free.total()*zones.size() << " full-size bytes\n";

    // Two independent interfaces between the same pair of zones.
    cv::Mat1i grid(20,20,0);
    grid(cv::Rect(2,3,6,12)).setTo(1);
    grid(cv::Rect(8,3,6,12)).setTo(2);
    grid(cv::Rect(8,6,1,6)).setTo(0);
    MapInfo metadata{.1, 3., -2., .37, 20, 20};
    mapping::ZoneGraph graph;
    std::vector<ZonePortal> portals;
    zones.clear();
    for (int i : {1,2}) {
        cv::Rect box(i==1?2:8,3,6,12);
        zones.push_back({i, cv::Mat1b(grid(box)==i), box.tl()});
    }
    buildGraph(graph,zones,grid,metadata,{},nullptr,&portals);
    CV_Assert(portals.size()==2);
    for (const auto &p : portals) {
        CV_Assert(p.a==1 && p.b==2 && p.chain.size()==4);
        CV_Assert(std::abs(p.width_m-.3)<1e-8);
        for (auto point : p.chain)
            CV_Assert(std::abs(worldToPixel(point,metadata).x-7.5)<1e-8);
    }
}
