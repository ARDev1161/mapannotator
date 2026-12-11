#include "utils.hpp"
#include "mapgraph/zonegraph.hpp"
#include <cassert>
#include <iostream>
int main() {
    MapInfo original{0.05, 2.1, -3.2, 0.7, 240, 310};
    for (double angle : {0., 17., -32., 90.}) {
        auto cropped=alignedCropMapInfo(original,angle,21,13,200,190);
        auto rotation=cv::getRotationMatrix2D(cv::Point2f(original.width/2.0F,original.height/2.0F),angle,1.);
        for (auto p : {cv::Point2d(30,40),cv::Point2d(140,100),cv::Point2d(230,180)}) {
            cv::Point2d q(rotation.at<double>(0,0)*p.x+rotation.at<double>(0,1)*p.y+rotation.at<double>(0,2)-21,
                          rotation.at<double>(1,0)*p.x+rotation.at<double>(1,1)*p.y+rotation.at<double>(1,2)-13);
            auto expected=pixelToWorld(p,original);
            assert(cv::norm(expected-pixelToWorld(q,cropped))<1e-9);
            assert(cv::norm(q-worldToPixel(expected,cropped))<1e-9);
        }
    }
    mapping::ZoneGraph graph;
    auto a=graph.addNode(2,{},10.,14.,{1,2},{},mapping::AABB{{0,0},{2,5}});
    auto b=graph.addNode(1,{},20.,18.,{3,2},{});
    assert(graph.allNodes().front()->id()==1);
    assert(graph.addNode(2,{},0,0,{0,0},{})==a);
    assert(!graph.connectZones(1,1,1.));
    assert(!graph.connectZones(1,2,0.));
    assert(!graph.connectZones(1,3,1.));
    assert(graph.connectZones(1,2,0.85));
    assert(a->features().AR==2.5);
    assert(a->features().N==1);
    assert(a->features().w_min==0.85);
    assert(b->neighbours().size()==1);
    assert(graph.removeNode(2));
    assert(b->neighbours().empty());
    std::cout<<"Geometry and graph regression tests passed\n";
}
