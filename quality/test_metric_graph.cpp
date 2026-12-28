#include "../map_processing.hpp"
#include "../mapgraph/observed_free.hpp"
#include "../mapgraph/agent_zone_info.hpp"

#include <iostream>
#include <cmath>

using namespace mapping;

int main() {
    cv::Mat1b left(16,24,uchar(0)),right(left.size(),uchar(0));
    left(cv::Rect(1,1,10,14)).setTo(255);
    left(cv::Rect(4,5,2,2)).setTo(0);
    right(cv::Rect(12,1,11,14)).setTo(255);
    left(cv::Rect(11,2,1,4)).setTo(255);
    left(cv::Rect(11,10,1,4)).setTo(255);
    cv::Mat1b raw=left|right;
    std::vector<ZoneMask> zones{ZoneMask(2,left),ZoneMask(5,right)};
    MapInfo map{0.1,2.,-3.,0.25,16,24};
    std::unordered_map<int,cv::Point> centers{{2,{2,5}},{5,{15,5}}};
    ObservedFree source(raw,250);
    ObservedView observed(source,0.,{0,0});
    ZoneGraph graph;
    buildGraph(graph,zones,map,centers,observed,0.);
    auto a=graph.getNode(2),b=graph.getNode(5);
    CV_Assert(a && b && a->contours().size()==2);
    CV_Assert(std::abs(a->area()-1.44)<1e-8);
    // 10x14 outer perimeter + 2x2 hole + two one-cell extensions
    CV_Assert(std::abs(a->perimeter()-6.0)<1e-8);
    CV_Assert(a->features().AR>1.0);
    CV_Assert(a->neighbours().size()==1 && b->neighbours().size()==1);
    const auto& p=a->neighbours().front();
    CV_Assert(p.widths_m.size()==2 && p.chain_codes.size()==2);
    CV_Assert(std::abs(p.widths_m[0]-.4)<1e-8 && std::abs(p.widths_m[1]-.4)<1e-8);
    for(const auto& c:p.chain_codes)CV_Assert(c.size()==2);
    PDDLGenerator gen(graph,false);
    const auto exported=agent_zones::buildAgentZones(zones,graph,gen,map,cv::CHAIN_APPROX_SIMPLE);
    CV_Assert(exported.size()==2 && exported[0].id==2 && exported[0].passages.size()==2);
    CV_Assert(exported[0].contours.size()==2 && !exported[0].chain_code.empty());
    CV_Assert(exported[0].passages[0].to_id==5 && exported[1].passages[0].to_id==2);
    std::cout << agent_zones::serializeAgentZones(exported) << "\n";
    graph.disconnectZones(2,5,.4);
    CV_Assert(a->neighbours().empty() && b->neighbours().empty());
}
