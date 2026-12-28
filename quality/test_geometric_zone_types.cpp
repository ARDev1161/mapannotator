#include "../map_processing.hpp"
#include "../mapgraph/observed_free.hpp"
#include <iostream>
#include <cmath>
#include "../segmentation/zoneclassifier.h"
#include <fstream>
#include <filesystem>
using namespace mapping;

// Construct independently described rectangles, with neighboring observed
// spaces joined through narrow wall openings (no segmentation heuristics).
struct Case { const char* name; int w,h; std::vector<cv::Point> doors; const char* expected; };
static std::string classify(const Case& c, double res, double angle=0.) {
    const int margin=60, w=c.w, h=c.h;
    const cv::Size size(w+2*margin,h+2*margin);
    cv::Mat1b region(size,uchar(0)), raw(size,uchar(0));
    region(cv::Rect(margin,margin,w,h)).setTo(255);
    raw=region.clone();
    std::vector<ZoneMask> zones{ZoneMask(1,region)};
    std::unordered_map<int,cv::Point> centers{{1,{margin+w/2,margin+h/2}}};
    for(size_t i=0;i<c.doors.size();++i) {
        auto pos=c.doors[i];
        // Door coordinates are in cells relative to center rectangle.
        cv::Rect room,door;
        int half=(std::string(c.name)=="dead-end corridor"?h/2:4);
        const bool fragments=std::string(c.name)=="furnished room with small fragments";
        if(pos.x<0) {
            room={margin-51,margin+pos.y-20,50,40};
            door={margin-1,margin+pos.y-half,1,2*half};
        } else if(pos.x>=w) {
            room={margin+w+1,margin+pos.y-20,50,40};
            door={margin+w,margin+pos.y-half,1,2*half};
        } else if(pos.y<0) {
            room={margin+pos.x-20,margin-51,40,50};
            door={margin+pos.x-half,margin-1,2*half,1};
        } else {
            room={margin+pos.x-20,margin+h+1,40,50};
            door={margin+pos.x-half,margin+h,2*half,1};
        }
        cv::Mat1b neighbour(size,uchar(0));neighbour(door).setTo(255);
        if(!fragments)neighbour(room).setTo(255);
        raw|=neighbour; int id=int(i)+2;
        zones.emplace_back(id,neighbour);
        centers[id]={room.x+room.width/2,room.y+room.height/2};
    }
    MapInfo map{res,100.,-200.,angle,size.height,size.width};
    ObservedFree source(raw,250); ObservedView observed(source,0.,{0,0});
    ZoneGraph graph;buildGraph(graph,zones,map,centers,observed,0.);
    return graph.getNode(1)->type().path();
}
int main(){
    const std::vector<Case> cases={
        {"small isolated room",20,20,{},"Room"},
        {"elongated office, one entrance",100,50,{{-1,25}},"Room"},
        {"ordinary corridor, three separated doors",100,20,{{20,-1},{50,20},{80,-1}},"Passage.Corridor"},
        {"narrow connector",40,10,{{-1,5},{40,5}},"Passage.NarrowConnector"},
        {"door vestibule",12,12,{{-1,6},{12,6}},"Passage.DoorArea"},
        {"large warehouse",160,120,{},"OpenSpace"},
        {"dead-end corridor",100,24,{{-1,12}},"Passage.Corridor"},
        {"narrow long room with door",100,24,{{-1,12}},"Room"},
        {"furnished room with small fragments",65,60,{{-1,20},{65,40},{30,-1}},"Room"},
        {"compact multi-entrance hall",65,60,{{-1,20},{65,40},{30,-1}},"OpenSpace.HallVestibule"},
        {"ambiguous small private room",30,30,{{-1,15}},"Room"}
    };
    int errors=0;
    for(const auto& c:cases)for(double angle:{0.,.73}){
        auto got=classify(c,.1,angle);
        std::cout<<c.name<<" ("<<angle<<"): "<<got<<" expected "<<c.expected<<"\n";
        errors+=got!=c.expected;
    }
    // Dependent rules evaluate their predicate, not whether it happened to
    // win a previous priority comparison. Check independent zone state.
    const auto rules=std::filesystem::path("test-rule-dependencies.yaml");
    std::ofstream(rules) << R"(types:
  Passage: {id: 1, children: {NarrowConnector: {id: 102}}}
  Room: {id: 2}
  Unknown: {id: 0}
rules:
  - {name: narrow, priority: 20, type: Passage.NarrowConnector, expr: "connector and A < 5"}
  - {name: connector, priority: 10, type: Passage, expr: "N >= 2"}
  - {name: fallback, priority: 1, type: Room, expr: "true"}
)";
    ZoneClassifier custom(rules.string());
    ZoneFeatures f{}; f.A=3; f.N=2;
    errors+=custom.classify(f).path()!="Passage.NarrowConnector";
    f.N=0;errors+=custom.classify(f).path()!="Room";
    f.N=2;f.A=10;errors+=custom.classify(f).path()!="Passage";
    std::filesystem::remove(rules);
    return errors?1:0;
}
