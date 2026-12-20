#include "../tracking/geometry.hpp"
#include "../tracking/enclosures.hpp"
#include "../tracking/snapshot.hpp"
#include "../pddl/pddlgenerator.h"
#include <filesystem>
#include <fstream>
#include <stdexcept>

#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)

static int process(tracking::Tracker& tracker, int label, int margin) {
    MapInfo map{0.05, -margin*0.05, 0, 0, 60, 60+margin};
    cv::Mat1b mask = cv::Mat1b::zeros(map.height, map.width);
    mask(cv::Rect(10+margin,10,40,40)).setTo(255);
    std::vector<ZoneMask> zones{{label,mask}};
    LabelsInfo labels;
    labels.centroids[label] = {30+margin,30};
    labels.centroidLabels = cv::Mat1i::zeros(mask.size());
    tracking::relabel(tracker,map,mask,zones,labels);
    int id = zones.front().label;
    CHECK(labels.centroidLabels(30,30+margin) == id);
    CHECK(labels.centroids.count(id) == 1);
    const auto& shape = tracker.tracks.at(id).shape;
    CHECK(shape.peaks.size() == 1);
    CHECK(std::abs(shape.peaks[0].radius - 1.0) < 0.001);
    return id;
}

int main() {
    MapInfo map{0.05,-3,1,0.25,40,80};
    const auto expected = pixelToWorld({50,20},map);
    tracking::compensateAlignment(map,90);
    CHECK(cv::norm(pixelToWorld({40,10},map)-expected) < 1e-8);

    tracking::Snapshot first{"site-a","tracking-test.json",{}};
    const int id = process(first.tracker,17,0);
    first.tracker.tracks.at(id).name = "Кухня";
    first.tracker.tracks.at(id).manualType = "Room.Kitchenette";
    auto base = first.tracker.tracks.at(id).shape;
    auto moved = base;
    moved.cells.erase(moved.cells.begin());
    CHECK(first.tracker.update({{100,moved}}).at(100) == id);
    first.save();
    tracking::Snapshot restored{"site-a",first.path,{}};
    restored.load();
    CHECK(restored.tracker.tracks.at(id).history.at(0) == base.cells);
    CHECK(process(restored.tracker,90,25) == id);
    CHECK(restored.tracker.tracks.at(id).name == "Кухня");
    CHECK(restored.tracker.tracks.at(id).manualType == "Room.Kitchenette");
    restored.mapId = "other";
    bool rejected = false;
    try { restored.load(); } catch (const std::exception&) { rejected = true; }
    CHECK(rejected);
    std::ofstream(first.path) << "{";
    restored.mapId = first.mapId;
    rejected = false;
    try { restored.load(); } catch (const std::exception&) { rejected = true; }
    CHECK(rejected);
    std::filesystem::remove(first.path);

    cv::Mat1b raw(40,80,uchar(0)), unknown(40,80,uchar(0));
    raw(cv::Rect(3,3,30,30)).setTo(255);
    raw(cv::Rect(43,3,30,30)).setTo(255);
    raw(13,13)=0;
    cv::Mat rank;
    LabelsInfo points;
    std::vector<ZoneMask> zones;
    unknown(2,4)=255;
    CHECK(!tracking::recoverEnclosures(raw,unknown,0.05,1,0,0,rank,points,zones));
    CHECK(zones.empty());
    unknown(2,4)=0;
    CHECK(!tracking::recoverEnclosures(raw,unknown,0.05,1,20,0,rank,points,zones));
    CHECK(tracking::recoverEnclosures(raw,unknown,0.05,1,0,0,rank,points,zones));
    CHECK(zones.size()==2 && cv::countNonZero(rank)==1799);
    CHECK(!rank.at<uchar>(13,13));

    mapping::ZoneGraph graph;
    auto n = graph.addNode(12,ZoneType{},4,8,{0,0},{});
    graph.addNode(17,ZoneType{},4,8,{1,0},{});
    graph.connectZones(12,17,1.0);
    PDDLGenerator gen(graph,true);
    CHECK(gen.zoneLabel(n) == "zone_12");
    TypeInfo room{2,"Room","Room","Room",{}};
    n->setType(ZoneType{&room});
    CHECK(gen.zoneLabel(n) == "zone_12");
    CHECK(PDDLGenerator(graph).zoneLabel(n) == "room_12");
    const auto init = gen.init("zone_12");
    CHECK(init.find("(connected zone_12 zone_17)") != std::string::npos);
    CHECK(init.find("(connected zone_17 zone_12)") != std::string::npos);
}
