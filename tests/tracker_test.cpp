#include "../tracking/tracker.hpp"
#include <iostream>
#include <stdexcept>
using namespace tracking;

#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)

Shape room(int x, int width) {
    Shape s;
    for (int i = x; i < x + width; ++i)
        for (int y = 0; y < 8; ++y) s.cells.emplace(i,y);
    s.peaks.push_back({(x+width*0.5)*cellSize,0.6,0.6});
    return s;
}

int main() {
    Tracker tr;
    auto left = room(0,12), right = room(12,8);
    auto ids = tr.update({{9,left},{70,right}});
    int a = ids.at(9), b = ids.at(70);
    CHECK(a != b);
    tr.tracks.at(b).name = "Kitchen";
    ids = tr.update({{11,room(12,9)},{20,room(1,11)}});
    CHECK(ids.at(11) == b && ids.at(20) == a);
    Shape both = room(0,20);
    both.peaks = {left.peaks.front(), right.peaks.front()};
    for (int i = 0; i < 5; ++i) {
        ids = tr.update({{33,both}});
        CHECK(ids.at(33) == a);
        CHECK(tr.tracks.at(b).mergedInto == a);
        CHECK(tr.tracks.at(a).composite);
    }
    ids = tr.update({{2,right},{5,left}});
    CHECK(ids.at(2) == b && ids.at(5) == a);
    CHECK(tr.tracks.at(b).name == "Kitchen");
    tr.update({{1,left}});
    CHECK(tr.tracks.at(b).state == "missing");
    ids = tr.update({{1,right},{2,room(40,8)}});
    CHECK(ids.at(1) == b && ids.at(2) > std::max(a,b));
    auto& t = tr.tracks.at(b);
    CHECK(t.observeType("Room") == "Room");
    CHECK(t.observeType("Passage") == "Room");
    CHECK(t.observeType("Unknown") == "Room");
    CHECK(t.observeType("Passage") == "Room");
    CHECK(t.observeType("Passage") == "Room");
    CHECK(t.observeType("Passage") == "Passage");

    Tracker split;
    const auto old = split.update({{10,both}}).at(10);
    ids = split.update({{1,right},{2,left}});
    CHECK(ids.at(2) == old && ids.at(1) != old);
    // After incremental drift the last observation no longer intersects
    // the original room. The first footprint must survive eviction.
    Tracker drift;
    const int initial = drift.update({{11,room(-10,10)}}).at(11);
    drift.tracks.at(initial).name = "lab";
    for (int i=1; i<=8; ++i)
        CHECK(drift.update({{12,room(-10+2*i,10)}}).at(12) == initial);
    CHECK(drift.tracks.at(initial).history.size() == 3);
    CHECK(drift.update({{34,room(-10,10)}}).at(34) == initial);
    CHECK(drift.tracks.at(initial).name == "lab");
    CHECK(drift.update({{45,room(100,10)}}).at(45) != initial);

    Tracker corridor;
    left.peaks.clear();
    corridor.update({{42,left}});
    CHECK(corridor.update({{23,left}}).at(23) == 1);
    std::cout << "Zone identity tests passed\n";
}
