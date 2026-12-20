#pragma once

#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace tracking {
using Cell = std::pair<int, int>;
constexpr double cellSize = 0.15; // metres, part of snapshot format v1
struct Peak { double x, y, radius; };
struct Shape {
    std::set<Cell> cells;
    std::vector<Peak> peaks;
};

struct Track {
    Shape shape;
    // Keep the first observed footprint and two recent distinct alternatives.
    std::vector<std::set<Cell>> history;
    void remember(const Shape& observation);
    std::string state = "active";
    int mergedInto = 0;
    std::string type, pending, manualType, name;
    int votes = 0;
    bool composite = false;

    std::string observeType(const std::string& observation);
};

struct Tracker {
    int next = 1;
    std::map<int, Track> tracks;
    // Input keys are frame-local labels. Output values are persistent IDs.
    std::map<int, int> update(const std::map<int, Shape>& observations);
};
} // namespace tracking
