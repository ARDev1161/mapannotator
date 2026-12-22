#pragma once
#include "tracker.hpp"

namespace tracking {
struct Snapshot {
    std::string mapId, path;
    Tracker tracker;
    void load();
    void save() const;
};
} // namespace tracking
