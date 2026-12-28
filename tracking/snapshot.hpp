#pragma once
#include "tracker.hpp"

namespace tracking {
struct Snapshot {
    std::string mapId, path;
    Tracker tracker;
    bool loadedLegacy = false;
    void load();
    void save() const;
};
} // namespace tracking
