#pragma once

#include "../map_processing.hpp"
#include "../pddl/pddlgenerator.h"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace mapping::agent_zones {

struct AgentPassageInfo {
    std::uint32_t to_id{0};
    double width_m{0.0};
    std::vector<cv::Point2d> chain_code;
};

struct AgentZoneInfo {
    std::uint32_t id{0};
    std::uint32_t type_id{0};
    std::string name;
    std::string type;
    cv::Point2d centroid;
    std::array<std::uint8_t,3> color{{0,0,0}};
    // Legacy display contour preserved for current clients.
    std::vector<cv::Point2d> chain_code;
    // Exact world-space cell-edge rings (holes and islands).
    std::vector<std::vector<cv::Point2d>> contours;
    double area_m2{0.0};
    double perimeter_m{0.0};
    std::vector<AgentPassageInfo> passages;
};

std::string serializeAgentZones(const std::vector<AgentZoneInfo>& zones);
std::vector<AgentZoneInfo> buildAgentZones(const std::vector<ZoneMask>& zones,
    const mapping::ZoneGraph& graph, const PDDLGenerator& gen,
    const MapInfo& mapInfo, int chain_method);

} // namespace mapping::agent_zones
