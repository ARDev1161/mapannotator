#pragma once

#include "../segmentation/zone_runs.hpp"
#include "../utils.hpp"

namespace mapping::rle_zone_geometry {

// Geometry of the final segmented label (not an inflated navigation mask).
// Metric rings follow exact cell edges, including holes and disconnected
// islands. Exterior rings are clockwise in world coordinates.
struct Geometry {
    double area_m2 = 0.0;
    double perimeter_m = 0.0;
    double aspect_ratio = 1.0;
    double length_m = 0.0, width_m = 0.0;
    cv::Point2d major_axis{1.,0.}; // unit vector in world coordinates
    cv::Point2d min{};
    cv::Point2d max{};
    std::vector<std::vector<cv::Point2d>> rings;
};

Geometry measure(const ZoneMask& zone, const MapInfo& map);

} // namespace mapping::rle_zone_geometry
