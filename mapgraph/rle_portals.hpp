#pragma once

#include "observed_free.hpp"
#include "../segmentation/zone_runs.hpp"
#include "../utils.hpp"

namespace mapping::rle_portals {

// One actual shared, observed opening. The width is the largest sampled
// circular diameter for a local crossing, conservatively capped by its
// endpoint span. It is not a guarantee of an entire in-zone navigation route.
struct Portal {
    int a=0,b=0;
    double width_m=0.0;
    std::vector<cv::Point2d> chain_code;
};

std::vector<Portal> measure(const std::vector<ZoneMask>& zones, const MapInfo& map,
                            const ObservedView& observed, double minWidthM);

} // namespace mapping::rle_portals
