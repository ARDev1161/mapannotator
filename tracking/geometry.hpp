#pragma once
#include "tracker.hpp"
#include "../segmentation/labelmapping.hpp"

namespace tracking {
void compensateAlignment(MapInfo& map, double degrees);
void relabel(Tracker& tracker, const MapInfo& map, const cv::Mat1b& freeSpace,
             std::vector<ZoneMask>& zones, LabelsInfo& labels);
} // namespace tracking
