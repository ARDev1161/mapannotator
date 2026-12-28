#pragma once

#include "config.hpp"
#include "map_geometry.hpp"
#include "map_processing.hpp"
#include "preparing/mappreprocessing.hpp"
#include "tracking/enclosures.hpp"
#include "tracking/geometry.hpp"

namespace map_pipeline {

// Both front ends align the observed raster and retain a read-only alias
// when alignment is disabled. Their input decoding and ownership stay local.
inline double alignInput(const cv::Mat& raw, const AlignmentConfig& config, cv::Mat& aligned)
{
    const double angle = MapPreprocessing::mapAlign(raw, aligned, config);
    if (aligned.empty()) aligned = raw;
    return angle;
}

// Transform metadata into the cropped frame, optionally recover tracked
// enclosures in the original frame, before assigning persistent IDs. The front end
// provides its own unknown-cell convention and historical tracking erosion.
// Ask for the unknown mask lazily, exactly when recovery can use it.
template<class UnknownProvider>
MapInfo finalizeZoneGeometry(const MapInfo& source, double angle, cv::Size workSize,
                             Segmentation::CropInfo& crop, const cv::Mat& raw,
                             UnknownProvider&& unknown, cv::Mat& trackingRank,
                             LabelsInfo& labels, std::vector<ZoneMask>& zones,
                             bool trackingEnabled, double minArea,
                             double seedClearance, int erosion, bool allowRecovery)
{
    MapInfo map = map_geometry::alignedCrop(source, angle,
        {crop.left, crop.top, workSize.width, workSize.height});
    if (trackingEnabled && angle == 0.0 && allowRecovery &&
        tracking::recoverEnclosures(raw, unknown(), map.resolution, minArea,
                                    seedClearance, erosion, trackingRank, labels, zones)) {
        crop = {};
        map = source;
    }
    return map;
}

// Common visualization; the caller controls destination storage and whether
// a preview is needed, including the ROS message-owned preallocated buffer.
void renderAnnotatedOverlay(const std::vector<ZoneMask>& zones,
                            const mapping::ZoneGraph& graph, const MapInfo& map,
                            const cv::Mat& baseImage, const cv::Mat1b& unknown,
                            double angle, const Segmentation::CropInfo& crop,
                            cv::Mat& out);

} // namespace map_pipeline
