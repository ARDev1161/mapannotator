#ifndef MAP_PROCESSING_HPP
#define MAP_PROCESSING_HPP

#include <opencv2/opencv.hpp>
#include <string>
#include <stdexcept>
#include <vector>
#include "tracking/tracker.hpp"
#include <unordered_map>

#include "mapgraph/zonegraph.hpp"
#include "segmentation/labelmapping.hpp"
#include "segmentation/segmentation.hpp"

/**
 * Legacy wall-completion helper, not used by the active clearance pipeline.
 * @brief Найти прямые стены и продлить их до ближайшей стены или границы карты.
 * @param wallFreeMap Бинарная карта (0 = стена, 255 = свободно).
 * @return Копия карты с дорисованными продолжениями стен (0 там, где стена).
 */
cv::Mat1b extendWallsUntilHit(const cv::Mat1b &wallFreeMap);

/**
 * @brief Parameters for normalized-clearance segmentation.
 */
struct SegmentationParams
{
    double seedClearancePx = 0.0; ///< minimum enclosure-recovery clearance in pixels

    // Clearance method (see segmentByNormalizedClearance).
    double resolution = 0.05;        ///< metres per pixel of the map being segmented
    double clearanceCutRatio = 0.6;  ///< a pixel belongs to a zone core when its clearance
                                     ///< is above this fraction of the local maximum
    double clearanceWindowM = 1.5;   ///< radius (through free space) of that local maximum
    double minCoreAreaM2 = 0.4;      ///< smaller cores are ignored
    double minZoneAreaM2 = 1.0;      ///< smaller zones are merged into a neighbour
    // Second pass: a big zone is segmented again inside itself with a larger
    // window, so a hall splits at its own narrowings (relative to the hall, not
    // to the corridors already cut off). 0 disables it.
    double splitMinAreaM2 = 30.0;    ///< only zones at least this big are split again
    double splitWindowM = 3.5;       ///< window radius for the second pass
    double splitMinPartM2 = 10.0;    ///< a split is kept only if every part is this big
};

/// Reject removed or misspelled method names rather than silently changing algorithms.
inline void validateSegmentationMethod(const std::string &name)
{
    if (name != "clearance")
        throw std::invalid_argument("Unsupported segmentation method '" + name +
            "'. Use clearance; Gaussian is archived in archive/gaussian-legacy.");
}

/**
 * @brief Segment free space by normalized clearance.
 *
 * d = distance to the nearest wall, W = the largest d reachable within
 * clearanceWindowM through free space, n = d / W. Along a corridor or inside a
 * room n stays near 1; at a doorway or where a corridor opens into a room the
 * clearance drops relative to its surroundings, so n drops. Pixels with
 * n > clearanceCutRatio form zone cores. The rest of the free space is flooded
 * from the cores in order of decreasing path bottleneck clearance, breaking ties
 * by distance since the last decrease. This discourages thin protrusions and
 * keeps competing fronts near the passage rather than just beyond it. No manual
 * seeds or extra map pass are needed. The later intra-zone split is unchanged.
 *
 * @param srcBinary Binary free-space map (0 = wall, >0 = free).
 * @param labels    Output: one centroid per zone, inside the zone.
 */
std::vector<ZoneMask> segmentByNormalizedClearance(const cv::Mat1b &srcBinary,
                                                   LabelsInfo &labels,
                                                   const SegmentationParams &params);
// Ownership-taking variant: the dense rank can be released after EDT and
// packing when callers have no remaining raster consumers.
std::vector<ZoneMask> segmentByNormalizedClearancePacked(cv::Mat1b owned,
                                                         LabelsInfo &labels,
                                                         const SegmentationParams &params);

namespace mapping { class ObservedView; }

/**
 * @brief Build a ZoneGraph from segmented zones and their label raster.
 *
 * @param graphOut   Resulting graph.
 * @param zones      Zone masks (read-only).
 * @param mapParams  Map metadata describing resolution/origin.
 * @param centroids  Centroid locations in pixel coordinates.
 * @param graphFiles Write standalone DOT/PNG diagnostics (not the ROS overlay).
 */
void buildGraph(mapping::ZoneGraph &graphOut,
                const std::vector<ZoneMask> &zones,
                const MapInfo & mapParams,
                const std::unordered_map<int, cv::Point> &centroids,
                const mapping::ObservedView& observed, double minPassageWidthM,
                tracking::Tracker* tracker = nullptr, bool graphFiles = false);

/**
 * @brief Tint zones over the cropped base image for visualization.
 *
 * @param zones      Zone masks to draw.
 * @param baseImage  Source image matching the crop coordinates.
 * @param cropInfo   Crop offsets produced by denoising.
 * @param alpha      Blend factor (0..1) for zone tint.
 * @return           BGR image of size cropInfo ROI with zone overlay applied.
 */
cv::Mat renderZonesOverlay(const std::vector<ZoneMask> &zones,
                           const cv::Mat &baseImage,
                           const Segmentation::CropInfo &cropInfo,
                           double alpha = 0.65);

/** Write an exact BGR overlay into an existing caller-owned buffer when its size/type match. */
void renderZonesOverlayInto(const std::vector<ZoneMask> &zones,
                           const cv::Mat &baseImage,
                           const Segmentation::CropInfo &cropInfo,
                           cv::Mat &out, double alpha = 0.65);

#endif // MAP_PROCESSING_HPP
