#ifndef MAP_PROCESSING_HPP
#define MAP_PROCESSING_HPP

#include <opencv2/opencv.hpp>
#include <vector>
#include <unordered_map>

#include "config.hpp"
#include "portal_clearance.hpp"
#include "mapgraph/zonegraph.hpp"
#include "segmentation/labelmapping.hpp"
#include "segmentation/segmentation.hpp"

/**
 * @brief Найти прямые стены и продлить их до ближайшей стены или границы карты.
 * @param wallFreeMap Бинарная карта (0 = стена, 255 = свободно).
 * @return Копия карты с дорисованными продолжениями стен (0 там, где стена).
 */
cv::Mat1b extendWallsUntilHit(const cv::Mat1b &wallFreeMap);

// One contiguous interface between two zones, in map coordinates.
struct ZonePortal {
    int a, b;
    double width_m;
    std::vector<cv::Point2d> chain;
};

/**
 * @brief Tunables for the Gaussian threshold segmentation pipeline.
 */
struct SegmentationParams
{
    int maxIter = 40;             ///< Maximum number of iterations for the Gaussian loop.
    double sigmaStep = 0.25;      ///< Sigma increment for each iteration.
    double threshold = 0.5;       ///< Threshold used after Gaussian blur (0..1 scale).
    double seedClearancePx = 0.0; ///< minimal distance from seeds to obstacles (pixels)
};

/** Shared CLI/ROS seed generation. Morphology affects seeds, not zone coverage. */
LabelsInfo computePipelineSeeds(const cv::Mat1b &rank, const DilateConfig &config,
                                const SegmentationParams &params);

/**
 * @brief Segment free space into zones using Gaussian thresholding or downsampled seeds.
 *
 * @param srcBinary  Binary free-space map (0=wall, 1=free).
 * @param labels     Centroid map describing seed labels and positions.
 * @param params     Segmentation parameters.
 * @return           Vector of ZoneMask objects describing each segmented zone.
 */
std::vector<ZoneMask> segmentByGaussianThreshold(const cv::Mat1b &srcBinary,
                                                 LabelsInfo &labels,
                                                 const SegmentationParams &params);

/**
 * @brief Build a ZoneGraph from segmented zones and their label raster.
 *
 * @param graphOut   Resulting graph.
 * @param zones      Zone masks (consumed by value).
 * @param zonesMat   Label image matching the zones.
 * @param mapParams  Map metadata describing resolution/origin.
 * @param centroids  Centroid locations in pixel coordinates.
 */
void buildGraph(mapping::ZoneGraph &graphOut,
                std::vector<ZoneMask> zones,
                cv::Mat1i zonesMat,
                const MapInfo & mapParams,
                std::unordered_map<int, cv::Point> centroids);

void buildGraph(mapping::ZoneGraph &graphOut,
                std::vector<ZoneMask> zones, cv::Mat1i zonesMat,
                const MapInfo &mapParams, std::unordered_map<int, cv::Point> centroids,
                const PortalClearance *clearance, std::vector<ZonePortal> *portals = nullptr);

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

#endif // MAP_PROCESSING_HPP
