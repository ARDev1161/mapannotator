#ifndef LABELMAPPING_H
#define LABELMAPPING_H

#include <opencv2/opencv.hpp>
#include <vector>
#include <map>
#include <string>
#include <unordered_map>
#include <utility> // для std::pair
#include "../utils.hpp"

/** Information about detected label centroids. */
struct LabelsInfo {
    cv::Mat1i                          centroidLabels;   ///< 0 = background, >0 = label id at centroid
    std::unordered_map<int, cv::Point> centroids;        ///< label → (x,y)
    int                                numLabels;        ///< number of labels including background
};

/** Binary mask of a single labelled zone. */
struct ZoneMask {
    int      label;   ///< zone id (≥1)
    cv::Mat1b mask;   ///< 255 inside, 0 outside (same size as free map)
};

#endif // LABELMAPPING_H
