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
    std::unordered_map<int, cv::Point> centroids;        ///< label → (x,y)
    int                                numLabels;        ///< number of labels including background
};

#include "zone_runs.hpp"

#endif // LABELMAPPING_H
