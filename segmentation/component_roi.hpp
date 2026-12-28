#pragma once

#include <algorithm>
#include <opencv2/core.hpp>

namespace clearance_growth {

// OpenCV's 8-connected default implementation scans 2x2 blocks. Preserve
// full-image block alignment to keep the same component IDs when processing
// a subimage. The extra pixels are outside the zone and remain zero.
inline cv::Rect alignedComponentRoi(const cv::Rect &bounds, const cv::Size &image) {
    if (bounds.empty()) return {};
    const int left = bounds.x & ~1, top = bounds.y & ~1;
    const int right = std::min(image.width, (bounds.x + bounds.width + 1) & ~1);
    const int bottom = std::min(image.height, (bounds.y + bounds.height + 1) & ~1);
    return cv::Rect(left, top, right - left, bottom - top);
}
} // namespace clearance_growth
