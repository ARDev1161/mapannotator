#pragma once
#include "utils.hpp"

namespace map_geometry {

// OpenCV aligns about the full raster's pixel-space centre, with Y down.
// MapInfo uses a metric, Y-up frame and a bottom-left cell-corner origin.
inline MapInfo alignedCrop(const MapInfo& source, double degrees, const cv::Rect& roi)
{
    CV_Assert(roi.width > 0 && roi.height > 0 && roi.x >= 0 && roi.y >= 0 &&
              roi.x + roi.width <= source.width && roi.y + roi.height <= source.height);
    auto forward = cv::getRotationMatrix2D(
        cv::Point2f(source.width / 2.0F, source.height / 2.0F), degrees, 1.0);
    cv::Matx23d inverse;
    cv::invertAffineTransform(forward, inverse);
    const auto raw_corner = inverse * cv::Vec3d(roi.x - .5, roi.y + roi.height - .5, 1.0);
    const auto world_corner = pixelToWorld({raw_corner[0], raw_corner[1]}, source);
    MapInfo result = source;
    result.originX = world_corner.x;
    result.originY = world_corner.y;
    result.theta = source.theta - degrees * CV_PI / 180.0;
    result.width = roi.width;
    result.height = roi.height;
    return result;
}

} // namespace map_geometry
