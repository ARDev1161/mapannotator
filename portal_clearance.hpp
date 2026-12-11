#pragma once

#include <cmath>
#include <opencv2/imgproc.hpp>
#include "utils.hpp"

/** Optional local passage gate; original grayscale 254/255 is known free. */
struct PortalClearance {
    PortalClearance(const cv::Mat1b &original, const MapInfo &metadata, double radiusMeters);
    bool permitsFace(const cv::Point2d &worldMidpoint) const;
private:
    cv::Mat1f distance_;
    MapInfo originalMetadata_;
    double requiredPx_;
};

inline PortalClearance::PortalClearance(const cv::Mat1b &original, const MapInfo &metadata,
                                 double radiusMeters) : originalMetadata_(metadata) {
  CV_Assert(!original.empty() && original.cols == metadata.width &&
            original.rows == metadata.height && std::isfinite(metadata.resolution) &&
            metadata.resolution > 0 && std::isfinite(radiusMeters) && radiusMeters > 0);
  requiredPx_ = radiusMeters / metadata.resolution + std::sqrt(0.5) + 0.5 + 1e-5;
  const cv::Mat1b knownFree = original >= 254;
  cv::Mat1b padded;
  cv::copyMakeBorder(knownFree, padded, 1,1,1,1,cv::BORDER_CONSTANT,0);
  cv::distanceTransform(padded,distance_,cv::DIST_L2,cv::DIST_MASK_PRECISE);
}

inline bool PortalClearance::permitsFace(const cv::Point2d &worldMidpoint) const {
  const auto &m = originalMetadata_;
  const double dx = worldMidpoint.x - m.originX, dy = worldMidpoint.y - m.originY;
  const double c = std::cos(m.theta), s = std::sin(m.theta);
  // Same pixel-centre convention as worldToPixel, plus the padded border.
  const double x = (c*dx + s*dy)/m.resolution + 0.5;
  const double y = m.height - (-s*dx + c*dy)/m.resolution + 0.5;
  if (!(x >= 0 && y >= 0 && x < distance_.cols - 1 && y < distance_.rows - 1))
    return false;
  const int ix = static_cast<int>(std::floor(x)), iy = static_cast<int>(std::floor(y));
  // Distance to occupied cell centres is 1-Lipschitz. Subtract the
  // centre-to-query distance, the cell circumradius and half a face step:
  // the entire segment between the two neighbouring centres then fits.
  for (int j = iy; j <= iy + 1; ++j)
    for (int i = ix; i <= ix + 1; ++i)
      if (distance_(j, i) - std::hypot(x-i, y-j) >= requiredPx_)
        return true;
  return false;
}
