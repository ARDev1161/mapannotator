#include "../map_processing.hpp"
#include "zone_overlay.hpp"

#include <cstdint>

static cv::Vec3b labelColor(int label) {
  cv::RNG rng(static_cast<uint64_t>(label) * 9781u + 13579u);
  return cv::Vec3b(rng.uniform(60, 255), rng.uniform(60, 255),
                   rng.uniform(60, 255));
}

void renderZonesOverlayInto(const std::vector<ZoneMask> &zones,
                           const cv::Mat &baseImage,
                           const Segmentation::CropInfo &cropInfo,
                           cv::Mat &out, double alpha) {
  CV_Assert(!baseImage.empty());
  const cv::Rect roi(cropInfo.left, cropInfo.top,
               baseImage.cols - cropInfo.left - cropInfo.right,
               baseImage.rows - cropInfo.top - cropInfo.bottom);
  zone_overlay::render(zones, baseImage, roi, alpha, labelColor, out);
}

cv::Mat renderZonesOverlay(const std::vector<ZoneMask> &zones,
                           const cv::Mat &baseImage,
                           const Segmentation::CropInfo &cropInfo,
                           double alpha) {
  cv::Mat out;
  renderZonesOverlayInto(zones, baseImage, cropInfo, out, alpha);
  return out;
}
