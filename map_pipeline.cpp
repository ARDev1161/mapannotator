#include "map_pipeline.hpp"
#include "unknown_preview.hpp"
#include "visualization.hpp"

namespace map_pipeline {

void renderAnnotatedOverlay(const std::vector<ZoneMask>& zones,
                            const mapping::ZoneGraph& graph, const MapInfo& map,
                            const cv::Mat& baseImage, const cv::Mat1b& unknown,
                            double angle, const Segmentation::CropInfo& crop,
                            cv::Mat& out)
{
    renderZonesOverlayInto(zones, baseImage, crop, out, 0.65);
    mapping::drawZoneGraphOnMap(graph, out, map);
    unknown_preview::restore(out, unknown, angle,
                             {crop.left, crop.top, out.cols, out.rows});
}

} // namespace map_pipeline
