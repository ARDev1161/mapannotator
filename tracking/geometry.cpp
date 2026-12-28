#include "geometry.hpp"
#include <tuple>

namespace tracking {
void compensateAlignment(MapInfo& map, double degrees) {
    // Invert rotateImage around the same pixel centre, before cropping.
    const cv::Point2d centre(map.width * 0.5, map.height * 0.5);
    const auto fixed = pixelToWorld(centre, map);
    map.theta -= degrees * CV_PI / 180.0;
    const auto delta = fixed - pixelToWorld(centre, map);
    map.originX += delta.x;
    map.originY += delta.y;
}

void relabel(Tracker& tracker, const MapInfo& map, const cv::Mat1b& freeSpace,
             std::vector<ZoneMask>& zones, LabelsInfo& labels) {
    if (zones.empty() || !(map.resolution > 0) || !std::isfinite(map.resolution) ||
        !std::isfinite(map.theta) || !std::isfinite(map.originX) || !std::isfinite(map.originY))
        throw std::runtime_error("cannot track empty zones or invalid resolution");
    // Segmentation replaces seed coordinates with final centroids. Detect
    // maxima on the original free space, without artificial zone boundaries.
    cv::Mat1f distance, maxima;
    cv::Mat1b padded;
    cv::copyMakeBorder(freeSpace,padded,1,1,1,1,cv::BORDER_CONSTANT,cv::Scalar(0));
    cv::distanceTransform(padded,distance,cv::DIST_L2,5);
    distance = distance(cv::Rect(1,1,freeSpace.cols,freeSpace.rows));
    cv::dilate(distance,maxima,cv::Mat(),cv::Point(-1,-1),2);
    std::map<int,Shape> observations;
    for (const auto& z : zones) {
        auto& shape = observations[z.label];
        std::vector<Peak> candidates;
        for (const auto &run : z.runs())
          for (int x = run.x0; x < run.x1; ++x) {
            const cv::Point pt(x, run.y);
            const auto world = pixelToWorld(pt,map);
            if (!(std::abs(world.x) < 3e8 && std::abs(world.y) < 3e8))
                throw std::runtime_error("zone coordinate outside grid range");
            shape.cells.emplace(static_cast<int>(std::floor(world.x/cellSize)),
                                static_cast<int>(std::floor(world.y/cellSize)));
            const double r = distance(pt)*map.resolution;
            if (r >= 0.2 && distance(pt) == maxima(pt))
                candidates.push_back({world.x,world.y,r});
        }
        std::sort(candidates.begin(), candidates.end(), [](Peak a, Peak b) {
            return std::tie(a.radius,a.x,a.y) > std::tie(b.radius,b.x,b.y);
        });
        for (auto p : candidates) {
            if (std::none_of(shape.peaks.begin(), shape.peaks.end(), [&](Peak q) {
                    return std::hypot(p.x-q.x,p.y-q.y) < std::max(0.5,q.radius*0.7);
                })) shape.peaks.push_back(p);
            if (shape.peaks.size() == 24) break;
        }
    }
    const auto ids = tracker.update(observations);
    // The raster uses sparse IDs. numLabels remains a count, never an ID bound.
    auto old = std::move(labels.centroids);
    labels.centroids.clear();
    labels.centroidLabels.setTo(0);
    for (auto& z : zones) {
        const auto centre = old.at(z.label);
        z.label = ids.at(z.label);
        labels.centroids.emplace(z.label,centre);
        labels.centroidLabels(centre) = z.label;
    }
}
} // namespace tracking
