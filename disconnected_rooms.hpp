#pragma once

#include "map_processing.hpp"
#include "segmentation/segmentation.hpp"
#include <algorithm>
#include <cmath>
#include <optional>

namespace disconnected_rooms {

struct Recovery {
    cv::Mat1b rank;
    Segmentation::CropInfo crop;
    LabelsInfo labels;
    std::vector<ZoneMask> zones;
};

// Recover only a map of independently observed, rectangular enclosures that
// the primary path could not seed. In particular, unknown pixels are never
// evidence of a wall, and no existing segmentation is replaced.
inline std::optional<Recovery> recover(
    const cv::Mat1b& raw, const cv::Mat1b& unknown, const cv::Mat1b& stock_rank,
    const cv::Rect& stock_roi, double alignment_degrees, double resolution,
    double min_area_m2, const SegmentationParams& params)
{
    if (alignment_degrees != 0 || !std::isfinite(resolution) || resolution <= 0 ||
        raw.size() != unknown.size() || stock_rank.empty() ||
        stock_roi.size() != stock_rank.size() ||
        static_cast<size_t>(cv::countNonZero(stock_rank)) != stock_rank.total())
        return std::nullopt;

    // Avoid a component-label raster on maps with no measured free cell
    // outside the existing crop. The overhead on the normal path stays bounded.
    const cv::Mat1b observed_free = raw >= 250;
    if (static_cast<size_t>(cv::countNonZero(observed_free)) <= stock_rank.total())
        return std::nullopt;

    cv::Mat components, stats, centers;
    const int count = cv::connectedComponentsWithStats(observed_free, components,
                                                       stats, centers, 8);
    if (count < 3 || count > 9)
        return std::nullopt;
    std::vector<cv::Rect> rooms;
    cv::Rect bounds;
    bool retained_stock = false;
    int area_sum = 0;
    for (int i = 1; i < count; ++i) {
        const int* s = stats.ptr<int>(i);
        const cv::Rect room(s[cv::CC_STAT_LEFT], s[cv::CC_STAT_TOP],
                            s[cv::CC_STAT_WIDTH], s[cv::CC_STAT_HEIGHT]);
        if (room.width < 3 || room.height < 3 ||
            room.x < 1 || room.y < 1 || room.br().x >= raw.cols || room.br().y >= raw.rows ||
            s[cv::CC_STAT_AREA] != room.area() ||
            room.area() * resolution * resolution < min_area_m2 ||
            params.seedClearancePx > (std::min(room.width, room.height) - 1) / 2.0 ||
            cv::countNonZero(unknown(room)) != 0)
            return std::nullopt;
        if (room == stock_roi)
            retained_stock = true;
        else if (!(room & stock_roi).empty())
            return std::nullopt;

        const cv::Rect rim[] = {
            {room.x - 1, room.y - 1, room.width + 2, 1},
            {room.x - 1, room.br().y, room.width + 2, 1},
            {room.x - 1, room.y, 1, room.height},
            {room.br().x, room.y, 1, room.height},
        };
        for (const auto& strip : rim)
            if (cv::countNonZero(unknown(strip)) || cv::countNonZero(raw(strip) > 65))
                return std::nullopt;

        bounds |= room;
        rooms.push_back(room);
        area_sum += room.area();
    }
    if (!retained_stock || static_cast<double>(bounds.area()) > 4.0 * area_sum)
        return std::nullopt;

    std::sort(rooms.begin(), rooms.end(), [](const cv::Rect& a, const cv::Rect& b) {
        return a.y != b.y ? a.y < b.y : a.x < b.x;
    });
    Recovery result;
    result.rank = cv::Mat1b::zeros(bounds.size());
    result.crop = {bounds.x, bounds.y, raw.cols - bounds.br().x, raw.rows - bounds.br().y};
    result.labels.numLabels = static_cast<int>(rooms.size()) + 1;
    result.labels.centroidLabels = cv::Mat1i::zeros(bounds.size());
    for (const auto& room : rooms) {
        const cv::Rect roi = room - bounds.tl();
        // Run the existing segmenter in the same local frame as a complete
        // one-room crop. Do not let Gaussian growth bridge independent rooms.
        const cv::Point local_center(roi.width / 2, roi.height / 2);
        const cv::Mat1b local_rank(roi.size(), uchar(1));
        LabelsInfo local;
        local.numLabels = 2;
        local.centroids.emplace(1, local_center);
        local.centroidLabels = cv::Mat1i::zeros(roi.size());
        local.centroidLabels(local_center) = 1;
        const auto local_zones = segmentByGaussianThreshold(local_rank, local, params);
        if (local_zones.size() != 1 ||
            cv::countNonZero(local_zones.front().mask) != roi.area() ||
            local.centroids.size() != 1 || local.centroids.count(1) != 1)
            return std::nullopt;
        const int id = static_cast<int>(result.zones.size()) + 1;
        const cv::Point center = local.centroids.at(1) + roi.tl();
        result.labels.centroids.emplace(id, center);
        result.labels.centroidLabels(center) = id;
        ZoneMask zone;
        zone.label = id;
        zone.mask = cv::Mat1b::zeros(bounds.size());
        local_zones.front().mask.copyTo(zone.mask(roi));
        result.rank(roi).setTo(1);
        result.zones.emplace_back(std::move(zone));
    }
    return result;
}

} // namespace disconnected_rooms
