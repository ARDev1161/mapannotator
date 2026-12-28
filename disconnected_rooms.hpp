#pragma once

#include "map_processing.hpp"
#include "segmentation/segmentation.hpp"
#include "unknown_preview.hpp"
#include <algorithm>
#include <functional>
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
    double min_area_m2, const SegmentationParams& params, bool pgm_unknown_from_raw = false,
    const std::function<bool(const cv::Rect&)>& unknownFromSource = {})
{
    if (alignment_degrees != 0 || !std::isfinite(resolution) || resolution <= 0 ||
        (!pgm_unknown_from_raw && !unknownFromSource && raw.size() != unknown.size()) || stock_rank.empty() ||
        stock_roi.size() != stock_rank.size() ||
        static_cast<size_t>(cv::countNonZero(stock_rank)) != stock_rank.total())
        return std::nullopt;

    // PGM explicitly encodes unknown cells as 205. Query only the small
    // candidate rectangles/rims, with no full-size mask. ROS callers use
    // their original unknown-cell mask or an immutable source accessor
    // because the binary map loses -1.
    auto hasUnknown = [&](const cv::Rect& roi) {
        if (unknownFromSource) return unknownFromSource(roi);
        if (!pgm_unknown_from_raw) return cv::countNonZero(unknown(roi)) != 0;
        for (int y = roi.y; y < roi.br().y; ++y) {
            const auto* row = raw.ptr<uchar>(y);
            for (int x = roi.x; x < roi.br().x; ++x)
                if (row[x] == unknown_preview::kUnknownGray) return true;
        }
        return false;
    };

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
            hasUnknown(room))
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
            if (hasUnknown(strip) || cv::countNonZero(raw(strip) > 65))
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
    for (const auto& room : rooms) {
        const cv::Rect roi = room - bounds.tl();
        // Each component has already been proven to be a completely observed
        // rectangle with an occupied rim. No segmentation or dilation is needed.
        // This is the same rounded binary-mask centroid as the old one-zone
        // Gaussian recovery, including even dimensions.
        const cv::Point local_center(roi.width / 2, roi.height / 2);
        const int id = static_cast<int>(result.zones.size()) + 1;
        const cv::Point center = local_center + roi.tl();
        result.labels.centroids.emplace(id, center);
        ZoneMask zone(id, bounds.size());
        for (int y = roi.y; y < roi.br().y; ++y)
            zone.append(y, roi.x, roi.br().x);
        zone.finish();
        result.rank(roi).setTo(1);
        result.zones.emplace_back(std::move(zone));
    }
    return result;
}

} // namespace disconnected_rooms
