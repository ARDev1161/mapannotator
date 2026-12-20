#pragma once
#include <algorithm>
#include <optional>
#include <opencv2/core.hpp>

namespace closed_room_seed {

// Only a complete, observed and walled rectangular room in the unrotated
// source. Never infer a room from a cropped rectangle alone, an unknown
// boundary, or a map with another measured free component.
inline std::optional<cv::Point> candidate(const cv::Mat1b& raw,
                                         const cv::Mat1b& unknown,
                                         const cv::Mat1b& rank,
                                         const cv::Rect& roi,
                                         double alignment_degrees,
                                         double clearance_px)
{
    if (alignment_degrees != 0.0 || raw.size() != unknown.size() ||
        roi.size() != rank.size() || roi.width < 3 || roi.height < 3 ||
        roi.x < 1 || roi.y < 1 || roi.br().x >= raw.cols || roi.br().y >= raw.rows)
        return std::nullopt;

    const cv::Point center(rank.cols / 2, rank.rows / 2);
    const double available = std::min({center.x + .5, center.y + .5,
                                       rank.cols - center.x - .5, rank.rows - center.y - .5});
    if (clearance_px > available || cv::countNonZero(rank) != rank.total())
        return std::nullopt;

    const cv::Mat1b free = raw >= 250;
    if (cv::countNonZero(free) != rank.total() ||
        cv::countNonZero(free(roi)) != rank.total() ||
        cv::countNonZero(unknown(roi)) != 0)
        return std::nullopt;

    const cv::Rect ring[] = {
        {roi.x - 1, roi.y - 1, roi.width + 2, 1},
        {roi.x - 1, roi.br().y, roi.width + 2, 1},
        {roi.x - 1, roi.y, 1, roi.height},
        {roi.br().x, roi.y, 1, roi.height},
    };
    for (const auto& strip : ring) {
        if (cv::countNonZero(unknown(strip)) != 0 ||
            cv::countNonZero(raw(strip) > 65) != 0)
            return std::nullopt;
    }
    return center;
}

} // namespace closed_room_seed
