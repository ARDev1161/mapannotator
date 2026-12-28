#include "disconnected_rooms.hpp"
#include <iostream>
#include <stdexcept>

int main() {
    cv::Mat1b raw(64, 96, uchar(0)), unknown(raw.size(), uchar(0));
    const cv::Rect a(8, 12, 20, 21), b(53, 13, 19, 20);
    raw(a).setTo(254);
    raw(b).setTo(254);
    const cv::Mat1b rank(a.size(), uchar(1));
    SegmentationParams params;
    auto recover = [&](double alignment = 0.0) {
        return disconnected_rooms::recover(raw, unknown, rank, a, alignment, .05, .5, params);
    };
    auto pgm_recover = [&]() {
        return disconnected_rooms::recover(raw, cv::Mat1b{}, rank, a, 0., .05, .5, params, true);
    };
    const auto pgm_result = pgm_recover();
    CV_Assert(pgm_result && pgm_result->zones.size() == 2);
    auto source_recover = [&]() {
        return disconnected_rooms::recover(raw, cv::Mat1b{}, rank, a, 0., .05, .5, params, false,
            [&](const cv::Rect& roi){return cv::countNonZero(unknown(roi)) != 0;});
    };
    const auto result = recover();
    const auto source_result = source_recover();
    CV_Assert(source_result && source_result->zones.size() == result->zones.size());
    CV_Assert(source_result->labels.centroids == result->labels.centroids);
    CV_Assert(cv::countNonZero(source_result->rank != result->rank)==0);
    CV_Assert(result && result->zones.size() == 2);
    CV_Assert(result->labels.centroids.at(1) == cv::Point(a.width/2, a.height/2));
    CV_Assert(result->labels.centroids.at(2) == b.tl() - a.tl() + cv::Point(b.width/2, b.height/2));
    CV_Assert(result->zones[0].area() == a.area());
    CV_Assert(result->zones[1].area() == b.area());
    CV_Assert(cv::countNonZero(result->zones[0].raster(cv::Rect(0,0,result->rank.cols,result->rank.rows)) & result->zones[1].raster(cv::Rect(0,0,result->rank.cols,result->rank.rows))) == 0);
    CV_Assert(!recover(1.0));
    unknown(a.y-1, a.x+3) = 255;
    CV_Assert(!recover());
    CV_Assert(!source_recover());
    unknown(a.y-1, a.x+3) = 0;
    raw(a.y-1, a.x+3) = 205;
    CV_Assert(!pgm_recover());
    raw(a.y-1, a.x+3) = 0;
    params.seedClearancePx = 20;
    CV_Assert(!recover());
    params.seedClearancePx = 0;
    raw(b.y + 3, b.x + 3) = 0;
    CV_Assert(!recover());

    validateSegmentationMethod("clearance");
    for (const char *unsupported : {"gaussian", "typo"}) {
        bool rejected = false;
        try { validateSegmentationMethod(unsupported); }
        catch (const std::invalid_argument &) { rejected = true; }
        CV_Assert(rejected);
    }
    std::cout << "Observed disconnected rooms and retired mode validation passed\n";
}
