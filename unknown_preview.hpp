#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace unknown_preview {

inline constexpr unsigned char kUnknownGray = 205;

// The standard map-saver PGM sentinel, not a threshold on shades of gray.
inline cv::Mat1b pgmMask(const cv::Mat1b& input)
{
    cv::Mat1b result;
    cv::compare(input, kUnknownGray, result, cv::CMP_EQ);
    return result;
}

// Render-only. Raw observations determine where paint is permitted; neither
// this mask nor its neutral color is fed back to segmentation or the graph.
inline void restore(cv::Mat& canvas, const cv::Mat1b& raw_unknown,
                    double alignment_degrees, const cv::Rect& crop)
{
    CV_Assert(canvas.type() == CV_8UC3 && canvas.size() == crop.size());
    cv::Mat1b aligned;
    if (alignment_degrees == 0.0) {
        aligned = raw_unknown;
    } else {
        const auto rotation = cv::getRotationMatrix2D(
            cv::Point2f(raw_unknown.cols / 2.0F, raw_unknown.rows / 2.0F),
            alignment_degrees, 1.0);
        cv::warpAffine(raw_unknown, aligned, rotation, raw_unknown.size(),
                       cv::INTER_NEAREST, cv::BORDER_CONSTANT, 255);
    }
    canvas.setTo(cv::Scalar::all(kUnknownGray), aligned(crop));
}

} // namespace unknown_preview
