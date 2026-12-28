#include "../map_pipeline.hpp"

int main() {
    cv::Mat1b raw(40, 60, uchar(0));
    raw(cv::Rect(5, 6, 40, 25)).setTo(255);
    AlignmentConfig align;
    align.enable = false;
    cv::Mat aligned;
    CV_Assert(map_pipeline::alignInput(raw, align, aligned) == 0.0);
    CV_Assert(aligned.data == raw.data);

    MapInfo source{0.05, 1.0, 2.0, 0.2, raw.rows, raw.cols};
    Segmentation::CropInfo crop{5, 6, 15, 9};
    const cv::Size size(40, 25);
    cv::Mat rank = raw(cv::Rect(5, 6, 40, 25));
    LabelsInfo labels;
    std::vector<ZoneMask> zones;
    int unknownCalls = 0;
    auto unknown = [&]() {
        ++unknownCalls;
        return cv::Mat1b(raw.size(), uchar(0));
    };
    const auto result = map_pipeline::finalizeZoneGeometry(
        source, 0., size, crop, raw, unknown, rank, labels, zones,
        false, 1.0, 0.0, 0, true);
    const auto expected = map_geometry::alignedCrop(source, 0., {5, 6, 40, 25});
    CV_Assert(unknownCalls == 0);
    CV_Assert(result.width == expected.width && result.height == expected.height);
    CV_Assert(result.originX == expected.originX && result.originY == expected.originY);
    CV_Assert(result.theta == expected.theta && result.resolution == expected.resolution);
    CV_Assert(source.width == raw.cols && source.height == raw.rows);
    CV_Assert(crop.left == 5 && crop.top == 6);
    return 0;
}
