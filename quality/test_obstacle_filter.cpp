#include "../preparing/mappreprocessing.hpp"
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <stdexcept>

static void expectPixels(const cv::Mat& rank, const cv::Rect& full,
                         const Segmentation::CropInfo& crop, bool occupied,
                         const char* name) {
    const cv::Rect roi(full.x - crop.left, full.y - crop.top, full.width, full.height);
    const int count = cv::countNonZero(rank(roi));
    if (count != (occupied ? 0 : roi.area()))
        throw std::runtime_error(std::string(name) + ": unexpected occupancy");
}

int main() {
    cv::setNumThreads(1);
    // 5 cm/cell. The free-space crop removes the outer part of a connected
    // wall; its remaining area is below 1 m². Detached thin walls and a
    // compact obstacle have comparable sub-threshold areas.
    cv::Mat1b raw(180, 240, uchar(0));
    raw(cv::Rect(20, 20, 200, 140)).setTo(255);
    const cv::Rect attached(55, 20, 3, 36);
    const cv::Rect straight(105, 45, 40, 4);
    const cv::Rect bentHorizontal(160, 82, 32, 4);
    const cv::Rect bentVertical(160, 82, 4, 32);
    const cv::Rect compact(82, 105, 13, 13);
    const cv::Rect large(105, 105, 25, 24);
    for (auto r : {attached, straight, bentHorizontal, bentVertical, compact, large})
        raw(r).setTo(0);
    const auto original = raw.clone();
    DenoiseConfig config;
    auto [rank, crop] = MapPreprocessing::generateDenoisedAlone(raw, config, .05);
    CV_Assert(cv::norm(raw, original, cv::NORM_INF) == 0);
    expectPixels(rank, attached, crop, true, "crop-connected wall");
    expectPixels(rank, straight, crop, true, "detached straight thin wall");
    expectPixels(rank, bentHorizontal, crop, true, "detached bent wall horizontal");
    expectPixels(rank, bentVertical, crop, true, "detached bent wall vertical");
    expectPixels(rank, compact, crop, false, "compact sub-area obstacle");
    expectPixels(rank, large, crop, true, "large obstacle");
    // Zero threshold disables removal, including the compact object.
    config.compOutMinAreaM2 = 0;
    auto [unfiltered, fullCrop] = MapPreprocessing::generateDenoisedAlone(raw, config, .05);
    expectPixels(unfiltered, compact, fullCrop, true, "disabled obstacle area filter");
    CV_Assert(cv::norm(raw, original, cv::NORM_INF) == 0);
    std::cout << "Obstacle area and geometry controls passed\n";
}
