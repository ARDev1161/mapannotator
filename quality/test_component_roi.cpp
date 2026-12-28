#include "../segmentation/component_roi.hpp"
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <random>

int main() {
    cv::setNumThreads(1);
    std::mt19937 rng(777);
    int tested = 0;
    for (int i = 0; i < 3000; ++i) {
        const int rows = 10 + rng() % 90, cols = 10 + rng() % 90;
        const int h = 1 + rng() % rows, w = 1 + rng() % cols;
        const int x = rng() % (cols-w+1), y = rng() % (rows-h+1);
        const int probability = 5 + rng() % 81;
        cv::Mat1b mask(rows, cols, uchar(0));
        for (int yy = y; yy < y + h; ++yy)
            for (int xx = x; xx < x + w; ++xx)
                mask(yy, xx) = rng() % 100 < probability ? 255 : 0;
        const cv::Rect bounds = cv::boundingRect(mask);
        if (bounds.empty()) continue;
        const auto roi = clearance_growth::alignedComponentRoi(bounds, mask.size());
        cv::Mat full, fullStats, fullCenters, local, localStats, localCenters;
        const int n = cv::connectedComponentsWithStats(mask, full, fullStats, fullCenters, 8, CV_32S);
        const int m = cv::connectedComponentsWithStats(mask(roi).clone(), local, localStats, localCenters, 8, CV_32S);
        CV_Assert(n == m);
        CV_Assert(cv::norm(full(roi), local, cv::NORM_INF) == 0);
        for (int label = 1; label < n; ++label)
            CV_Assert(fullStats.at<int>(label, cv::CC_STAT_AREA) == localStats.at<int>(label, cv::CC_STAT_AREA));
        ++tested;
    }
    CV_Assert(tested > 2800);
    std::cout << "Aligned ROI preserves labels on " << tested << " randomized masks\n";
}
