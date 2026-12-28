#include "../segmentation/clearance_growth.hpp"
#include <opencv2/core.hpp>
#include <iostream>

static cv::Mat1i line(const cv::Mat1f &d) {
    cv::Mat1i labels(d.size(), 0);
    cv::Mat1b free(d.size(), uchar(255));
    labels(0, 0) = 1;
    labels(0, d.cols - 1) = 2;
    clearance_growth::growByPathClearance(labels, free, d);
    return labels;
}

int main() {
    // Equal bottleneck across a plateau: competing fronts meet in the middle.
    // No arbitrary queue ordering or propagation along a flat region.
    cv::Mat1f plateau = (cv::Mat1f(1, 9) << 8, 6, 4, 2, 2, 2, 4, 6, 8);
    cv::Mat1i expected = (cv::Mat1i(1, 9) << 1, 1, 1, 1, 1, 2, 2, 2, 2);
    CV_Assert(cv::norm(line(plateau), expected, cv::NORM_INF) == 0);

    // A high-clearance pocket reached via a tight saddle must not beat a
    // competitor with a wider bottleneck even when its core is farther away.
    cv::Mat1f bottleneck = (cv::Mat1f(1, 7) << 10, 1, 8, 8, 8, 2, 10);
    cv::Mat1i expectBottleneck = (cv::Mat1i(1, 7) << 1, 1, 2, 2, 2, 2, 2);
    CV_Assert(cv::norm(line(bottleneck), expectBottleneck, cv::NORM_INF) == 0);

    // No claims across an occupied cell or into a separate seedless component.
    cv::Mat1i labels(1, 5, 0);
    cv::Mat1b free = (cv::Mat1b(1, 5) << 255, 255, 0, 255, 255);
    cv::Mat1f clearance = (cv::Mat1f(1, 5) << 1, 1, 0, 1, 1);
    labels(0, 0) = 7;
    clearance_growth::growByPathClearance(labels, free, clearance);
    cv::Mat1i expectedLabels = (cv::Mat1i(1, 5) << 7, 7, 0, 0, 0);
    CV_Assert(cv::norm(labels, expectedLabels, cv::NORM_INF) == 0);
    std::cout << "Initial clearance flood controls passed\n";
}
