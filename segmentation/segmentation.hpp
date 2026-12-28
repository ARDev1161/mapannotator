#ifndef SEGMENTATION_H
#define SEGMENTATION_H

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>
#include <filesystem>
#include <set>
#include "../utils.hpp"

/**
 * @brief Collection of static image segmentation helpers.
 */
class Segmentation {
public:
    /** Information about cropping offsets. */
    struct CropInfo {
        int left;   ///< offset from the left
        int top;    ///< offset from the top
        int right;  ///< offset from the right
        int bottom; ///< offset from the bottom
    };

    /**
     * Find the bounding box for the given map using the background pixel (0,0)
     * as reference.
     *
     * @param map  Binary image where zero is treated as background.
     * @return     Tight bounding box of non-zero pixels (may be empty).
     */
    static cv::Rect findBB(const cv::Mat& map);

    /**
     * @brief Compute cropping info with optional padding.
     *
     * @param map      Binary map to analyse (8U, single channel).
     * @param padding  Extra pixels to retain around the bounding box.
     * @return         Offsets from each border to the cropped ROI.
     */
    static CropInfo cropSingleInfo(const cv::Mat& map, int padding = 0);
    /**
     * @brief Remove small connected components from a binary image.
     *
     * @param src           Binary image (0/255).
     * @param method        "fixed" or "relative" size criterion.
     * @param min_size      Minimum component size (px or fraction).
     * @param connectivity  4 or 8 connectivity.
     * @param debug         Dump debug output when true.
     * @return              Cleaned binary image.
     */
    static cv::Mat removeSmallConnectedComponents(const cv::Mat& src, const std::string& method = "fixed",
                                                    int min_size = 1, int connectivity = 4, bool debug = false);
};

#endif // SEGMENTATION_H
