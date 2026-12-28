#ifndef UTILS_H
#define UTILS_H

#include <stdexcept>
#include <iostream>
#include <algorithm>
#include <filesystem>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <opencv2/opencv.hpp>

/** Basic parameters describing the map. */
static struct MapInfo{
    double resolution; ///< map resolution in metres per pixel
    double originX;    ///< world X coordinate of map origin
    double originY;    ///< world Y coordinate of map origin
    double theta;      ///< map rotation relative to world frame
    int height;        ///< image height in pixels
    int width;         ///< image width in pixels
} mapInfo;

/**
 * Convert pixel coordinates to world coordinates.
 *
 * @param pixel         Input pixel position (origin at top-left of the image).
 * @param mapParams     Map information containing resolution and origin.
 * @return              Point in world coordinates.
 */
static cv::Point2d pixelToWorld(const cv::Point2d & pixel, const MapInfo & mapParams) {
    // Translate pixel coordinates to map coordinates (origin at bottom-left);
    // add 0.5 to obtain the pixel centre.
    double x_map = (pixel.x + 0.5) * mapParams.resolution;
    double y_map = ((mapParams.height - pixel.y) - 0.5) * mapParams.resolution;

    // Apply rotation if the map is rotated relative to world coordinates.
    double world_x = mapParams.originX + x_map * cos(mapParams.theta) - y_map * sin(mapParams.theta);
    double world_y = mapParams.originY + x_map * sin(mapParams.theta) + y_map * cos(mapParams.theta);
    return cv::Point2d(world_x, world_y);
}

/**
 * Convert world coordinates back to pixel coordinates.
 */
static cv::Point2d worldToPixel(const cv::Point2d & world, const MapInfo & mapParams) {
    double dx = world.x - mapParams.originX;
    double dy = world.y - mapParams.originY;

    double x_map =  dx * cos(mapParams.theta) + dy * sin(mapParams.theta);
    double y_map = -dx * sin(mapParams.theta) + dy * cos(mapParams.theta);

    double px = x_map / mapParams.resolution - 0.5;
    double py = mapParams.height - (y_map / mapParams.resolution + 0.5);
    return cv::Point2d(px, py);
}

/// Threshold image to binary.
static cv::Mat1b makeBinary(const cv::Mat &src, double threshold, double maxValue = 1.0)
{
    cv::Mat binary;
    cv::threshold(src, binary, threshold, maxValue, cv::THRESH_BINARY);
    return binary;
}

/// Erode a binary image.
static cv::Mat erodeBinary(const cv::Mat& src, int kernel_size = 3, int iterations = 1) {
    CV_Assert(src.depth() == CV_8U ||
              src.depth() == CV_16U ||
              src.depth() == CV_16S ||
              src.depth() == CV_32F ||
              src.depth() == CV_64F);
    cv::Mat result;
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(kernel_size, kernel_size));
    cv::erode(src, result, kernel, cv::Point(-1, -1), iterations);
    return result;
}

/**
 * Convert an arbitrary cv::Mat to CV_8U with one or three channels.
 *
 * @param src           any matrix (8/16/32 bit depth, 1-4 channels)
 * @param applyColorMap if true and the source has one channel, COLORMAP_JET is applied
 * @param dst           output ready for imshow
 */
static inline bool toDisplayable(const cv::Mat& src,
                          cv::Mat&       dst,
                          bool           applyColorMap = false)
{
    if(src.empty())
        return false;

    cv::Mat tmp;

    /* ---------- приведём глубину к 8‑бит -------------------------------- */
    int depth = src.depth();
    if (depth == CV_8U) {
        tmp = src;                    // уже 8‑бит
    } else {
        double minVal, maxVal;
        cv::minMaxLoc(src, &minVal, &maxVal);
        if (maxVal - minVal < 1e-12) maxVal = minVal + 1.0; // защита

        double scale = 255.0 / (maxVal - minVal);
        double shift = -minVal * scale;
        src.convertTo(tmp, CV_8U, scale, shift);
    }

    /* ---------- упростим число каналов ---------------------------------- */
    int ch = tmp.channels();

    if (ch == 1) {
        if (applyColorMap) {
            cv::applyColorMap(tmp, dst, cv::COLORMAP_JET); // CV_8UC3
        } else {
            dst = tmp;                                     // CV_8UC1
        }
    } else if (ch == 3) {
        dst = tmp;                                         // CV_8UC3
    } else if (ch == 4) {                                  // BGRA -> BGR
        cv::cvtColor(tmp, dst, cv::COLOR_BGRA2BGR);
    } else {
        /* например, CV_32FC2: сведём к среднему по каналам */
        cv::Mat gray;
        std::vector<cv::Mat> planes;
        cv::split(tmp, planes);
        cv::Mat acc = cv::Mat::zeros(tmp.size(), CV_32F);
        for (auto& p : planes) {
            p.convertTo(p, CV_32F);
            acc += p;
        }
        acc /= static_cast<float>(planes.size());
        acc.convertTo(gray, CV_8U);
        if (applyColorMap)
            cv::applyColorMap(gray, dst, cv::COLORMAP_JET);
        else
            dst = gray;
    }

    return true;
}

inline bool isHeadlessMode() {
    static bool headless = [](){
        if (const char* env = std::getenv("MAPANNOTATOR_HEADLESS"))
            return std::strcmp(env, "0") != 0;
        // No display on the robot: never open highgui windows (Qt aborts).
        const char *x11 = std::getenv("DISPLAY");
        const char *wl = std::getenv("WAYLAND_DISPLAY");
        return !((x11 && *x11) || (wl && *wl));
    }();
    return headless;
}

static void showMat(const std::string &windowName, const cv::Mat &mat, bool isColor = true)
{
    if (isHeadlessMode())
        return;
    cv::Mat vis;
    if(toDisplayable(mat, vis, isColor))
    {
        cv::namedWindow(windowName, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
        cv::resizeWindow(windowName, mat.cols, mat.rows);
        cv::imshow(windowName, mat);
    }
}

static void showMatDebug(const std::string &windowName, const cv::Mat &mat, bool isColor = true)
{
#ifdef SHOW_DEBUG_IMAGES
    showMat(windowName, mat, isColor);
#endif
}

/*-------------------------------------------------------------------------*/
/*  service helpers                                                        */
/*-------------------------------------------------------------------------*/

/**
 * Connected components that are safe with OpenCV 4.5.5 on the RB3.
 *
 * OpenCV 4.5.5 labelling reads the output label buffer before writing it
 * (valgrind: uninitialised reads in connectedComponentsWithStats). In a fresh
 * process the heap is zero and it works; in mapannotator the reused heap holds
 * garbage, a label like 0x01010101 indexes the union-find table and the node
 * segfaults on the robot. So the labels are zeroed before the call (create()
 * keeps that buffer), and labelling runs single-threaded, as the parallel TBB
 * path shows the same reads. The maps are small, so the cost is negligible.
 */
struct OpenCvSingleThread {
    int prev;
    OpenCvSingleThread() : prev(cv::getNumThreads()) { cv::setNumThreads(1); }
    ~OpenCvSingleThread() { cv::setNumThreads(prev); }
    OpenCvSingleThread(const OpenCvSingleThread &) = delete;
    OpenCvSingleThread &operator=(const OpenCvSingleThread &) = delete;
};

inline int connectedComponentsST(cv::InputArray image, cv::OutputArray labels,
                                 int connectivity = 8, int ltype = CV_32S)
{
    OpenCvSingleThread guard;
    labels.create(image.size(), ltype);
    labels.setTo(cv::Scalar::all(0));
    return cv::connectedComponents(image, labels, connectivity, ltype);
}

inline int connectedComponentsWithStatsST(cv::InputArray image, cv::OutputArray labels,
                                          cv::OutputArray stats, cv::OutputArray centroids,
                                          int connectivity = 8, int ltype = CV_32S)
{
    OpenCvSingleThread guard;
    labels.create(image.size(), ltype);
    labels.setTo(cv::Scalar::all(0));
    return cv::connectedComponentsWithStats(image, labels, stats, centroids, connectivity, ltype);
}

#endif // UTILS_H
