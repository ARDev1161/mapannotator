#ifndef ENDPOINTS_H
#define ENDPOINTS_H

#include <opencv2/opencv.hpp>
#include "wall_thinning.hpp"

static cv::Mat1b getSkeletonMat(const cv::Mat1b &wallMask)
{
    return wall_thinning::frontier(wallMask);
}

/**
 * @brief Возвращает все концевые точки скелета (пиксели степени 1).
 *
 * @param skeleton  CV_8UC1 карта-скелет: 0 — фон, ненулевое — линия.
 * @return std::vector<cv::Point>  Список координат в формате (x, y).
 */
static std::vector<cv::Point> findSkeletonEndpoints(const cv::Mat1b& skeleton)
{
    CV_Assert(!skeleton.empty() && skeleton.type() == CV_8UC1);

    const int rows = skeleton.rows, cols = skeleton.cols;
    std::vector<cv::Point> endpoints;
    endpoints.reserve(256);                       // начальный запас

    auto inside = [&](int y, int x)
    {
        return (0 <= y && y < rows && 0 <= x && x < cols);
    };

    for (int y = 0; y < rows; ++y)
    {
        const uchar* rowPtr = skeleton.ptr<uchar>(y);
        for (int x = 0; x < cols; ++x, ++rowPtr)
        {
            if (*rowPtr == 0)                     // фон
                continue;

            int neigh = 0;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                {
                    if (dx == 0 && dy == 0) continue;
                    int yy = y + dy, xx = x + dx;
                    if (inside(yy, xx) && skeleton(yy, xx))
                        ++neigh;
                }

            if (neigh == 1)                       // степень-1 ⇒ конец линии
                endpoints.emplace_back(x, y);
        }
    }
    return endpoints;
}

#endif // ENDPOINTS_H
