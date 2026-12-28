#pragma once
#include <opencv2/opencv.hpp>
#include <string>
#include <sstream>
#include "mapgraph/zonegraph.hpp"
#include "mapgraph/typeregistry.h"
#include "utils.hpp"

namespace mapping {

template<typename GraphT = IZoneGraph>
inline void drawZoneGraphOnMap(const GraphT& g,
                               cv::Mat& canvas,
                               const MapInfo& info,
                               int radius_px = 4,
                               bool drawWidths = false)
{
    for (auto& n : g.allNodes())
    {
        const cv::Point pa = worldToPixel(n->centroid(), info);

        cv::circle(canvas, pa, radius_px, zoneColor(n->type()), cv::FILLED, cv::LINE_AA);
        cv::circle(canvas, pa, radius_px, {50, 50, 50}, 1, cv::LINE_AA);
        std::string label = std::to_string(n->id()) + ":" + n->type().info->path;
        cv::putText(canvas,
                    label,
                    pa + cv::Point(5, -5),
                    cv::FONT_HERSHEY_PLAIN,
                    0.9,
                    {0, 42, 42},
                    1);

        for (const auto& p : n->neighbours())
        {
            auto nb = p.neighbour.lock();
            if (!nb) continue;
            if (nb->id() < n->id()) continue;
            cv::Point pb = worldToPixel(nb->centroid(), info);
            cv::line(canvas, pa, pb, {42,42,42}, 1, cv::LINE_AA);
            if (drawWidths && !p.widths_m.empty())
            {
                std::ostringstream ss;
                ss << std::fixed << std::setprecision(1) << p.widths_m[0];
                cv::Point mid = (pa + pb) * 0.5;
                cv::putText(canvas, ss.str(), mid,
                            cv::FONT_HERSHEY_PLAIN, 0.8, {42,0,0}, 1);
            }
        }
    }
}

} // namespace mapping

