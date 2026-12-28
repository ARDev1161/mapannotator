#include "agent_zone_info.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <unordered_map>

namespace mapping::agent_zones {

static int normalizeChainMethod(int method)
{
    switch (method) {
        case cv::CHAIN_APPROX_NONE:
        case cv::CHAIN_APPROX_SIMPLE:
        case cv::CHAIN_APPROX_TC89_L1:
        case cv::CHAIN_APPROX_TC89_KCOS:
            return method;
        default:
            return cv::CHAIN_APPROX_SIMPLE;
    }
}

static std::vector<cv::Point> extractLargestContour(const ZoneMask &zone, int chain_method)
{
    std::vector<std::vector<cv::Point>> contours;
    const cv::Rect roi = zone.bounds();
    if (roi.empty()) return {};
    cv::findContours(zone.raster(roi), contours, cv::RETR_EXTERNAL, normalizeChainMethod(chain_method), roi.tl());
    if (contours.empty())
        return {};

    double max_area = 0.0;
    int max_idx = -1;
    for (int i = 0; i < static_cast<int>(contours.size()); ++i) {
        double area = std::fabs(cv::contourArea(contours[i]));
        if (area > max_area) {
            max_area = area;
            max_idx = i;
        }
    }
    if (max_idx < 0)
        return {};
    return contours[static_cast<std::size_t>(max_idx)];
}

static std::vector<cv::Point2d> contourToWorldPoints(const std::vector<cv::Point> &contour, const MapInfo& mapInfo)
{
    std::vector<cv::Point2d> out;
    if (contour.empty())
        return out;

    out.reserve(contour.size() + 1);
    for (const auto &pt : contour)
        out.push_back(pixelToWorld(pt, mapInfo));
    out.push_back(pixelToWorld(contour.front(), mapInfo)); // close contour
    return out;
}

static void writePoints(std::ostream& out,const std::vector<cv::Point2d>& points)
{
    out << "[";
    for(size_t i=0;i<points.size();++i) {
        if(i)out << ",";
        out << "{\"x\":" << points[i].x << ",\"y\":" << points[i].y << "}";
    }
    out << "]";
}

static double signedArea(const std::vector<cv::Point2d>& ring)
{
    if(ring.empty())return 0.;
    const auto origin=ring.front();
    double sum=0.;
    for(size_t i=1;i<ring.size();++i) {
        const auto a=ring[i-1]-origin,b=ring[i]-origin;
        sum+=a.x*b.y-a.y*b.x;
    }
    return sum*.5;
}

static std::string escapeJson(const std::string &src)
{
    std::string out;
    out.reserve(src.size());
    for (char c : src) {
        if (c == '\\' || c == '"')
            out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

std::string serializeAgentZones(const std::vector<AgentZoneInfo> &zones)
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "{\"zones\":[";
    for (std::size_t i = 0; i < zones.size(); ++i) {
        const auto &z = zones[i];
        oss << "{"
            << "\"id\":" << z.id << ','
            << "\"type_id\":" << z.type_id << ','
            << "\"name\":\"" << escapeJson(z.name) << "\","
            << "\"type\":\"" << escapeJson(z.type) << "\","
            << "\"color\":{"
            << "\"r\":" << static_cast<int>(z.color[0]) << ','
            << "\"g\":" << static_cast<int>(z.color[1]) << ','
            << "\"b\":" << static_cast<int>(z.color[2]) << "},"
            << "\"centroid\":{\"x\":" << z.centroid.x << ",\"y\":" << z.centroid.y << "},"
            << "\"chain_code\":";
        writePoints(oss,z.chain_code);
        oss << ",\"area_m2\":" << z.area_m2
            << ",\"perimeter_m\":" << z.perimeter_m
            << ",\"contours\":[";
        for(size_t j=0;j<z.contours.size();++j) {
            if(j)oss << ",";
            const auto& ring=z.contours[j];
            oss << "{\"is_hole\":" << (signedArea(ring)>0.?"true":"false")
                << ",\"chain_code\":";
            writePoints(oss,ring);
            oss << "}";
        }
        oss << "],\"passages\":[";
        for(size_t j=0;j<z.passages.size();++j) {
            if(j)oss << ",";
            const auto& p=z.passages[j];
            oss << "{\"to_id\":" << p.to_id << ",\"width_m\":" << p.width_m
                << ",\"chain_code\":";
            writePoints(oss,p.chain_code);
            oss << "}";
        }
        oss << "]}";
        if (i + 1 < zones.size())
            oss << ",";
    }
    oss << "]}";
    return oss.str();
}

static cv::Vec3b labelColor(int label)
{
    cv::RNG rng(static_cast<uint64_t>(label) * 9781u + 13579u);
    return cv::Vec3b(rng.uniform(60, 255),
                     rng.uniform(60, 255),
                     rng.uniform(60, 255));
}

std::vector<AgentZoneInfo> buildAgentZones(const std::vector<ZoneMask> &zones,
                                                  const mapping::ZoneGraph &graph,
                                                  const PDDLGenerator &gen,
                                                  const MapInfo& mapInfo, int chain_method)
{
    std::unordered_map<int, AgentZoneInfo> by_id;

    for (const auto &z : zones) {
        auto contour = extractLargestContour(z, chain_method);
        AgentZoneInfo info;
        info.id = z.label;
        if (!contour.empty())
            info.chain_code = contourToWorldPoints(contour, mapInfo);
        cv::Vec3b bgr = labelColor(z.label);
        info.color = {bgr[2], bgr[1], bgr[0]};
        by_id[info.id] = std::move(info);
    }

    for (const auto &node : graph.allNodes()) {
        const int id = static_cast<int>(node->id());
        auto &info = by_id[id]; // creates if missing
        info.id = static_cast<std::uint32_t>(id);
        info.type_id = static_cast<std::uint32_t>(node->type().id());
        info.name = gen.zoneLabel(node);
        info.type = node->type().path();
        info.centroid = node->centroid();
        info.area_m2 = node->area();
        info.perimeter_m = node->perimeter();
        info.contours = node->contours();
        if(info.chain_code.empty()) {
            // A zero-area OpenCV pixel-centre contour is still a real cell
            // polygon. Give legacy clients a drawable exterior as fallback.
            double largest=0.;
            for(const auto& ring:info.contours) {
                const double area=-signedArea(ring);
                if(area>largest){largest=area;info.chain_code=ring;}
            }
        }
        for(const auto& passage:node->neighbours()) {
            const auto neighbour=passage.neighbour.lock();
            if(!neighbour)continue;
            for(size_t i=0;i<passage.widths_m.size();++i) {
                if(i>=passage.chain_codes.size() || passage.chain_codes[i].empty())continue;
                info.passages.push_back({static_cast<std::uint32_t>(neighbour->id()),
                                         passage.widths_m[i],passage.chain_codes[i]});
            }
        }

        cv::Vec3b bgr = labelColor(id);
        info.color = {bgr[2], bgr[1], bgr[0]};
    }

    std::vector<AgentZoneInfo> out;
    out.reserve(by_id.size());
    for (auto &kv : by_id)
        out.push_back(std::move(kv.second));
    std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) { return a.id < b.id; });
    return out;
}


} // namespace mapping::agent_zones
