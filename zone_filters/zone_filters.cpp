#include "zone_filters.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

namespace zone_filters {
namespace {

cv::Mat1b alignedCrop(const cv::Mat1b& raw, double degrees, const cv::Rect& roi)
{
    cv::Mat1b aligned = raw;
    if (degrees != 0.0) {
        const auto rot = cv::getRotationMatrix2D(cv::Point2f(raw.cols / 2.0F, raw.rows / 2.0F), degrees, 1.0);
        cv::warpAffine(raw, aligned, rot, raw.size(), cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar(0));
    }
    const cv::Rect inside = roi & cv::Rect(0, 0, aligned.cols, aligned.rows);
    cv::Mat1b out = cv::Mat1b::zeros(roi.size());
    if (!inside.empty())
        aligned(inside).copyTo(out(inside - roi.tl()));
    return out;
}

std::string fmt(double v)
{
    std::ostringstream s;
    s.precision(2);
    s << std::fixed << v;
    return s.str();
}

/**
 * Lidar beams through doors and windows into unexplored space: narrow free
 * strips whose outer border is mostly unknown rather than wall. A wide zone
 * (a half-explored room) is kept even when much of its border is unknown.
 */
class UnknownFringe : public ZoneFilter {
public:
    explicit UnknownFringe(const Params& p)
        : maxUnknown_(p.at("max_unknown_border")), wideM_(p.at("min_p90_clearance_m")) {}
    std::string name() const override { return "unknown_fringe"; }
    bool keep(const ZoneMask&, const ZoneStats& s, const Context&, std::string& why) const override
    {
        if (s.unknownBorderShare >= maxUnknown_ && s.p90ClearanceM < wideM_) {
            why = "unknown border " + fmt(s.unknownBorderShare) + ", p90 clearance " +
                  fmt(s.p90ClearanceM) + " m";
            return false;
        }
        return true;
    }
private:
    double maxUnknown_, wideM_;
};

/** Zones the robot cannot stand in: no cell with at least this clearance. */
class MinClearance : public ZoneFilter {
public:
    explicit MinClearance(const Params& p) : minM_(p.at("min_clearance_m")) {}
    std::string name() const override { return "min_clearance"; }
    bool keep(const ZoneMask&, const ZoneStats& s, const Context&, std::string& why) const override
    {
        if (s.maxClearanceM < minM_) {
            why = "max clearance " + fmt(s.maxClearanceM) + " m";
            return false;
        }
        return true;
    }
private:
    double minM_;
};

} // namespace

Context Context::fromMap(const cv::Mat1b& rawFree, const cv::Mat1b& rawUnknown,
                         double alignmentDegrees, const cv::Rect& roi, double resolution)
{
    CV_Assert(rawFree.size() == rawUnknown.size() && resolution > 0);
    Context ctx;
    ctx.resolution = resolution;
    ctx.free = alignedCrop(rawFree, alignmentDegrees, roi) > 0;
    ctx.unknown = alignedCrop(rawUnknown, alignmentDegrees, roi) > 0;
    cv::Mat1b padded;   // cells outside the raster count as non-free
    cv::copyMakeBorder(ctx.free, padded, 1, 1, 1, 1, cv::BORDER_CONSTANT, cv::Scalar(0));
    cv::Mat1f dist;
    cv::distanceTransform(padded, dist, cv::DIST_L2, cv::DIST_MASK_5);
    ctx.clearance = dist(cv::Rect(1, 1, ctx.free.cols, ctx.free.rows)) * resolution;
    return ctx;
}

ZoneStats measure(const ZoneMask& zone, const Context& ctx)
{
    CV_Assert(zone.size() == ctx.free.size());
    ZoneStats s;
    s.areaM2 = zone.area() * ctx.resolution * ctx.resolution;
    std::vector<float> values;
    for (const auto &r : zone.runs())
        for (int x = r.x0; x < r.x1; ++x)
            if (ctx.free(r.y, x)) values.push_back(ctx.clearance(r.y, x));
    if (!values.empty()) {
        const auto p90 = values.begin() + static_cast<long>(0.9 * (values.size() - 1));
        std::nth_element(values.begin(), p90, values.end());
        s.p90ClearanceM = *p90;
        s.maxClearanceM = *std::max_element(values.begin(), values.end());
    }
    // Only a one-cell neighbourhood of the zone can contribute to the ring.
    if (zone.bounds().empty()) return s;
    const auto b = zone.bounds();
    const cv::Rect roi = (b + cv::Size(2, 2) - cv::Point(1, 1)) &
                         cv::Rect(0, 0, ctx.free.cols, ctx.free.rows);
    const cv::Mat1b inside = zone.raster(roi);
    cv::Mat1b grown;
    cv::dilate(inside, grown, cv::Mat::ones(3, 3, CV_8U));
    const cv::Mat1b ring = grown & ~inside;
    const cv::Mat1b nonFree = ring & ~ctx.free(roi);
    const int nonFreeCount = cv::countNonZero(nonFree);
    if (nonFreeCount > 0)
        s.unknownBorderShare = static_cast<double>(cv::countNonZero(nonFree & ctx.unknown(roi))) / nonFreeCount;
    return s;
}

const std::map<std::string, Registration>& registry()
{
    static const std::map<std::string, Registration> r = {
        {"unknown_fringe",
         {{{"max_unknown_border", 0.4}, {"min_p90_clearance_m", 0.75}},
          [](const Params& p) { return std::make_unique<UnknownFringe>(p); }}},
        {"min_clearance",
         {{{"min_clearance_m", 0.25}},
          [](const Params& p) { return std::make_unique<MinClearance>(p); }}},
    };
    return r;
}

void Pipeline::add(const std::string& name, const Params& params)
{
    const auto it = registry().find(name);
    if (it == registry().end())
        throw std::invalid_argument("unknown zone filter '" + name + "'");
    Params merged = it->second.defaults;
    for (const auto& [key, value] : params) {
        if (!merged.count(key))
            throw std::invalid_argument("zone filter '" + name + "' has no parameter '" + key + "'");
        merged[key] = value;
    }
    filters_.push_back(it->second.create(merged));
}

std::vector<std::string> Pipeline::names() const
{
    std::vector<std::string> out;
    for (const auto& f : filters_)
        out.push_back(f->name());
    return out;
}

std::vector<Rejection> Pipeline::apply(std::vector<ZoneMask>& zones, LabelsInfo& labels,
                                       const Context& ctx) const
{
    std::vector<Rejection> removed;
    if (filters_.empty())
        return removed;
    std::vector<ZoneMask> kept;
    kept.reserve(zones.size());
    for (auto& zone : zones) {
        const ZoneStats stats = measure(zone, ctx);
        bool keepZone = true;
        for (const auto& f : filters_) {
            std::string why;
            if (!f->keep(zone, stats, ctx, why)) {
                removed.push_back({zone.label, f->name(), why});
                keepZone = false;
                break;
            }
        }
        if (keepZone) {
            kept.push_back(std::move(zone));
            continue;
        }
        labels.centroids.erase(zone.label);
        if (!labels.centroidLabels.empty())
            labels.centroidLabels.setTo(0, labels.centroidLabels == zone.label);
    }
    zones = std::move(kept);
    return removed;
}

Pipeline Pipeline::fromYaml(const YAML::Node& node)
{
    Pipeline p;
    if (!node || !node["enabled"])
        return p;
    for (const auto& n : node["enabled"]) {
        const auto name = n.as<std::string>();
        Params params;
        if (node[name])
            for (const auto& kv : node[name])
                params[kv.first.as<std::string>()] = kv.second.as<double>();
        p.add(name, params);
    }
    return p;
}

} // namespace zone_filters
