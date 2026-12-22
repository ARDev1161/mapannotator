#pragma once
/**
 * @file zone_filters.hpp
 * @brief Optional post-segmentation zone filters, independent of the segmentation method.
 *
 * A filter decides, zone by zone, whether a segmented zone is kept. Filters see
 * only the zone masks and masks derived from the input map (known free space,
 * unknown cells) in the frame the zones were segmented in, so they work with
 * any segmentation method. A pipeline applies the configured filters in order
 * and removes rejected zones before the zone graph, tracking and PDDL are built.
 *
 * Configuration (nothing enabled by default):
 *   CLI YAML:  zone_filters: { enabled: [unknown_fringe, min_clearance],
 *                              unknown_fringe: { max_unknown_border: 0.4 } }
 *   ROS 2:     zone_filters.enabled: ["unknown_fringe", ...]
 *              zone_filters.<filter>.<parameter>: value
 *
 * Adding a filter: implement ZoneFilter and register it in zone_filters.cpp.
 */
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "../segmentation/labelmapping.hpp"

namespace YAML { class Node; }

namespace zone_filters {

using Params = std::map<std::string, double>;

/** Input-map information in the frame of the zone masks. */
struct Context {
    cv::Mat1b free;        ///< 255 where the input map is observed free
    cv::Mat1b unknown;     ///< 255 where the input map is unknown
    cv::Mat1f clearance;   ///< metres from each free cell to the nearest non-free cell
    double resolution = 0; ///< metres per pixel

    /**
     * Build the context from full input-map masks: rotate them like the map was
     * aligned (about the raster centre, nearest neighbour) and crop to @p roi,
     * the rectangle of the aligned raster the zones were segmented in.
     */
    static Context fromMap(const cv::Mat1b& rawFree, const cv::Mat1b& rawUnknown,
                           double alignmentDegrees, const cv::Rect& roi, double resolution);
};

/** Measurements shared by filters, computed once per zone. */
struct ZoneStats {
    double areaM2 = 0;
    double maxClearanceM = 0;      ///< largest clearance inside the zone
    double p90ClearanceM = 0;      ///< 90th percentile of clearance inside the zone
    double unknownBorderShare = 0; ///< unknown cells / non-free cells on the outer border
};
ZoneStats measure(const ZoneMask& zone, const Context& ctx);

class ZoneFilter {
public:
    virtual ~ZoneFilter() = default;
    virtual std::string name() const = 0;
    /** True keeps the zone. @p why explains a rejection (for logs). */
    virtual bool keep(const ZoneMask& zone, const ZoneStats& stats, const Context& ctx,
                      std::string& why) const = 0;
};

struct Registration {
    Params defaults;
    std::function<std::unique_ptr<ZoneFilter>(const Params&)> create;
};
/** All known filters by name. */
const std::map<std::string, Registration>& registry();

struct Rejection {
    int label;
    std::string filter;
    std::string why;
};

class Pipeline {
public:
    /** Adds a registered filter; unspecified parameters take their defaults. Throws on unknown names/keys. */
    void add(const std::string& name, const Params& params = {});
    bool empty() const { return filters_.empty(); }
    std::vector<std::string> names() const;

    /** Removes rejected zones (and their centroids); returns what was removed and why. */
    std::vector<Rejection> apply(std::vector<ZoneMask>& zones, LabelsInfo& labels,
                                 const Context& ctx) const;

    /** CLI configuration: the `zone_filters` node of the YAML config (may be undefined). */
    static Pipeline fromYaml(const YAML::Node& node);

private:
    std::vector<std::unique_ptr<ZoneFilter>> filters_;
};

} // namespace zone_filters
