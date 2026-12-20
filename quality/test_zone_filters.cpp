// Zone filters on a drawn map: a room, a lidar beam into unknown space, a walled
// corridor and a gap the robot does not fit in.
#include <iostream>
#include <set>
#include <stdexcept>

#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

#include "zone_filters/zone_filters.hpp"

// Checks stay active in Release builds (assert would be compiled out by NDEBUG).
#define CHECK(c) do { if (!(c)) { std::cerr << "FAIL line " << __LINE__ << ": " #c << std::endl; return 1; } } while (0)

namespace {
constexpr double kRes = 0.05;

struct Fixture {
    cv::Mat1b free, unknown;
    std::vector<ZoneMask> zones;
    LabelsInfo labels;
};

ZoneMask zone(int label, const cv::Rect &r, cv::Size size)
{
    ZoneMask z{label, cv::Mat1b::zeros(size)};
    z.mask(r).setTo(255);
    return z;
}

Fixture make()
{
    const cv::Size size(240, 200);
    Fixture f;
    f.unknown = cv::Mat1b(size, uchar(255));     // unexplored everywhere ...
    f.free = cv::Mat1b::zeros(size);
    auto walled = [&](const cv::Rect &r) {       // ... except walled, observed areas
        f.unknown(cv::Rect(r.x - 1, r.y - 1, r.width + 2, r.height + 2)).setTo(0);
        f.free(r).setTo(255);
    };
    const cv::Rect room(20, 20, 60, 60);       // 3 x 3 m
    const cv::Rect corridor(20, 100, 120, 12); // 0.6 m wide, walls on both sides
    const cv::Rect gap(20, 140, 120, 4);       // 0.2 m wide, walls on both sides
    walled(room);
    walled(corridor);
    walled(gap);
    const cv::Rect beam(80, 45, 120, 10);      // 0.5 m wide, out through a door into unknown
    f.free(beam).setTo(255);
    f.unknown(beam).setTo(0);
    f.zones = {zone(1, room, size), zone(2, beam, size), zone(3, corridor, size), zone(4, gap, size)};
    f.labels.numLabels = 5;
    f.labels.centroidLabels = cv::Mat1i::zeros(size);
    for (const auto &z : f.zones) {
        cv::Moments m = cv::moments(z.mask, true);
        const cv::Point c(int(m.m10 / m.m00), int(m.m01 / m.m00));
        f.labels.centroids[z.label] = c;
        f.labels.centroidLabels(c) = z.label;
    }
    return f;
}

std::set<int> labelsOf(const std::vector<ZoneMask> &zones)
{
    std::set<int> s;
    for (const auto &z : zones) s.insert(z.label);
    return s;
}
} // namespace

int main()
{
    using namespace zone_filters;
    // Measurements
    {
        auto f = make();
        const auto ctx = Context::fromMap(f.free, f.unknown, 0.0, cv::Rect(0, 0, 240, 200), kRes);
        const auto room = measure(f.zones[0], ctx), beam = measure(f.zones[1], ctx),
                   corridor = measure(f.zones[2], ctx), gap = measure(f.zones[3], ctx);
        CHECK(room.unknownBorderShare < 0.2 && room.maxClearanceM > 1.0);
        CHECK(beam.unknownBorderShare > 0.8 && beam.p90ClearanceM < 0.3);
        CHECK(corridor.unknownBorderShare == 0.0 && corridor.maxClearanceM >= 0.25);
        CHECK(gap.maxClearanceM < 0.15);
    }
    // Empty pipeline keeps everything
    {
        auto f = make();
        Pipeline p;
        const auto ctx = Context::fromMap(f.free, f.unknown, 0.0, cv::Rect(0, 0, 240, 200), kRes);
        CHECK(p.apply(f.zones, f.labels, ctx).empty() && f.zones.size() == 4);
    }
    // Both filters: beam and gap removed with their centroids
    {
        auto f = make();
        Pipeline p;
        p.add("unknown_fringe");
        p.add("min_clearance");
        const auto ctx = Context::fromMap(f.free, f.unknown, 0.0, cv::Rect(0, 0, 240, 200), kRes);
        const auto removed = p.apply(f.zones, f.labels, ctx);
        CHECK(labelsOf(f.zones) == std::set<int>({1, 3}));
        CHECK(removed.size() == 2 && removed[0].label == 2 && removed[0].filter == "unknown_fringe");
        CHECK(removed[1].label == 4 && removed[1].filter == "min_clearance");
        CHECK(!f.labels.centroids.count(2) && !f.labels.centroids.count(4));
        CHECK(cv::countNonZero(f.labels.centroidLabels == 2) == 0);
    }
    // A wide zone with an unknown border (half-explored room) is kept
    {
        auto f = make();
        Pipeline p;
        p.add("unknown_fringe", {{"min_p90_clearance_m", 0.2}});
        const auto ctx = Context::fromMap(f.free, f.unknown, 0.0, cv::Rect(0, 0, 240, 200), kRes);
        p.apply(f.zones, f.labels, ctx);
        CHECK(labelsOf(f.zones).count(2));
    }
    // Rotation and crop: masks follow the aligned, cropped frame
    {
        cv::Mat1b free = cv::Mat1b::zeros(100, 100), unknown = cv::Mat1b::zeros(100, 100);
        free(cv::Rect(10, 48, 30, 4)).setTo(255);  // horizontal bar left of centre
        const auto ctx = Context::fromMap(free, unknown, 90.0, cv::Rect(40, 0, 20, 100), kRes);
        CHECK(ctx.free.size() == cv::Size(20, 100));
        CHECK(cv::countNonZero(ctx.free) > 0);   // rotated into a vertical bar inside the crop
    }
    // Configuration
    {
        bool threw = false;
        try { Pipeline().add("no_such_filter"); } catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw);
        threw = false;
        try { Pipeline().add("min_clearance", {{"typo", 1.0}}); } catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw);
        const auto yaml = YAML::Load("enabled: [unknown_fringe, min_clearance]\nmin_clearance: {min_clearance_m: 0.3}\n");
        const auto p = Pipeline::fromYaml(yaml);
        CHECK((p.names() == std::vector<std::string>{"unknown_fringe", "min_clearance"}));
        CHECK(Pipeline::fromYaml(YAML::Node()).empty());
    }
    std::cout << "Zone filter tests passed" << std::endl;
    return 0;
}
