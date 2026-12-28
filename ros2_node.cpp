#include <chrono>
#include <rclcpp/rclcpp.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <std_msgs/msg/string.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <cmath>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cctype>
#include <iomanip>
#include <sstream>
#include <unordered_map>
#include <vector>
#include <functional>
#include <opencv2/opencv.hpp>
#include "utils.hpp"
#include "visualization.hpp"
#include "unknown_preview.hpp"
#include "map_input.hpp"
#include "map_geometry.hpp"
#include "disconnected_rooms.hpp"
#include "zone_filters/zone_filters.hpp"
#include "config.hpp"
#include "preparing/mappreprocessing.hpp"
#include "segmentation/segmentation.hpp"
#include "segmentation/labelmapping.hpp"
#include "mapgraph/zonegraph.hpp"
#include "mapgraph/typeregistry.h"
#include "pddl/pddlgenerator.h"
#include "map_processing.hpp"
#include "tracking/geometry.hpp"
#include "tracking/enclosures.hpp"
#include "tracking/snapshot.hpp"

using namespace std::placeholders;

using mapping::ZoneGraph;
using mapping::NodePtr;

struct AgentZoneInfo
{
    std::uint32_t id{0};
    std::uint32_t type_id{0};
    std::string name;
    std::string type;
    cv::Point2d centroid;
    std::array<std::uint8_t, 3> color{{0, 0, 0}}; // RGB
    std::vector<cv::Point2d> chain_code;
};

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

static int parseChainMethod(const std::string &method, rclcpp::Logger logger)
{
    std::string lowered = method;
    std::transform(lowered.begin(), lowered.end(), lowered.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lowered == "none")
        return cv::CHAIN_APPROX_NONE;
    if (lowered == "simple")
        return cv::CHAIN_APPROX_SIMPLE;
    if (lowered == "tc89_l1")
        return cv::CHAIN_APPROX_TC89_L1;
    if (lowered == "tc89_kcos")
        return cv::CHAIN_APPROX_TC89_KCOS;
    RCLCPP_WARN(logger, "Unknown zones.chain_approx_method '%s', falling back to 'simple'",
                method.c_str());
    return cv::CHAIN_APPROX_SIMPLE;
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

static std::vector<cv::Point2d> contourToWorldPoints(const std::vector<cv::Point> &contour)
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

static std::string serializeAgentZones(const std::vector<AgentZoneInfo> &zones)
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
            << "\"chain_code\":[";
        for (std::size_t j = 0; j < z.chain_code.size(); ++j) {
            const auto &pt = z.chain_code[j];
            oss << "{\"x\":" << pt.x << ",\"y\":" << pt.y << "}";
            if (j + 1 < z.chain_code.size())
                oss << ",";
        }
        oss << "],\"passages\":[]}";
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

static std::vector<AgentZoneInfo> buildAgentZones(const std::vector<ZoneMask> &zones,
                                                  const mapping::ZoneGraph &graph,
                                                  const PDDLGenerator &gen,
                                                  int chain_method)
{
    std::unordered_map<int, AgentZoneInfo> by_id;

    for (const auto &z : zones) {
        auto contour = extractLargestContour(z, chain_method);
        AgentZoneInfo info;
        info.id = z.label;
        if (!contour.empty())
            info.chain_code = contourToWorldPoints(contour);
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

static std::string generatePddlFromMap(cv::Mat1b raw,
                                       cv::Mat1b raw_unknown,
                                       const SegmenterConfig &cfg,
                                       const SegmentationParams &seg_params,
                                       const std::string &start_zone,
                                       const std::string &goal_zone,
                                       tracking::Snapshot* snapshot,
                                       const cv::Mat1b& unknown,
                                       cv::Mat *vis_out = nullptr,
                                       std::vector<AgentZoneInfo> *agent_zones_out = nullptr,
                                       int chain_method = cv::CHAIN_APPROX_SIMPLE,
                                       const zone_filters::Pipeline *zoneFilters = nullptr, bool graphFiles = false,
                                       std::vector<uint8_t> *imageBuffer = nullptr,
                                       nav_msgs::msg::OccupancyGrid::ConstSharedPtr original = {})
{
    // The OccupancyGrid conversion already supplied an 8-bit matrix.
    cv::Mat1b raw8u = raw; // read-only alias until the source can be released

    cv::Mat aligned;
    double alignmentAngle = MapPreprocessing::mapAlign(raw8u,
                                                       aligned,
                                                       cfg.alignmentConfig);
    if (aligned.empty())
        aligned = raw8u; // read-only alias: no alignment was performed
    // Full raw-raster frame; recoverEnclosures below works on the unrotated map.
    const auto sourceMap = mapInfo;

    auto [rank, crop] = MapPreprocessing::generateDenoisedAlone(aligned,
                                                                cfg.denoiseConfig,
                                                                mapInfo.resolution);

    // The eroded map is only consumed by tracking. Without tracking, all
    // downstream consumers need just its dimensions and can share rank.
    cv::Mat1b binaryDilated = snapshot
        ? cv::Mat1b(erodeBinary(rank, cfg.dilateConfig.kernelSize, cfg.dilateConfig.iterations))
        : cv::Mat1b(rank);

    LabelsInfo labels;
    std::vector<ZoneMask> zones;
    SegmentationParams p = seg_params;
    p.resolution = mapInfo.resolution;
    // Segment the undilated map; keep the eroded map for the existing
    // tracking recovery and downstream output paths.
    cv::Mat1b freeMap = rank; // generateDenoisedAlone returns CV_8U.
    // Separate, fully observed rooms: the crop keeps only the largest one,
    // so recover the others first (a no-op on ordinary maps).
    // The received OccupancyGrid is immutable during this call. Recover
    // detached rooms queries the few candidate rims directly when no
    // preview/filter needs a complete unknown-cell map.
    std::function<bool(const cv::Rect&)> unknownFromSource;
    if(raw_unknown.empty()&&original)unknownFromSource=[&original](const cv::Rect& r){
        const size_t w=original->info.width,h=original->info.height;
        for(int y=r.y;y<r.br().y;++y){
            const auto* row=original->data.data()+(h-1-size_t(y))*w;
            for(int x=r.x;x<r.br().x;++x)if(row[x]<0)return true;
        }
        return false;
    };
    auto detached = disconnected_rooms::recover(raw8u, raw_unknown, freeMap,
              {crop.left, crop.top, freeMap.cols, freeMap.rows}, alignmentAngle,
              mapInfo.resolution, cfg.denoiseConfig.compInMinAreaM2, seg_params,false,unknownFromSource);
    unknownFromSource={};
    original.reset(); // only tracking callers retain their own copy
    const bool memoryOnly=!snapshot&&!vis_out&&(!zoneFilters||zoneFilters->empty());
    if(memoryOnly){
        aligned.release();raw8u.release();raw.release();raw_unknown.release();
    }
    cv::Size workSize=binaryDilated.size();
    if (detached) {
        crop = detached->crop;
        binaryDilated = std::move(detached->rank);
        workSize=binaryDilated.size();
        labels = std::move(detached->labels);
        zones = std::move(detached->zones);
    } else if(memoryOnly&&freeMap.total()>=1024U*1024U){
        cv::Mat1b owned=freeMap;
        freeMap.release();rank.release();binaryDilated.release();
        zones=segmentByNormalizedClearancePacked(std::move(owned),labels,p);
    } else {
        zones = segmentByNormalizedClearance(freeMap, labels, p);
    }
    if (zoneFilters && !zoneFilters->empty()) {
        const auto ctx = zone_filters::Context::fromMap(cv::Mat1b(raw8u > 0), raw_unknown, alignmentAngle,
            {crop.left, crop.top, binaryDilated.cols, binaryDilated.rows}, mapInfo.resolution);
        for (const auto& r : zoneFilters->apply(zones, labels, ctx))
            RCLCPP_INFO(rclcpp::get_logger("mapannotator"), "Zone %d removed by %s: %s",
                        r.label, r.filter.c_str(), r.why.c_str());
    }
    mapInfo = map_geometry::alignedCrop(mapInfo, alignmentAngle,
                                       {crop.left, crop.top, workSize.width, workSize.height});

    if (snapshot && alignmentAngle == 0.0 && cfg.dilateConfig.kernelSize % 2 == 1 &&
        tracking::recoverEnclosures(raw, unknown, mapInfo.resolution,
                                    cfg.denoiseConfig.compInMinAreaM2, seg_params.seedClearancePx,
                                    (cfg.dilateConfig.kernelSize/2)*cfg.dilateConfig.iterations,
                                    binaryDilated, labels, zones)) {
        crop = {};
        mapInfo = sourceMap;
    }
    if (snapshot)
        tracking::relabel(snapshot->tracker, mapInfo, binaryDilated, zones, labels);

    ZoneGraph graph;
    buildGraph(graph, zones, mapInfo, labels.centroids,
               snapshot ? &snapshot->tracker : nullptr, graphFiles);

    if (vis_out) {
        cv::Mat baseImage = aligned.empty() ? cv::Mat(raw) : aligned;
        if (baseImage.channels() > 1)
            cv::cvtColor(baseImage, baseImage, cv::COLOR_BGR2GRAY);
        cv::Mat vis;
        if (imageBuffer) {
            const int width = baseImage.cols - crop.left - crop.right;
            const int height = baseImage.rows - crop.top - crop.bottom;
            CV_Assert(width > 0 && height > 0);
            imageBuffer->resize(static_cast<size_t>(width) * height * 3);
            vis = cv::Mat(height, width, CV_8UC3, imageBuffer->data());
        }
        renderZonesOverlayInto(zones, baseImage, crop, vis, 0.65);
        mapping::drawZoneGraphOnMap(graph, vis, mapInfo);
        unknown_preview::restore(vis, raw_unknown, alignmentAngle,
                                 {crop.left, crop.top, vis.cols, vis.rows});
        *vis_out = std::move(vis);

    }

    PDDLGenerator gen(graph, snapshot != nullptr);

    if (agent_zones_out) {
        *agent_zones_out = buildAgentZones(zones, graph, gen, chain_method);
        if (snapshot) {
            for (auto& zone : *agent_zones_out) {
                const auto& name = snapshot->tracker.tracks.at(zone.id).name;
                if (!name.empty()) zone.name = name;
            }
        }
    }

    std::ostringstream oss;
    oss << "(define (problem map_problem)\n"
        << "  (:domain map_domain)\n"
        << gen.objects()
        << gen.init(start_zone)
        << gen.goal(goal_zone)
        << ")\n";
    return oss.str();
}

class MapAnnotatorNode : public rclcpp::Node
{
public:
    MapAnnotatorNode() : Node("map_annotator_node")
    {
        // Optional zone filters: zone_filters.enabled + zone_filters.<filter>.<parameter>.
        for (const auto &name : declare_parameter("zone_filters.enabled", std::vector<std::string>{})) {
            const auto it = zone_filters::registry().find(name);
            if (it == zone_filters::registry().end())
                throw std::invalid_argument("unknown zone filter '" + name + "'");
            zone_filters::Params params;
            for (const auto &[key, value] : it->second.defaults)
                params[key] = declare_parameter("zone_filters." + name + "." + key, value);
            zone_filters_.add(name, params);
            RCLCPP_INFO(get_logger(), "Zone filter %s enabled", name.c_str());
        }
        graph_files_ = declare_parameter("diagnostics.graph_files", false);
        overlay_ = declare_parameter("diagnostics.overlay", false);
        tracking_ = declare_parameter("tracking.enabled", false);
        state_.path = declare_parameter("tracking.path", std::string());
        state_.mapId = declare_parameter("tracking.map_id", std::string());
        if (tracking_) state_.load();
        map_topic_  = this->declare_parameter("map_topic", std::string("/map"));
        pddl_topic_ = this->declare_parameter("pddl_topic", std::string("/pddl/map"));
        segmentation_topic_ = this->declare_parameter("segmentation_topic", std::string("/mapannotator/segmentation"));
        rc_agent_topic_ = this->declare_parameter("rc_agent_topic", std::string("/mapannotator/rc_agent_zones"));
        if (tracking_) {
            rename_sub_ = create_subscription<std_msgs::msg::String>(
                rc_agent_topic_ + "/rename", 10,
                [this](std_msgs::msg::String::SharedPtr msg) { renameZone(msg->data); });
        }

        // Same defaults as the CLI (config.hpp): with 0 m2 every speck of SLAM
        // noise stays an obstacle inside the rooms and splits them.
        config_.denoiseConfig.rankBinaryThreshold =
            this->declare_parameter("denoise.rank_binary_threshold",
                                    config_.denoiseConfig.rankBinaryThreshold);
        config_.denoiseConfig.compOutMinAreaM2 =
            this->declare_parameter("denoise.comp_out_min_area_m2",
                                    config_.denoiseConfig.compOutMinAreaM2);
        config_.denoiseConfig.compInMinAreaM2 =
            this->declare_parameter("denoise.comp_in_min_area_m2",
                                    config_.denoiseConfig.compInMinAreaM2);
        config_.dilateConfig.kernelSize =
            this->declare_parameter("dilate.kernel_size", 3);
        config_.dilateConfig.iterations =
            this->declare_parameter("dilate.iterations", 1);
        // Off by default: the clearance segmentation is rotation invariant, and
        // with alignment on the zones come out rotated/shifted in the world frame.
        config_.alignmentConfig.enable =
            this->declare_parameter("alignment.enable", false);

        validateSegmentationMethod(
            this->declare_parameter("segmentation.method", std::string("clearance")));
        seg_params_.clearanceCutRatio =
            this->declare_parameter("segmentation.clearance_cut_ratio", 0.6);
        seg_params_.clearanceWindowM =
            this->declare_parameter("segmentation.clearance_window_m", 1.5);
        seg_params_.minCoreAreaM2 =
            this->declare_parameter("segmentation.min_core_area_m2", 0.4);
        seg_params_.minZoneAreaM2 =
            this->declare_parameter("segmentation.min_zone_area_m2", 1.0);
        seg_params_.splitMinAreaM2 =
            this->declare_parameter("segmentation.split_min_area_m2", 30.0);
        seg_params_.splitWindowM =
            this->declare_parameter("segmentation.split_window_m", 3.5);
        seg_params_.splitMinPartM2 =
            this->declare_parameter("segmentation.split_min_part_m2", 10.0);


        seg_params_.seedClearancePx =
            this->declare_parameter("segmentation.seed_clearance_px", 0.0);
        chain_approx_method_ =
            parseChainMethod(this->declare_parameter("zones.chain_approx_method",
                                                     std::string("simple")),
                             this->get_logger());
        seed_clearance_m_ =
            this->declare_parameter("segmentation.seed_clearance_m", 0.0);

        start_zone_ = this->declare_parameter("start_zone", std::string("ROBOT_CUR_ZONE"));
        goal_zone_  = this->declare_parameter("goal_zone", std::string("ROBOT_GOAL_ZONE"));
        // SLAM republishes /map about twice a second and a full segmentation
        // costs more than a core on the RB3. Segment the first map at once, then
        // at most once per min_period_s using the newest map received (0 = every map).
        min_period_s_ = this->declare_parameter("min_period_s", 10.0);

        // /map is latched (TRANSIENT_LOCAL) by map_server/slam_toolbox; a VOLATILE
        // subscription would miss a map published before this node started.
        map_sub_ = this->create_subscription<nav_msgs::msg::OccupancyGrid>(
            map_topic_, rclcpp::QoS(1).reliable().transient_local(),
            std::bind(&MapAnnotatorNode::mapCallback, this, _1));
        if (min_period_s_ > 0.0)
        {
            throttle_timer_ = this->create_wall_timer(
                std::chrono::duration<double>(min_period_s_),
                std::bind(&MapAnnotatorNode::processPendingMap, this));
        }
        // Latched like the zones: a planner that starts later still gets the last map PDDL.
        pddl_pub_ = this->create_publisher<std_msgs::msg::String>(
            pddl_topic_, rclcpp::QoS(1).reliable().transient_local());
        if (overlay_)
            segmentation_pub_ = this->create_publisher<sensor_msgs::msg::Image>(segmentation_topic_, 1);
        // Latched so an rc_agent that starts later still receives the last zones.
        rc_agent_pub_ = this->create_publisher<std_msgs::msg::String>(
            rc_agent_topic_, rclcpp::QoS(1).reliable().transient_local());
    }

private:
    void mapCallback(nav_msgs::msg::OccupancyGrid::ConstSharedPtr msg)
    {
        if (min_period_s_ <= 0.0 || !processed_once_)
        {
            processed_once_ = true;
            pending_map_.reset();
            processMap(std::move(msg));
            return;
        }
        pending_map_ = std::move(msg); // the timer segments the newest one
    }

    void processPendingMap()
    {
        if (!pending_map_)
            return;
        auto msg = std::move(pending_map_);
        pending_map_.reset();
        processMap(std::move(msg));
    }

    void processMap(nav_msgs::msg::OccupancyGrid::ConstSharedPtr msg)
    {
        const auto &position = msg->info.origin.position;
        const auto &orientation = msg->info.origin.orientation;
        if (!map_input::validRaster(msg->info.width,msg->info.height,
                                   msg->data.size(),msg->info.resolution) ||
            !map_input::validMetadata(msg->info.resolution,position.x,position.y,0.) ||
            !std::isfinite(orientation.x) || !std::isfinite(orientation.y) ||
            !std::isfinite(orientation.z) || !std::isfinite(orientation.w)) {
            RCLCPP_ERROR(this->get_logger(), "Invalid occupancy grid dimensions, data size, resolution or origin");
            return;
        }
        if (tracking_ && last_ && last_->header.frame_id != msg->header.frame_id) {
            RCLCPP_ERROR(get_logger(), "Map frame changed during tracking");
            return;
        }
        const bool cached = tracking_ && last_ &&
            last_->info.width == msg->info.width && last_->info.height == msg->info.height &&
            last_->info.origin == msg->info.origin && last_->info.resolution == msg->info.resolution &&
            last_->data == msg->data;
        if (cached) {
            pddl_pub_->publish(cached_pddl_);
            if (segmentation_pub_) {
                cached_image_.header = msg->header;
                segmentation_pub_->publish(cached_image_);
            }
            publishRcAgentZones(cached_zones_);
            return;
        }
        cv::Mat1b map(msg->info.height,msg->info.width),unknown,tracking_unknown;
        const bool needUnknown=overlay_||!zone_filters_.empty();
        if(needUnknown)unknown.create(map.size());
        if(tracking_)tracking_unknown.create(map.size());
        for(size_t y=0;y<msg->info.height;++y){
            const size_t flipped=msg->info.height-1-y;
            const auto* src=msg->data.data()+y*msg->info.width;
            auto* d=map.ptr<uchar>(flipped);
            auto* u=needUnknown?unknown.ptr<uchar>(flipped):nullptr;
            auto* t=tracking_?tracking_unknown.ptr<uchar>(flipped):nullptr;
            for(size_t x=0;x<msg->info.width;++x){
                const int8_t v=src[x];
                d[x]=v==0?255:0;
                if(u)u[x]=v<0?255:0;
                if(t)t[x]=(v<0||(v>0&&v<65))?255:0;
            }
        }

        mapInfo.resolution = msg->info.resolution;
        mapInfo.originX = msg->info.origin.position.x;
        mapInfo.originY = msg->info.origin.position.y;
        double w = msg->info.origin.orientation.w;
        double x = msg->info.origin.orientation.x;
        double y = msg->info.origin.orientation.y;
        double z = msg->info.origin.orientation.z;
        mapInfo.theta = std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
        mapInfo.width = msg->info.width;
        mapInfo.height = msg->info.height;

        if (seed_clearance_m_ > 0.0 && mapInfo.resolution > 0.0)
            seg_params_.seedClearancePx = seed_clearance_m_ / mapInfo.resolution;

        const auto header = msg->header;
        auto source = tracking_ ? msg : std::move(msg);
        cv::Mat vis;
        sensor_msgs::msg::Image img_msg;
        std::vector<AgentZoneInfo> agent_zones;
        std::string pddl;
        try {
            auto candidate = state_;
            pddl = generatePddlFromMap(std::move(map), std::move(unknown), config_,
                                              seg_params_,
                                              start_zone_, goal_zone_, tracking_ ? &candidate : nullptr, tracking_unknown, overlay_ ? &vis : nullptr,
                                              &agent_zones,
                                              chain_approx_method_, &zone_filters_, graph_files_, overlay_ ? &img_msg.data : nullptr, std::move(source));
            if (tracking_) {
                candidate.save();
                state_ = std::move(candidate);
            }
        } catch (const std::exception& e) {
            RCLCPP_ERROR(get_logger(), "Skipping map update: %s", e.what());
            return;
        }

        if (overlay_ && !isHeadlessMode())
            cv::imshow("segmented", vis);

        std_msgs::msg::String out;
        out.data = pddl;
        pddl_pub_->publish(out);

        if (segmentation_pub_) {
            // vis is a non-owning BGR view of img_msg.data. Swap channels in
            // place after any GUI display rather than allocating RGB and copying
            // its full raster into the ROS message.
            CV_Assert(vis.type() == CV_8UC3 && vis.data == img_msg.data.data());
            for (int y = 0; y < vis.rows; ++y) {
                auto *row = vis.ptr<cv::Vec3b>(y);
                for (int x = 0; x < vis.cols; ++x) std::swap(row[x][0], row[x][2]);
            }
            img_msg.header = header;
            img_msg.height = vis.rows;
            img_msg.width = vis.cols;
            img_msg.encoding = "rgb8";
            img_msg.step = static_cast<sensor_msgs::msg::Image::_step_type>(vis.step);
            segmentation_pub_->publish(img_msg);

        }

        publishRcAgentZones(agent_zones);
        if (tracking_) {
            last_ = msg;
            cached_pddl_ = std::move(out);
            if (overlay_) cached_image_ = std::move(img_msg);
            cached_zones_ = std::move(agent_zones);
        }
    }

    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr rename_sub_;

    // Serialized with map updates by the node's default callback group.
    void renameZone(const std::string& data)
    {
        std::istringstream input(data);
        std::string id, expected, name;
        if (!std::getline(input, id) || !std::getline(input, expected) ||
            !std::getline(input, name) || !input.eof() || name.empty() || name.size() > 128 ||
            name.find_first_not_of(" ") == std::string::npos ||
            std::any_of(name.begin(), name.end(), [](unsigned char c){return c < 32 || c == 127;}))
            return;
        auto it = std::find_if(cached_zones_.begin(), cached_zones_.end(),
            [&](const AgentZoneInfo& z){return std::to_string(z.id) == id && z.name == expected;});
        if (it == cached_zones_.end() || !it->id || state_.path.empty()) return;
        for (const auto& zone : cached_zones_)
            if (zone.id != it->id && zone.name == name) return;
        try {
            auto candidate = state_;
            candidate.tracker.tracks.at(it->id).name = name;
            candidate.save();
            state_ = std::move(candidate);
            it->name = name;
            publishRcAgentZones(cached_zones_);
        } catch (const std::exception& e) {
            RCLCPP_ERROR(get_logger(), "Zone rename failed: %s", e.what());
        }
    }

    void publishRcAgentZones(const std::vector<AgentZoneInfo> &zones)
    {
        // Empty results replace old zones; silence would leave them visible.
        if (!rc_agent_pub_)
            return;
        if (zones.empty())
            RCLCPP_WARN(this->get_logger(),
                        "Segmentation produced no zones; publishing empty zone list");
        else
            RCLCPP_INFO(this->get_logger(), "Publishing %zu zones", zones.size());
        std_msgs::msg::String packed;
        packed.data = serializeAgentZones(zones);
        rc_agent_pub_->publish(packed);
    }

    rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;
    rclcpp::TimerBase::SharedPtr throttle_timer_;
    nav_msgs::msg::OccupancyGrid::ConstSharedPtr pending_map_;
    double min_period_s_{10.0};
    bool processed_once_{false};
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pddl_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr segmentation_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr rc_agent_pub_;
    bool tracking_{false};
    zone_filters::Pipeline zone_filters_;
    tracking::Snapshot state_;
    nav_msgs::msg::OccupancyGrid::ConstSharedPtr last_;
    std_msgs::msg::String cached_pddl_;
    sensor_msgs::msg::Image cached_image_;
    std::vector<AgentZoneInfo> cached_zones_;
    std::string map_topic_;
    std::string pddl_topic_;
    std::string segmentation_topic_;
    std::string rc_agent_topic_;
    SegmenterConfig config_;
    SegmentationParams seg_params_;
    std::string start_zone_;
    std::string goal_zone_;
    double seed_clearance_m_{0.0};
    int chain_approx_method_{cv::CHAIN_APPROX_SIMPLE};
    bool graph_files_{false};
    bool overlay_{false};
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    try {
        auto node = std::make_shared<MapAnnotatorNode>();
        rclcpp::spin(node);
    } catch (const std::exception &e) {
        RCLCPP_FATAL(rclcpp::get_logger("map_annotator_node"), "Startup or execution failed: %s", e.what());
        rclcpp::shutdown();
        return 1;
    }
    rclcpp::shutdown();
    return 0;
}
