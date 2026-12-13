#include <rclcpp/rclcpp.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <std_msgs/msg/string.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <cmath>
#include <optional>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cctype>
#include <iomanip>
#include <sstream>
#include <unordered_map>
#include <vector>
#include <opencv2/opencv.hpp>
#include "utils.hpp"
#include "visualization.hpp"
#include "config.hpp"
#include "preparing/mappreprocessing.hpp"
#include "segmentation/segmentation.hpp"
#include "segmentation/labelmapping.hpp"
#include "mapgraph/zonegraph.hpp"
#include "mapgraph/typeregistry.h"
#include "pddl/pddlgenerator.h"
#include "map_processing.hpp"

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
    std::vector<ZonePortal> passages;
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

static std::vector<cv::Point> extractLargestContour(const cv::Mat1b &mask, int chain_method)
{
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, normalizeChainMethod(chain_method));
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
        oss << "],\"passages\":[";
        for (size_t k=0; k<z.passages.size(); ++k) {
            const auto &p = z.passages[k];
            if (k) oss << ',';
            oss << "{\"to_id\":" << (p.a == static_cast<int>(z.id) ? p.b : p.a)
                << ",\"width_m\":" << p.width_m << ",\"chain_code\":[";
            for (size_t j=0; j<p.chain.size(); ++j) {
                if (j) oss << ',';
                oss << "{\"x\":" << p.chain[j].x << ",\"y\":" << p.chain[j].y << "}";
            }
            oss << "]}";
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

static std::vector<AgentZoneInfo> buildAgentZones(const std::vector<ZoneMask> &zones,
                                                  const mapping::ZoneGraph &graph,
                                                  const PDDLGenerator &gen,
                                                  int chain_method, const std::vector<ZonePortal> &portals)
{
    std::unordered_map<int, AgentZoneInfo> by_id;

    for (const auto &z : zones) {
        auto contour = extractLargestContour(z.mask, chain_method);
        for (auto &p : contour) p += z.offset;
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

    for (const auto &p : portals) {
        by_id.at(p.a).passages.push_back(p);
        by_id.at(p.b).passages.push_back(p);
    }
    std::vector<AgentZoneInfo> out;
    out.reserve(by_id.size());
    for (auto &kv : by_id)
        out.push_back(std::move(kv.second));
    std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) { return a.id < b.id; });
    return out;
}

static std::string generatePddlFromMap(const cv::Mat1b &raw,
                                       const SegmenterConfig &cfg,
                                       const SegmentationParams &seg_params,
                                       const std::string &start_zone,
                                       const std::string &goal_zone,
                                       cv::Mat *vis_out = nullptr,
                                       std::vector<AgentZoneInfo> *agent_zones_out = nullptr,
                                       int chain_method = cv::CHAIN_APPROX_SIMPLE, double radius = 0.0)
{
    std::optional<PortalClearance> clearance;
    if (radius > 0) clearance.emplace(raw, mapInfo, radius);
    cv::Mat raw8u;
    raw.convertTo(raw8u, CV_8UC1);

    cv::Mat aligned;
    double alignmentAngle = MapPreprocessing::mapAlign(raw8u,
                                                       aligned,
                                                       cfg.alignmentConfig);
    if (aligned.empty())
        aligned = raw8u.clone();

    auto [rank, crop] = MapPreprocessing::generateDenoisedAlone(aligned,
                                                                cfg.denoiseConfig,
                                                                mapInfo.resolution);
    mapInfo = alignedCropMapInfo(mapInfo, alignmentAngle, crop.left,
                                 crop.top, rank.cols, rank.rows);
    LabelsInfo labels = computePipelineSeeds(rank, cfg.dilateConfig, seg_params);
    auto zones = segmentByGaussianThreshold(rank, labels, seg_params);
    cv::Mat1i segmentation = cv::Mat::zeros(rank.size(), CV_32S);
    for (const auto &z : zones)
        segmentation(z.bounds()).setTo(z.label, z.mask);

    ZoneGraph graph;
    std::vector<ZonePortal> portals;
    buildGraph(graph, zones, segmentation, mapInfo, labels.centroids,
               clearance ? &*clearance : nullptr, &portals);

    if (vis_out) {
        *vis_out = renderZonesOverlay(zones, aligned, crop, 0.65);
        mapping::drawZoneGraphOnMap(graph, *vis_out, mapInfo);
    }

    PDDLGenerator gen(graph);

    if (agent_zones_out) {
        *agent_zones_out = buildAgentZones(zones, graph, gen, chain_method, portals);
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
        map_topic_  = this->declare_parameter("map_topic", std::string("/map"));
        pddl_topic_ = this->declare_parameter("pddl_topic", std::string("/pddl/map"));
        segmentation_topic_ = this->declare_parameter("segmentation_topic", std::string("/mapannotator/segmentation"));
        rc_agent_topic_ = this->declare_parameter("rc_agent_topic", std::string("/mapannotator/rc_agent_zones"));

        config_.denoiseConfig.rankBinaryThreshold =
            this->declare_parameter("denoise.rank_binary_threshold", 0.2);
        config_.denoiseConfig.compOutMinAreaM2 =
            this->declare_parameter("denoise.comp_out_min_area_m2", 0.0);
        config_.denoiseConfig.compInMinAreaM2 =
            this->declare_parameter("denoise.comp_in_min_area_m2", 0.0);
        config_.dilateConfig.kernelSize =
            this->declare_parameter("dilate.kernel_size", 3);
        config_.dilateConfig.iterations =
            this->declare_parameter("dilate.iterations", 1);
        config_.alignmentConfig.enable =
            this->declare_parameter("alignment.enable", true);

        seg_params_.maxIter = this->declare_parameter("segmentation.max_iter", 50);
        seg_params_.sigmaStep = this->declare_parameter("segmentation.sigma_step", 0.5);
        seg_params_.threshold = this->declare_parameter("segmentation.threshold", 0.5);
        seg_params_.seedClearancePx =
            this->declare_parameter("segmentation.seed_clearance_px", 0.0);
        chain_approx_method_ =
            parseChainMethod(this->declare_parameter("zones.chain_approx_method",
                                                     std::string("simple")),
                             this->get_logger());
        seed_clearance_m_ =
            this->declare_parameter("segmentation.seed_clearance_m", 0.0);

        portal_radius_ = this->declare_parameter("zones.portal_radius_m", 0.0);
        start_zone_ = this->declare_parameter("start_zone", std::string("ROBOT_CUR_ZONE"));
        goal_zone_  = this->declare_parameter("goal_zone", std::string("ROBOT_GOAL_ZONE"));

        map_sub_ = this->create_subscription<nav_msgs::msg::OccupancyGrid>(
            map_topic_, 1, std::bind(&MapAnnotatorNode::mapCallback, this, _1));
        pddl_pub_ = this->create_publisher<std_msgs::msg::String>(pddl_topic_, 10);
        segmentation_pub_ = this->create_publisher<sensor_msgs::msg::Image>(segmentation_topic_, 10);
        rc_agent_pub_ = this->create_publisher<std_msgs::msg::String>(rc_agent_topic_, 10);
    }

private:
    void mapCallback(const nav_msgs::msg::OccupancyGrid::SharedPtr msg)
    {
        if (!msg->info.width || !msg->info.height ||
            msg->data.size() != static_cast<size_t>(msg->info.width) * msg->info.height ||
            !std::isfinite(msg->info.resolution) || msg->info.resolution <= 0) {
            RCLCPP_ERROR(this->get_logger(), "Invalid occupancy grid dimensions or resolution");
            return;
        }
        const bool want_image = !isHeadlessMode() || segmentation_pub_->get_subscription_count() > 0;
        // Replay results for late subscribers without segmenting an unchanged grid.
        if (previous_ && (!want_image || !cached_image_.data.empty()) && previous_->header.frame_id == msg->header.frame_id &&
            previous_->info.origin == msg->info.origin &&
            previous_->info.resolution == msg->info.resolution &&
            previous_->info.width == msg->info.width && previous_->info.height == msg->info.height &&
            previous_->data == msg->data) {
            publishResults(msg);
            return;
        }
        cv::Mat1b map(msg->info.height, msg->info.width);
        for (size_t y = 0; y < msg->info.height; ++y)
        {
            for (size_t x = 0; x < msg->info.width; ++x)
            {
                int8_t v = msg->data[y * msg->info.width + x];
                uint8_t val = (v == 0) ? 255 : 0; // treat unknown as obstacle
                map.at<uint8_t>(msg->info.height - 1 - y, x) = val;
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

        cv::Mat vis;
        std::vector<AgentZoneInfo> agent_zones;
        std::string pddl;
        try {
            pddl = generatePddlFromMap(map, config_, seg_params_, start_zone_,
                                        goal_zone_, want_image ? &vis : nullptr, &agent_zones, chain_approx_method_, portal_radius_);
        } catch (const std::exception& e) {
            RCLCPP_ERROR(this->get_logger(), "Map segmentation failed: %s", e.what());
            return;
        }

        cached_pddl_.data = std::move(pddl);
        cached_image_ = sensor_msgs::msg::Image{};
        if (!vis.empty()) {
            if (!isHeadlessMode()) cv::imshow("segmented", vis);
            cv::Mat rgb;
            cv::cvtColor(vis, rgb, cv::COLOR_BGR2RGB);
            cached_image_.height = rgb.rows;
            cached_image_.width = rgb.cols;
            cached_image_.encoding = "rgb8";
            cached_image_.step = static_cast<uint32_t>(rgb.step);
            cached_image_.data.assign(rgb.datastart, rgb.dataend);
        }
        cached_zones_.data = serializeAgentZones(agent_zones);
        previous_ = msg;
        publishResults(msg);
    }

    void publishResults(const nav_msgs::msg::OccupancyGrid::SharedPtr &msg)
    {
        pddl_pub_->publish(cached_pddl_);
        rc_agent_pub_->publish(cached_zones_);
        if (!cached_image_.data.empty() && segmentation_pub_->get_subscription_count()) {
            cached_image_.header = msg->header;
            segmentation_pub_->publish(cached_image_);
        }
    }

    double portal_radius_{0};
    nav_msgs::msg::OccupancyGrid::ConstSharedPtr previous_;
    std_msgs::msg::String cached_pddl_, cached_zones_;
    sensor_msgs::msg::Image cached_image_;
    rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pddl_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr segmentation_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr rc_agent_pub_;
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
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<MapAnnotatorNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
