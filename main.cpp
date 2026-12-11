#include <iostream>
#include <fstream>
#include <string>
#include <filesystem>
#include <optional>
#include <opencv2/opencv.hpp>
#include <opencv2/ximgproc.hpp>
#include "yaml-cpp/yaml.h"

#include "mapgraph/zonegraph.hpp"
#include "mapgraph/zone_graph_dot.hpp"
#include "mapgraph/zone_graph_draw.hpp"
#include "preparing/mappreprocessing.hpp"
#include "segmentation/segmentation.hpp"
#include "segmentation/labelmapping.hpp"
#include "segmentation/endpoints.h"
#include "segmentation/zoneclassifier.h"
#include "pddl/pddlgenerator.h"
#include "config.hpp"
#include "utils.hpp"
#include "map_processing.hpp"
#include "visualization.hpp"

using namespace mapping;

int main(int argc, char** argv)
{
    if(argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <map.pgm> [config.yaml]" << std::endl;
        return 1;
    }

    SegmenterConfig segmenterConfig;

    std::string pgmFile = argv[1];
    // Если передан файл конфигурации, используем его, иначе "default.yml"
    std::string configFile = (argc >= 3) ? argv[2] : "default.yml";

    double seedClearanceMeters = 0.0;
    double seedClearancePx = 0.0;

    // Загружаем YAML-конфигурацию
    YAML::Node config;
    try {
        config = YAML::LoadFile(configFile);
    } catch(const std::exception &e) {
        std::cerr << "Failed to load config file: " << e.what() << std::endl;
        return 1;
    }
    std::cout << "Loaded config from: " << configFile << std::endl;

    if (config["alignment"] && config["alignment"]["enable"])
        segmenterConfig.alignmentConfig.enable = config["alignment"]["enable"].as<bool>();
    if (config["denoise"]) {
        auto d = config["denoise"];
        if (d["rank_binary_threshold"]) segmenterConfig.denoiseConfig.rankBinaryThreshold = d["rank_binary_threshold"].as<double>();
        if (d["comp_out_min_area_m2"]) segmenterConfig.denoiseConfig.compOutMinAreaM2 = d["comp_out_min_area_m2"].as<double>();
        if (d["comp_in_min_area_m2"]) segmenterConfig.denoiseConfig.compInMinAreaM2 = d["comp_in_min_area_m2"].as<double>();
    }
    if (config["dilate"]) {
        auto d = config["dilate"];
        if (d["kernel_size"]) segmenterConfig.dilateConfig.kernelSize = d["kernel_size"].as<int>();
        if (d["iterations"]) segmenterConfig.dilateConfig.iterations = d["iterations"].as<int>();
    }
    if (config["segmentation"])
    {
        auto segNode = config["segmentation"];
        if (segNode["seed_clearance_px"])
            seedClearancePx = segNode["seed_clearance_px"].as<double>();
        if (segNode["seed_clearance_m"])
            seedClearanceMeters = segNode["seed_clearance_m"].as<double>();
    }
    if (seedClearanceMeters <= 0.0 && config["robot"])
    {
        auto robotNode = config["robot"];
        if (robotNode["radius"])
            seedClearanceMeters = robotNode["radius"].as<double>();
        else if (robotNode["diameter"])
            seedClearanceMeters = 0.5 * robotNode["diameter"].as<double>();
    }

    // Определяем имя map.yaml: то же, что и pgmFile, только с расширением .yaml
    std::string mapYamlFile = pgmFile.substr(0, pgmFile.find_last_of('.')) + ".yaml";
    bool mapYamlLoaded = false;
    std::vector<double> map_origin; // ожидается вектор из 3 элементов: [x, y, theta]
    double resolution = 0.1;         // значение по умолчанию (метров на пиксель)

    if (std::filesystem::exists(mapYamlFile)) {
        try {
            YAML::Node map_yaml = YAML::LoadFile(mapYamlFile);
            std::cout << "Loaded map YAML from: " << mapYamlFile << std::endl;
            if (map_yaml["origin"]) {
                map_origin = map_yaml["origin"].as<std::vector<double>>();
                if(map_origin.size() < 3) {
                    std::cerr << "Map YAML 'origin' field has insufficient elements (expected at least 3)." << std::endl;
                } else {
                    std::cout << "Map origin: x = " << map_origin[0]
                              << ", y = " << map_origin[1]
                              << ", theta = " << map_origin[2] << std::endl;
                }
            } else {
                std::cout << "No origin information in map YAML; origin remains unchanged." << std::endl;
            }
            if (map_yaml["resolution"]) {
                resolution = map_yaml["resolution"].as<double>();
                std::cout << "Map resolution: " << resolution << " meters/pixel" << std::endl;
            } else {
                std::cout << "No resolution information in map YAML; using default: " << resolution << std::endl;
            }
            mapYamlLoaded = true;
        } catch (const std::exception &e) {
            std::cerr << "Error loading map YAML: " << e.what() << std::endl;
        }
    } else {
        std::cout << "Map YAML file not found (" << mapYamlFile << "); origin remains unchanged." << std::endl;
    }

    // Если не удалось загрузить map.yaml, используем значения по умолчанию для origin
    if(!mapYamlLoaded || map_origin.size() < 3) {
        map_origin = {0.0, 0.0, 0.0};
    }

    if (!std::isfinite(resolution) || resolution <= 0 ||
        !std::all_of(map_origin.begin(), map_origin.end(), [](double v){ return std::isfinite(v); })) {
        std::cerr << "Invalid map metadata" << std::endl;
        return 1;
    }

    // Загружаем карту (PGM) в оттенках серого
    cv::Mat raw = cv::imread(pgmFile, cv::IMREAD_GRAYSCALE);
    if(raw.empty()){
        std::cerr << "Failed to load image from: " << pgmFile << std::endl;
        return 1;
    }
    std::cout << "Loaded image: " << pgmFile << " (size: " << raw.cols << "x" << raw.rows << ")" << std::endl;

    showMatDebug("Raw Map", raw);

    // Заполнение структуры MapInfo
    mapInfo.resolution = resolution;
    mapInfo.originX = map_origin[0];
    mapInfo.originY = map_origin[1];
    mapInfo.theta = map_origin[2];
    mapInfo.height = raw.rows;
    mapInfo.width = raw.cols;

    if (seedClearancePx <= 0.0 && seedClearanceMeters > 0.0 && mapInfo.resolution > 0.0)
        seedClearancePx = seedClearanceMeters / mapInfo.resolution;

    cv::Mat raw8u;
    raw.convertTo(raw8u, CV_8UC1);

    std::optional<PortalClearance> portalClearance;
    try {
        if (config["portals"] && config["portals"]["clearance_radius_m"]) {
            const double radius = config["portals"]["clearance_radius_m"].as<double>();
            if (!std::isfinite(radius) || radius <= 0) {
                std::cerr << "portals.clearance_radius_m must be finite and positive" << std::endl;
                return 1;
            }
            portalClearance.emplace(cv::Mat1b(raw8u), mapInfo, radius);
        }
    } catch (const std::exception &e) {
        std::cerr << "Invalid portal profile: " << e.what() << std::endl;
        return 1;
    }

    // выравнивание карты(поворот)
    cv::Mat aligned;
    double alignmentAngle = MapPreprocessing::mapAlign(raw8u,
                                                       aligned,
                                                       segmenterConfig.alignmentConfig);

    if (aligned.empty())
        aligned = raw8u.clone();
    showMatDebug("aligned Map", aligned);

    // Этап денойзинга
    cv::Mat out;
    auto [rank, cropInfo] = MapPreprocessing::generateDenoisedAlone(aligned,
                                                                    segmenterConfig.denoiseConfig,
                                                                    mapInfo.resolution);
    mapInfo = alignedCropMapInfo(mapInfo, alignmentAngle, cropInfo.left,
                                 cropInfo.top, rank.cols, rank.rows);
    rank.convertTo(out, CV_8U, 255);
    showMatDebug("Denoised Map", out);

    // Настройка параметров сегментации
    SegmentationParams segParams;
    segParams.maxIter = 50;
    segParams.sigmaStep = 0.5;
    segParams.threshold = 0.5;
    segParams.seedClearancePx = seedClearancePx;

    if (config["segmentation"]) {
        auto s = config["segmentation"];
        if (s["max_iter"]) segParams.maxIter = s["max_iter"].as<int>();
        if (s["sigma_step"]) segParams.sigmaStep = s["sigma_step"].as<double>();
        if (s["threshold"]) segParams.threshold = s["threshold"].as<double>();
    }

    // Shared seed generation; segment the full free mask, not the eroded mask.
    LabelsInfo labels = computePipelineSeeds(rank, segmenterConfig.dilateConfig, segParams);

    // Этап сегментации
    auto zones = segmentByGaussianThreshold(rank, labels, segParams);

    // Создание матрицы зон
    cv::Mat1i segmentation = cv::Mat::zeros(rank.size(), CV_32S);
    for (const auto &z : zones) {
        segmentation.setTo(z.label, z.mask);
    }

    // Генерация графа связности зон
    ZoneGraph graph;
    if (portalClearance)
        buildGraph(graph, zones, segmentation, mapInfo, labels.centroids, &*portalClearance);
    else
        buildGraph(graph, zones, segmentation, mapInfo, labels.centroids);

    // Отрисовка графа связности поверх кадрированного/выравненного изображения
    cv::Mat vis = renderZonesOverlay(zones, aligned, cropInfo, 0.65);
    mapping::drawZoneGraphOnMap(graph, vis, mapInfo);

    cv::imwrite("segmentation_overlay.png", vis);
    if(!isHeadlessMode())
    {
        cv::imshow("segmented", vis);
    }

    PDDLGenerator gen(graph);
    std::cerr << "\(define \(problem PROBLEM_NAME)\n"
              << "  \(:domain DOMAIN_NAME)\n"
              << gen.objects()
              << gen.init("ROBOT_CUR_ZONE")
              << gen.goal("ROBOT_GOAL_ZONE")
              << ")\n";

//    std::ofstream pddlOut("problem_auto.pddl");
    //    out << "(define (problem demo)\n";
    //    out << "  (:domain floorplan_navigation)\n";
    //    out << gen.objects();
    //    out << gen.init("zone_1");
    //    out << gen.goal("zone_15");
    //    out << ")\n";

    if(!isHeadlessMode())
    {
        std::cout << "Press any key to exit..." << std::endl;
        cv::waitKey(0);
    }
}
