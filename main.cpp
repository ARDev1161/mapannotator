#include <cstdlib>
#include <iostream>
#include <tuple>
#include <fstream>
#include <string>
#include <filesystem>
#include <opencv2/opencv.hpp>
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
#include "map_pipeline.hpp"
#include "mapgraph/observed_free.hpp"
#include "tracking/geometry.hpp"
#include "tracking/enclosures.hpp"
#include "tracking/snapshot.hpp"
#include "visualization.hpp"
#include "unknown_preview.hpp"
#include "map_input.hpp"
#include "map_geometry.hpp"
#include "disconnected_rooms.hpp"
#include "zone_filters/zone_filters.hpp"

using namespace mapping;

int main(int argc, char** argv) try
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
    double graphMinPassageWidthM = 0.0;

    // Загружаем YAML-конфигурацию
    YAML::Node config;
    try {
        config = YAML::LoadFile(configFile);
    } catch(const std::exception &e) {
        std::cerr << "Failed to load config file: " << e.what() << std::endl;
        return 1;
    }
    std::cout << "Loaded config from: " << configFile << std::endl;

    // Quality instrumentation explicitly requests graph artifacts for parity
    // reports. Production runs create standalone graph files only on opt-in.
#ifdef MAPANNOTATOR_QUALITY_TRACE
    constexpr bool defaultGraphFiles = true;
#else
    constexpr bool defaultGraphFiles = false;
#endif
    const bool graphFiles = config["diagnostics"] ?
        config["diagnostics"]["graph_files"].as<bool>(defaultGraphFiles) : defaultGraphFiles;
    // The standalone image tool preserves its visual output by default;
    // use false for production/batch processing of very large maps.
    const bool overlay = config["diagnostics"] ?
        config["diagnostics"]["overlay"].as<bool>(true) : true;

    tracking::Snapshot state;
    tracking::Snapshot* snapshot = nullptr;
    if (auto options = config["tracking"]) {
        if (options["enabled"].as<bool>(false)) {
            state.mapId = options["map_id"].as<std::string>();
            state.path = options["path"].as<std::string>();
            state.load();
            snapshot = &state;
        }
    }
    // Optional zone filters (config: zone_filters: {enabled: [...], <filter>: {...}}).
    const auto zoneFilters = zone_filters::Pipeline::fromYaml(config["zone_filters"]);

    if (config["segmentation"])
    {
        auto segNode = config["segmentation"];
        if (segNode["method"]) validateSegmentationMethod(segNode["method"].as<std::string>());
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

    if (const auto g=config["graph"]; g && g["min_passage_width_m"])
        graphMinPassageWidthM = g["min_passage_width_m"].as<double>();
    else if (const auto robot=config["robot"]; robot) {
        if (robot["diameter"]) graphMinPassageWidthM=robot["diameter"].as<double>();
        else if (robot["radius"]) graphMinPassageWidthM=2.*robot["radius"].as<double>();
    }
    if (!std::isfinite(graphMinPassageWidthM) || graphMinPassageWidthM < 0.)
        throw std::invalid_argument("invalid graph.min_passage_width_m");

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
                    std::cerr << "Invalid map metadata: origin needs x, y and yaw" << std::endl;
                    return 1;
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
            std::cerr << "Invalid map metadata: " << e.what() << std::endl;
            return 1;
        }
    } else {
        std::cout << "Map YAML file not found (" << mapYamlFile << "); origin remains unchanged." << std::endl;
    }

    // Если не удалось загрузить map.yaml, используем значения по умолчанию для origin
    if(!mapYamlLoaded || map_origin.size() < 3) {
        map_origin = {0.0, 0.0, 0.0};
    }

    if (!map_input::validMetadata(resolution,map_origin[0],map_origin[1],map_origin[2])) {
        std::cerr << "Invalid map metadata: resolution or origin" << std::endl;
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
    MapInfo mapInfo{};
    mapInfo.resolution = resolution;
    mapInfo.originX = map_origin[0];
    mapInfo.originY = map_origin[1];
    mapInfo.theta = map_origin[2];
    mapInfo.height = raw.rows;
    mapInfo.width = raw.cols;

    if (seedClearancePx <= 0.0 && seedClearanceMeters > 0.0 && mapInfo.resolution > 0.0)
        seedClearancePx = seedClearanceMeters / mapInfo.resolution;

    // imread(IMREAD_GRAYSCALE) already returns an 8-bit raster.
    cv::Mat raw8u = raw; // read-only alias; release header once consumers finish

    // выравнивание карты(поворот)
    cv::Mat aligned;
    if (std::getenv("MAPANNOTATOR_NO_ALIGN")) segmenterConfig.alignmentConfig.enable = false;
    double alignmentAngle = map_pipeline::alignInput(raw8u,
                                                       segmenterConfig.alignmentConfig,
                                                       aligned);
    // Full raw-raster frame; recoverEnclosures below works on the unrotated map.
    const auto sourceMap = mapInfo;
    const mapping::ObservedFree observedRaw(cv::Mat1b(raw8u),250);

    showMatDebug("aligned Map", aligned);

    // Этап денойзинга
    std::optional<CompressedGray> compactOriginal;
    cv::Mat rank;
    Segmentation::CropInfo cropInfo;
    bool ownedPreprocessing=false;
#if !defined(MAPANNOTATOR_QUALITY_TRACE) && !defined(SHOW_DEBUG_IMAGES)
    if (!overlay && zoneFilters.empty() && !snapshot && alignmentAngle==0.
        && aligned.total()>=4U*1024U*1024U) {
        compactOriginal=CompressedGray::build(cv::Mat1b(aligned));
        if(compactOriginal && compactOriginal->mixed()) {
            cv::Mat1b owned=aligned;
            aligned.release();raw8u.release();raw.release();
            std::tie(rank,cropInfo)=MapPreprocessing::generateDenoisedOwned(
                std::move(owned),*compactOriginal,segmenterConfig.denoiseConfig,mapInfo.resolution);
            ownedPreprocessing=true;
        } else compactOriginal.reset();
    }
#elif defined(MAPANNOTATOR_QUALITY_TRACE)
    // Observe the owned algorithm independently while quality tracing retains
    // the source for inverse transforms and other diagnostic output.
    if(std::getenv("MAPANNOTATOR_TEST_OWNED_PREP")) {
        compactOriginal=CompressedGray::build(cv::Mat1b(aligned),aligned.total()*4);
        if(compactOriginal&&compactOriginal->mixed()) {
            std::tie(rank,cropInfo)=MapPreprocessing::generateDenoisedOwned(
                cv::Mat1b(aligned.clone()),*compactOriginal,segmenterConfig.denoiseConfig,mapInfo.resolution);
            ownedPreprocessing=true;
        }
        compactOriginal.reset();
    }
#endif
    if(!ownedPreprocessing)
        std::tie(rank,cropInfo)=MapPreprocessing::generateDenoisedAlone(aligned,
                                      segmenterConfig.denoiseConfig,mapInfo.resolution);
#if defined(SHOW_DEBUG_IMAGES) || defined(MAPANNOTATOR_QUALITY_TRACE)
    cv::Mat out;
    rank.convertTo(out, CV_8U, 255);
    showMatDebug("Denoised Map", out);
#endif

    // Настройка параметров сегментации
    SegmentationParams segParams;
    segParams.seedClearancePx = seedClearancePx;

    const char *method = std::getenv("MAPANNOTATOR_METHOD");
    validateSegmentationMethod(method ? method : "clearance");
    segParams.resolution = mapInfo.resolution;

    cv::Mat1b unknown; // allocated only for outputs/filters that consume it
    LabelsInfo labels;
    std::vector<ZoneMask> zones;
    // Separate, fully observed rooms: the crop keeps only the largest one,
    // so recover the others first (a no-op on ordinary maps).
    std::optional<disconnected_rooms::Recovery> detached;
    if(compactOriginal) {
        // Recovery immediately rejects nonrectangular/incomplete stock
        // regions. Decode the source only for the same exceptional check.
        if(!rank.empty() && size_t(cv::countNonZero(rank))==rank.total())
            detached=disconnected_rooms::recover((*compactOriginal)(cv::Rect(0,0,compactOriginal->cols,compactOriginal->rows)),
                cv::Mat1b{},rank,{cropInfo.left,cropInfo.top,rank.cols,rank.rows},alignmentAngle,
                mapInfo.resolution,segmenterConfig.denoiseConfig.compInMinAreaM2,segParams,true);
        compactOriginal.reset();
    }else detached=disconnected_rooms::recover(raw8u, cv::Mat1b{}, rank,
              {cropInfo.left, cropInfo.top, rank.cols, rank.rows}, alignmentAngle,
              mapInfo.resolution, segmenterConfig.denoiseConfig.compInMinAreaM2, segParams, true);
#if !defined(MAPANNOTATOR_QUALITY_TRACE) && !defined(SHOW_DEBUG_IMAGES)
    // Segmentation itself uses only rank. Keep source pixels only for
    // requested visual output, geometry filters or tracking recovery.
    if (!overlay && zoneFilters.empty() && !snapshot) {
        aligned.release();
        raw8u.release();
        raw.release();
    }
#endif
    cv::Size segmentationSize=rank.size();
    if (detached) {
        cropInfo = detached->crop;
        rank = std::move(detached->rank);
        segmentationSize=rank.size();
        labels = std::move(detached->labels);
        zones = std::move(detached->zones);
#if defined(SHOW_DEBUG_IMAGES) || defined(MAPANNOTATOR_QUALITY_TRACE)
        rank.convertTo(out, CV_8U, 255);
#endif
    } else {
#if defined(MAPANNOTATOR_QUALITY_TRACE)
        // Test the packed algorithm even when quality instrumentation keeps
        // the original rank for its independent raster/graph observations.
        if (std::getenv("MAPANNOTATOR_TEST_PACKED"))
            zones=segmentByNormalizedClearancePacked(cv::Mat1b(rank),labels,segParams);
        else
#endif
#if !defined(MAPANNOTATOR_QUALITY_TRACE) && !defined(SHOW_DEBUG_IMAGES)
        if (!overlay && zoneFilters.empty() && !snapshot && rank.total()>=1024U*1024U) {
            cv::Mat1b owned=rank;
            rank.release();
            zones=segmentByNormalizedClearancePacked(std::move(owned),labels,segParams);
        } else
#endif
        zones = segmentByNormalizedClearance(rank, labels, segParams);
    }
    if (!zoneFilters.empty()) {
        unknown = unknown_preview::pgmMask(raw8u);
        const auto ctx = zone_filters::Context::fromMap(cv::Mat1b(raw8u >= 250), unknown, alignmentAngle,
            {cropInfo.left, cropInfo.top, rank.cols, rank.rows}, mapInfo.resolution);
        for (const auto& r : zoneFilters.apply(zones, labels, ctx))
            std::cout << "[info] zone " << r.label << " removed by " << r.filter << ": " << r.why << std::endl;
    }
    mapInfo = map_pipeline::finalizeZoneGeometry(
        sourceMap, alignmentAngle, segmentationSize, cropInfo, raw,
        [&]() -> cv::Mat1b { return (raw > 65) & (raw < 250); },
        rank, labels, zones, snapshot != nullptr,
        segmenterConfig.denoiseConfig.compInMinAreaM2, seedClearancePx, 0, true);

    if (snapshot)
        tracking::relabel(snapshot->tracker, mapInfo, rank, zones, labels);

    // Генерация графа связности зон
    ZoneGraph graph;
    const mapping::ObservedView observed(observedRaw, alignmentAngle, {cropInfo.left,cropInfo.top});
    buildGraph(graph, zones, mapInfo, labels.centroids, observed, graphMinPassageWidthM,
               snapshot ? &snapshot->tracker : nullptr, graphFiles);

    if (overlay) {
        if (unknown.empty()) unknown = unknown_preview::pgmMask(raw8u);
        // Отрисовка графа связности поверх кадрированного/выравненного изображения
        cv::Mat vis;
        map_pipeline::renderAnnotatedOverlay(zones, graph, mapInfo, aligned,
                                             unknown, alignmentAngle, cropInfo, vis);

        cv::imwrite("segmentation_overlay.png", vis);
        if(!isHeadlessMode())
        {
            cv::imshow("segmented", vis);
        }

    }

    if (snapshot) snapshot->save();
    PDDLGenerator gen(graph, snapshot != nullptr);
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
catch (const std::exception& e) {
    std::cerr << "Map processing failed: " << e.what() << std::endl;
    return 1;
}
