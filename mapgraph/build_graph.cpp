#include "../map_processing.hpp"
#include "zone_graph_dot.hpp"
#include "zone_graph_draw.hpp"
#include "rle_zone_geometry.hpp"
#include "rle_portals.hpp"
#include "../segmentation/zoneclassifier.h"
#include "../utils.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace mapping;

//--------------------------------------------------------------------------
//  buildZoneIndex()
//--------------------------------------------------------------------------
static std::unordered_map<int, const ZoneMask *>
buildZoneIndex(const std::vector<ZoneMask> &zones) {
  std::unordered_map<int, const ZoneMask *> index;
  index.reserve(zones.size());

  for (const auto &z : zones)
    index.emplace(z.label, &z);

  return index;
}

//--------------------------------------------------------------------------
//  annotateGraph()
//--------------------------------------------------------------------------
static void annotateGraph(ZoneGraph &graph, const std::string &rulefile, tracking::Tracker* tracker) {
  static ZoneClassifier clf{rulefile};

  for (auto &node : graph.allNodes()) {
    ZoneFeatures f = node->features();
    ZoneType t = clf.classify(f);

    if (tracker) {
      auto& track = tracker->tracks.at(static_cast<int>(node->id()));
      auto path = track.observeType(t.path());
      if (!track.manualType.empty()) path = track.manualType;
      if (path != t.path()) {
        t = clf.resolve(path);
        if (!t.info && path != "Unknown")
          throw std::runtime_error("Unknown zone type: " + path);
      }
    }
    node->setType(t);
    // std::cerr << "Zone #" << node->id() << " → " << t.path() << '\n';
  }
}

//--------------------------------------------------------------------------
//  buildGraph()
//--------------------------------------------------------------------------
void buildGraph(ZoneGraph &graphOut, const std::vector<ZoneMask> &zones,
                const MapInfo &mapParams,
                const std::unordered_map<int, cv::Point> &centroids,
                const ObservedView& observed, double minPassageWidthM,
                tracking::Tracker* tracker, bool graphFiles) {
  auto zoneIndex = buildZoneIndex(zones);
  for (const auto& [id,centroid] : centroids) {
    const auto it=zoneIndex.find(id);
    if(it==zoneIndex.end()) throw std::runtime_error("centroid without zone mask");
    auto geometry=rle_zone_geometry::measure(*it->second,mapParams);
    auto node=graphOut.addNode(id,ZoneType{},geometry.area_m2,geometry.perimeter_m,
        pixelToWorld(centroid,mapParams),std::move(geometry.rings),
        AABB{geometry.min,geometry.max});
    node->setAspectRatio(geometry.aspect_ratio);
    node->setOrientedDimensions(geometry.length_m,geometry.width_m,geometry.major_axis);
  }
  // Process each measured portal once; equal-width openings are distinct.
  for(const auto& portal:rle_portals::measure(zones,mapParams,observed,minPassageWidthM))
    graphOut.connectZones(portal.a,portal.b,portal.width_m,portal.chain_code);

  auto locateRules = []() -> std::string {
    namespace fs = std::filesystem;
    if (const char *env = std::getenv("MAPANNOTATOR_RULES_PATH")) {
      fs::path env_path(env);
      if (fs::exists(env_path))
        return env_path.string();
    }
    const std::vector<fs::path> candidates = {
        fs::path("config") / "rules.yaml", fs::path("../config") / "rules.yaml",
        fs::path("share") / "mapannotator" / "config" / "rules.yaml"};
    for (const auto &p : candidates) {
      if (fs::exists(p))
        return p.string();
    }
    if (const char *ament_prefix = std::getenv("AMENT_PREFIX_PATH")) {
      std::string prefixes(ament_prefix);
      size_t start = 0;
      while (start <= prefixes.size()) {
        size_t end = prefixes.find(':', start);
        std::string prefix = prefixes.substr(start, end - start);
        if (!prefix.empty()) {
          fs::path candidate = fs::path(prefix) / "share" / "mapannotator" / "config" / "rules.yaml";
          if (fs::exists(candidate))
            return candidate.string();
        }
        if (end == std::string::npos)
          break;
        start = end + 1;
      }
    }
    return (fs::path("config") / "rules.yaml").string();
  };

  annotateGraph(graphOut, locateRules(), tracker);
  if (!graphFiles) return;

  /* ---------- DOT‑файл ----------------------------------------------- */
  std::ofstream dot("graph.dot");
  writeDot(graphOut, dot);

  /* ---------- Быстрый предварительный просмотр (OpenCV) -------------- */
  cv::Mat img;
  drawZoneGraph(graphOut, img, 50.0 /*px/м*/, 7 /*радиус*/,
                true /*подписи ширины*/, false /*invertY*/,
                4000 /*max canvas px*/);
  showMatDebug("Floor‑Plan Graph", img);
  cv::imwrite("graph_preview.png", img);
}
