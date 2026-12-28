#include "../map_processing.hpp"
#include "zone_graph_dot.hpp"
#include "zone_graph_draw.hpp"
#include "../segmentation/zone_adjacency.hpp"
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
                const std::unordered_map<int, cv::Point> &centroids, tracking::Tracker* tracker, bool graphFiles) {
  auto add = [&](ZoneId id, ZoneType t, cv::Point2d c, double area,
                 double perimeter) {
    graphOut.addNode(id, t, area, perimeter, c,
                               {{{c.x - 0.5, c.y - 0.5},
                                 {c.x + 0.5, c.y - 0.5},
                                 {c.x + 0.5, c.y + 0.5},
                                 {c.x - 0.5, c.y + 0.5}}});
  };

  std::unordered_map<int, std::vector<int>> zoneGraph =
      zone_adjacency::fromRuns(zones, cv::Size(mapParams.width, mapParams.height), true);

  // Assume map resolution is 5 cm per pixel ⇒ area per pixel = 0.05 × 0.05 m².
  const double kAreaPerPixel = tracker ? mapParams.resolution * mapParams.resolution : 0.05 * 0.05;

  auto zoneIndex = buildZoneIndex(zones);

  // Создаем ноды графа
  for (auto centroid : centroids) {
    // размещаем вершины (координаты в «метрах»)
    add(centroid.first, ZoneType{}, pixelToWorld(centroid.second, mapParams),
        (zoneIndex[centroid.first] ? zoneIndex[centroid.first]->area() * kAreaPerPixel : 0.0), 10);

    // строим рёбра
    // std::cerr << "Zone " << std::to_string(centroid.first) << centroid.second
              // << " neighbours:";
    for (auto neighbour : zoneGraph[centroid.first]) {
      // std::cerr << ' ' << neighbour;
      graphOut.connectZones(centroid.first, neighbour, 1.4);
    }
    // std::cerr << '\n';
  }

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
