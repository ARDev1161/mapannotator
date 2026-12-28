#include "map_processing.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <opencv2/ximgproc.hpp>
#include <optional>
#include <queue>
#include <string>
#include <unordered_set>

#include "mapgraph/zone_graph_dot.hpp"
#include "mapgraph/zone_graph_draw.hpp"
#include "segmentation/endpoints.h"
#include "segmentation/clearance_growth.hpp"
#include "segmentation/component_roi.hpp"
#include "segmentation/zoneclassifier.h"
#include "utils.hpp"

using namespace mapping;

cv::Mat1b extendWallsUntilHit(const cv::Mat1b &wallFreeMap) {
  CV_Assert(!wallFreeMap.empty() && wallFreeMap.type() == CV_8UC1);

  cv::Mat1b wallMask;
  cv::compare(wallFreeMap, 0, wallMask, cv::CMP_EQ); // 255 там, где стена

  // Скелет стены
  cv::Mat1b skeleton = getSkeletonMat(wallMask);

  // Будем дорисовывать на копии скелета: 255 — стена/скелет, 0 — фон
  cv::Mat1b result = skeleton.clone();

  // Концевые точки скелета
  std::vector<cv::Point> endpoints = findSkeletonEndpoints(skeleton);

  // Ищем прямые по скелету
  std::vector<cv::Vec4i> lines;
  cv::HoughLinesP(skeleton, lines, 1.0, CV_PI / 180.0,
                  8,   // accumulator threshold
                  4.0, // min line length
                  2.0  // max gap
  );

  // distance(endpoint, segment)
  auto pointToSegmentDist = [](const cv::Point &p, const cv::Point &a,
                               const cv::Point &b) {
    cv::Point2f ap = cv::Point2f(p - a);
    cv::Point2f ab = cv::Point2f(b - a);
    float ab2 = ab.dot(ab);
    if (ab2 < 1e-6f)
      return std::hypot(ap.x, ap.y);
    float t = std::clamp(ap.dot(ab) / ab2, 0.0f, 1.0f);
    cv::Point2f proj = cv::Point2f(a) + t * ab;
    return std::hypot(proj.x - p.x, proj.y - p.y);
  };

  // line_id -> endpoints, принадлежащие этому отрезку
  struct EndpointInfo {
    cv::Point point;
    float maxDistanceAlong = std::numeric_limits<float>::infinity();
  };
  std::unordered_map<int, std::vector<EndpointInfo>> lineEndpoints;
  const float kEndpointDist =
      1.5f; // насколько близко endpoint должен лежать к линии
  for (size_t i = 0; i < lines.size(); ++i) {
    cv::Point a(lines[i][0], lines[i][1]);
    cv::Point b(lines[i][2], lines[i][3]);
    for (const auto &ep : endpoints) {
      if (pointToSegmentDist(ep, a, b) <= kEndpointDist)
        lineEndpoints[(int)i].push_back({ep});
    }
  }

  // Направление для endpoint: продолжение линии за его пределы
  auto endpointDir = [&](const cv::Point &ep,
                         const cv::Vec4i &line) -> std::optional<cv::Point2f> {
    cv::Point p0(line[0], line[1]);
    cv::Point p1(line[2], line[3]);
    cv::Point2f dir = cv::Point2f(p1 - p0);
    float norm = std::hypot(dir.x, dir.y);
    if (norm < 1e-3f)
      return std::nullopt;
    dir *= 1.0f / norm;

    // endpoint ближе к p0 или p1 — идём «наружу» от этого конца
    float d0 = std::hypot((float)ep.x - p0.x, (float)ep.y - p0.y);
    float d1 = std::hypot((float)ep.x - p1.x, (float)ep.y - p1.y);
    if (d0 < d1)
      dir = cv::Point2f(p0 - p1) * (1.0f / norm); // наружу из p0
    else
      dir = cv::Point2f(p1 - p0) * (1.0f / norm); // наружу из p1
    return dir;
  };

  auto cross2d = [](const cv::Point2f &a, const cv::Point2f &b) {
    return a.x * b.y - a.y * b.x;
  };

  auto endpointIntersectionDistance =
      [&](int lineIdx, const EndpointInfo &info) -> float {
    auto dirOpt = endpointDir(info.point, lines[lineIdx]);
    if (!dirOpt)
      return std::numeric_limits<float>::infinity();

    cv::Point2f epPoint(info.point);
    cv::Point2f epDir = *dirOpt; // уже нормализовано

    cv::Point2f p0(lines[lineIdx][0], lines[lineIdx][1]);
    cv::Point2f p1(lines[lineIdx][2], lines[lineIdx][3]);
    cv::Point2f r = p1 - p0;
    if (std::hypot(r.x, r.y) < 1e-3f)
      return std::numeric_limits<float>::infinity();

    float best = std::numeric_limits<float>::infinity();

    for (size_t j = 0; j < lines.size(); ++j) {
      if ((int)j == lineIdx)
        continue;

      cv::Point2f q0(lines[j][0], lines[j][1]);
      cv::Point2f q1(lines[j][2], lines[j][3]);
      cv::Point2f s = q1 - q0;
      if (std::hypot(s.x, s.y) < 1e-3f)
        continue;

      float denom = cross2d(r, s);
      if (std::abs(denom) < 1e-4f)
        continue; // параллельные или слишком близко к этому

      cv::Point2f qmp = q0 - p0;
      float t = cross2d(qmp, s) / denom;
      cv::Point2f inter = p0 + t * r;

      float alongDir = (inter - epPoint).dot(epDir);
      if (alongDir <= 0.0f)
        continue; // пересечение позади роста

      if (alongDir < best)
        best = alongDir;
    }

    return best;
  };

  for (auto &[lineIdx, eps] : lineEndpoints) {
    for (auto &info : eps)
      info.maxDistanceAlong = endpointIntersectionDistance(lineIdx, info);
  }

  // Активные концы: растём синхронно на 1 пиксель за итерацию
  struct ActiveEndpoint {
    cv::Point2f pos;
    cv::Point2f dir;
    cv::Point2f start;
    float maxDistance;
    int lineIdx;
  };
  std::vector<ActiveEndpoint> active;
  for (size_t i = 0; i < lines.size(); ++i) {
    auto it = lineEndpoints.find((int)i);
    if (it == lineEndpoints.end() || it->second.empty())
      continue;
    for (const auto &epInfo : it->second) {
      auto dirOpt = endpointDir(epInfo.point, lines[i]);
      if (!dirOpt)
        continue;
      active.push_back({cv::Point2f(epInfo.point),
                        *dirOpt,
                        cv::Point2f(epInfo.point),
                        epInfo.maxDistanceAlong,
                        static_cast<int>(i)});
    }
  }

  const int maxSteps = result.rows + result.cols;
  for (int step = 0; step < maxSteps && !active.empty(); ++step) {
    std::vector<size_t> toRemove;
    toRemove.reserve(active.size());

    for (size_t idx = 0; idx < active.size(); ++idx) {
      auto &ae = active[idx];
      cv::Point2f next = ae.pos + ae.dir;
      float nextAlong = (next - ae.start).dot(ae.dir);
      if (nextAlong > ae.maxDistance + 1e-3f) {
        toRemove.push_back(idx);
        continue;
      }
      int x = cvRound(next.x);
      int y = cvRound(next.y);
      if (x < 0 || y < 0 || x >= result.cols || y >= result.rows) {
        toRemove.push_back(idx);
        continue;
      }

      if (result(y, x) == 0) {
        result(y, x) = 255; // рисуем 1 пиксель за итерацию
        ae.pos = next;
      } else {
        toRemove.push_back(idx); // упёрлись в белое
      }
    }

    if (!toRemove.empty()) {
      std::sort(toRemove.rbegin(), toRemove.rend());
      for (size_t idx : toRemove) {
        active[idx] = active.back();
        active.pop_back();
      }
    }
  }

  return result;
}

//--------------------------------------------------------------------------
//  buildZoneAdjacency()
//--------------------------------------------------------------------------
static std::unordered_map<int, std::vector<int>>
buildZoneAdjacency(const cv::Mat1i &zones, bool use8Connectivity = false) {
  CV_Assert(!zones.empty() && zones.type() == CV_32S);

  const cv::Size sz = zones.size();

  const std::vector<cv::Point> off4{{1, 0}, {0, 1}};
  const std::vector<cv::Point> off8{{1, 0}, {0, 1}, {1, 1}, {1, -1}};
  const auto &offs = use8Connectivity ? off8 : off4;

  std::unordered_map<int, std::unordered_set<int>> tmpAdj;

  for (int y = 0; y < sz.height; ++y) {
    const int *row = zones.ptr<int>(y);
    for (int x = 0; x < sz.width; ++x) {
      int lbl = row[x];
      if (lbl <= 0)
        continue; // фон

      for (const auto &d : offs) {
        int nx = x + d.x, ny = y + d.y;
        if ((unsigned)nx >= (unsigned)sz.width ||
            (unsigned)ny >= (unsigned)sz.height)
          continue;

        int nLbl = zones.at<int>(ny, nx);
        if (nLbl <= 0 || nLbl == lbl)
          continue; // тот же или фон

        tmpAdj[lbl].insert(nLbl);
        tmpAdj[nLbl].insert(lbl); // граф неориентированный
      }
    }
  }

  std::unordered_map<int, std::vector<int>> adjacency;
  adjacency.reserve(tmpAdj.size());

  for (auto &[lbl, set] : tmpAdj) {
    adjacency[lbl] = {set.begin(), set.end()};
    std::sort(adjacency[lbl].begin(), adjacency[lbl].end());
  }
  return adjacency;
}

static cv::Vec3b labelColor(int label) {
  cv::RNG rng(static_cast<uint64_t>(label) * 9781u + 13579u);
  return cv::Vec3b(rng.uniform(60, 255), rng.uniform(60, 255),
                   rng.uniform(60, 255));
}

cv::Mat renderZonesOverlay(const std::vector<ZoneMask> &zones,
                           const cv::Mat &baseImage,
                           const Segmentation::CropInfo &cropInfo,
                           double alpha) {
  CV_Assert(!baseImage.empty());

  const cv::Rect roi(cropInfo.left, cropInfo.top,
               baseImage.cols - cropInfo.left - cropInfo.right,
               baseImage.rows - cropInfo.top - cropInfo.bottom);
  CV_Assert(roi.width > 0 && roi.height > 0);
  // Convert only the visible crop; the input is never modified.
  cv::Mat roiView;
  if (baseImage.channels() == 1)
    cv::cvtColor(baseImage(roi), roiView, cv::COLOR_GRAY2BGR);
  else
    roiView = baseImage(roi);
  cv::Mat tinted = roiView.clone();

  cv::Mat3b tintedImage = tinted;
  for (const auto &zone : zones)
    zone.paint(tintedImage, labelColor(zone.label));

  alpha = std::clamp(alpha, 0.0, 1.0);
  cv::addWeighted(roiView, 1.0 - alpha, tinted, alpha, 0.0, tinted);
  return tinted;
}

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
                const cv::Mat1i &zonesMat, const MapInfo &mapParams,
                const std::unordered_map<int, cv::Point> &centroids, tracking::Tracker* tracker) {
  auto add = [&](ZoneId id, ZoneType t, cv::Point2d c, double area,
                 double perimeter) {
    graphOut.addNode(id, t, area, perimeter, c,
                               {{{c.x - 0.5, c.y - 0.5},
                                 {c.x + 0.5, c.y - 0.5},
                                 {c.x + 0.5, c.y + 0.5},
                                 {c.x - 0.5, c.y + 0.5}}});
  };

  std::unordered_map<int, std::vector<int>> zoneGraph =
      buildZoneAdjacency(zonesMat, /*use8Connectivity=*/true);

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

//--------------------------------------------------------------------------
//  segmentByNormalizedClearance()
//--------------------------------------------------------------------------
std::vector<ZoneMask>
segmentByNormalizedClearance(const cv::Mat1b &srcBinary, LabelsInfo &labels,
                             const SegmentationParams &params)
{
  CV_Assert(!srcBinary.empty() && srcBinary.type() == CV_8UC1);
  const double res = params.resolution > 0.0 ? params.resolution : 0.05;
  const int rows = srcBinary.rows, cols = srcBinary.cols;

  cv::Mat1b freeMask = srcBinary > 0;
  cv::Mat1f dist;
  cv::distanceTransform(freeMask, dist, cv::DIST_L2, cv::DIST_MASK_PRECISE);

  const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
  const double px2 = res * res;
  int nextLabel = 0;
  cv::Mat1i lab;
  {
    cv::Mat1b core(rows, cols, uchar(0));
    {
      // The structuring element contains its centre. A dilation is already
      // >= the old value, so the additional elementwise max was redundant.
      // Reuse two buffers and release them before component labelling.
      cv::Mat Wm = dist.clone(), grown;
      const cv::Mat wallMask = freeMask == 0;
      const int steps = std::max(1, static_cast<int>(std::lround(params.clearanceWindowM / res / 2.0)));
      for (int i = 0; i < steps; ++i) {
        cv::dilate(Wm, grown, kernel);
        grown.setTo(0.0f, wallMask);
        std::swap(Wm, grown);
      }
      const cv::Mat1f W = Wm;
      for (int y = 0; y < rows; ++y) {
        const float *d = dist.ptr<float>(y), *w = W.ptr<float>(y);
        uchar *c = core.ptr<uchar>(y);
        for (int x = 0; x < cols; ++x)
          c[x] = (d[x] > 2.0f && w[x] > 0.0f && d[x] > params.clearanceCutRatio * w[x]) ? 255 : 0;
      }
    }
    cv::Mat stats, centres;
    // The component raster is no longer needed after remapping. Reuse it as
    // the first-growth label matrix instead of allocating a second CV_32S map.
    const int nCore = connectedComponentsWithStatsST(core, lab, stats, centres, 8, CV_32S);
    const int minCorePx = std::max(1, static_cast<int>(std::lround(params.minCoreAreaM2 / px2)));
    std::vector<int> remap(static_cast<size_t>(std::max(nCore, 1)), 0);
    for (int c = 1; c < nCore; ++c)
      if (stats.at<int>(c, cv::CC_STAT_AREA) >= minCorePx)
        remap[c] = ++nextLabel;
    for (int y = 0; y < rows; ++y) {
      int *row = lab.ptr<int>(y);
      for (int x = 0; x < cols; ++x) row[x] = remap[row[x]];
    }
  }

  // Flood the rest of `area` from the labelled cores, widest places first:
  // fronts meet at the narrowest point between two cores.
  static const int dx8[8] = {1, -1, 0, 0, 1, 1, -1, -1};
  static const int dy8[8] = {0, 0, 1, -1, 1, -1, 1, -1};
  auto flood = [&](cv::Mat1i &l, const cv::Mat1b &area, const cv::Mat1f &distance) {
    const int rows = l.rows, cols = l.cols;
    struct Item { float d; int idx; int label; bool operator<(const Item &o) const { return d < o.d; } };
    std::priority_queue<Item> pq;
    auto pushNeighbours = [&](int y, int x, int label) {
      for (int k = 0; k < 8; ++k) {
        const int ny = y + dy8[k], nx = x + dx8[k];
        if (ny < 0 || nx < 0 || ny >= rows || nx >= cols) continue;
        if (!area(ny, nx) || l(ny, nx)) continue;
        pq.push({distance(ny, nx), ny * cols + nx, label});
      }
    };
    for (int y = 0; y < rows; ++y)
      for (int x = 0; x < cols; ++x)
        if (l(y, x) && area(y, x)) pushNeighbours(y, x, l(y, x));
    while (!pq.empty()) {
      const Item it = pq.top();
      pq.pop();
      const int y = it.idx / cols, x = it.idx % cols;
      if (l(y, x)) continue;
      l(y, x) = it.label;
      pushNeighbours(y, x, it.label);
    }
  };
  clearance_growth::growByPathClearance(lab, freeMask, dist);

  // Free space no core reached (an isolated area): a zone of its own if big enough.
  const int minZonePx = std::max(1, static_cast<int>(std::lround(params.minZoneAreaM2 / px2)));
  {
    cv::Mat1b unreached = freeMask & (lab == 0);
    cv::Mat ul, ust, uc;
    const int nu = connectedComponentsWithStatsST(unreached, ul, ust, uc, 8, CV_32S);
    for (int c = 1; c < nu; ++c) {
      if (ust.at<int>(c, cv::CC_STAT_AREA) < minZonePx) continue;
      const int label = ++nextLabel;
      lab.setTo(label, ul == c);
    }
  }

  // Merge zones smaller than minZoneAreaM2 into the neighbour they share the
  // longest border with (or drop them if they have none).
  for (;;) {
    std::unordered_map<int, int> area;
    for (int y = 0; y < rows; ++y)
      for (int x = 0; x < cols; ++x)
        if (int l = lab(y, x)) ++area[l];
    int smallest = 0, smallestArea = minZonePx;
    for (const auto &[l, a] : area)
      if (a < smallestArea) { smallest = l; smallestArea = a; }
    if (!smallest) break;
    std::unordered_map<int, int> border;
    for (int y = 0; y < rows; ++y)
      for (int x = 0; x < cols; ++x) {
        if (lab(y, x) != smallest) continue;
        for (int k = 0; k < 4; ++k) {
          const int ny = y + dy8[k], nx = x + dx8[k];
          if (ny < 0 || nx < 0 || ny >= rows || nx >= cols) continue;
          const int o = lab(ny, nx);
          if (o && o != smallest) ++border[o];
        }
      }
    int target = 0, best = 0;
    for (const auto &[o, b] : border)
      if (b > best) { best = b; target = o; }
    lab.setTo(target, lab == smallest);
  }

  // Second pass: split big zones at their own narrowings with a larger window
  // computed only inside the zone (the corridors cut off above no longer count).
  if (params.splitMinAreaM2 > 0.0 && params.splitWindowM > 0.0) {
    const int splitMinPx = static_cast<int>(std::lround(params.splitMinAreaM2 / px2));
    const int minPartPx = static_cast<int>(std::lround(params.splitMinPartM2 / px2));
    const int subCorePx = std::max(1, static_cast<int>(std::lround(2.0 / px2)));
    const int splitSteps = std::max(1, static_cast<int>(std::lround(params.splitWindowM / res / 2.0)));
    std::vector<int> big;
    std::vector<cv::Rect> bounds(static_cast<size_t>(nextLabel) + 1);
    {
      std::unordered_map<int, int> area;
      for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x)
          if (int l = lab(y, x)) {
            ++area[l];
            auto &b = bounds[l];
            if (b.empty()) b = cv::Rect(x, y, 1, 1);
            else {
              const int right = std::max(b.x + b.width, x + 1);
              const int bottom = std::max(b.y + b.height, y + 1);
              b.x = std::min(b.x, x);
              b.y = std::min(b.y, y);
              b.width = right - b.x;
              b.height = bottom - b.y;
            }
          }
      for (const auto &[l, a] : area)
        if (a >= splitMinPx) big.push_back(l);
    }
    for (int zid : big) {
      // Preserve the 2x2 block alignment of OpenCV's default 8-connected
      // component scan, including odd image borders. Empty padding does not
      // create components; foreground ordering stays the same as full-map.
      const cv::Rect roi = clearance_growth::alignedComponentRoi(bounds[zid], lab.size());
      if (roi.empty()) continue;
      cv::Mat1i zoneLabels = lab(roi);
      const cv::Mat1b zoneRoi = zoneLabels == zid;
      const cv::Mat1f distRoi = dist(roi);
      const cv::Mat1b outside = zoneRoi == 0;
      cv::Mat Wz, g;
      distRoi.copyTo(Wz);
      Wz.setTo(0.0f, outside);
      for (int i = 0; i < splitSteps; ++i) {
        cv::dilate(Wz, g, kernel);
        g.setTo(0.0f, outside);
        std::swap(Wz, g);
      }
      const cv::Mat1f Wzf = Wz;
      cv::Mat1b subRoi(roi.height, roi.width, uchar(0));
      for (int y = 0; y < roi.height; ++y)
        for (int x = 0; x < roi.width; ++x)
          if (zoneRoi(y, x) && distRoi(y, x) > 2.0f && Wzf(y, x) > 0.0f &&
              distRoi(y, x) > params.clearanceCutRatio * Wzf(y, x))
            subRoi(y, x) = 255;
      cv::Mat sl, sst, sc;
      const int ns = connectedComponentsWithStatsST(subRoi, sl, sst, sc, 8, CV_32S);
      cv::Mat1i part(roi.height, roi.width, 0);
      int nparts = 0;
      for (int c = 1; c < ns; ++c) {
        if (sst.at<int>(c, cv::CC_STAT_AREA) < subCorePx) continue;
        ++nparts;
        part.setTo(nparts, sl == c);
      }
      if (nparts < 2) continue;
      flood(part, zoneRoi, distRoi);
      // merge parts below splitMinPartM2 into the neighbour with the longest border
      for (;;) {
        std::unordered_map<int, int> pa;
        for (int y = 0; y < roi.height; ++y)
          for (int x = 0; x < roi.width; ++x)
            if (int q = part(y, x)) ++pa[q];
        if (pa.size() < 2) break;
        int smallest = 0, sa = minPartPx;
        for (const auto &[q, a] : pa)
          if (a < sa) { smallest = q; sa = a; }
        if (!smallest) break;
        std::unordered_map<int, int> border;
        for (int y = 0; y < roi.height; ++y)
          for (int x = 0; x < roi.width; ++x) {
            if (part(y, x) != smallest) continue;
            for (int k = 0; k < 4; ++k) {
              const int ny = y + dy8[k], nx = x + dx8[k];
              if (ny < 0 || nx < 0 || ny >= roi.height || nx >= roi.width) continue;
              const int o = part(ny, nx);
              if (o && o != smallest) ++border[o];
            }
          }
        int target = 0, best = 0;
        for (const auto &[o, b] : border)
          if (b > best) { best = b; target = o; }
        part.setTo(target, part == smallest);
      }
      std::vector<uchar> present(static_cast<size_t>(nparts) + 1, 0);
      for (int y = 0; y < roi.height; ++y)
        for (int x = 0; x < roi.width; ++x)
          if (int q = part(y, x)) present[q] = 1;
      std::vector<int> qs;
      for (int q = 1; q <= nparts; ++q)
        if (present[q]) qs.push_back(q);
      for (size_t i = 1; i < qs.size(); ++i)   // the first part keeps the zone id
        zoneLabels.setTo(++nextLabel, part == qs[i]);
    }
  }

  // Compact zone IDs in the original ascending order and encode all zones
  // directly from the final raster in one row-major pass. No dense per-zone
  // mask is ever allocated by the clearance segmenter.
  std::vector<int> byId(static_cast<size_t>(nextLabel) + 1, -1);
  for (int y = 0; y < rows; ++y)
    for (int x = 0; x < cols; ++x)
      if (int l = lab(y, x)) byId[l] = 0;
  std::vector<ZoneMask> zones;
  for (int id = 1; id <= nextLabel; ++id) {
    if (byId[id] < 0) continue;
    byId[id] = static_cast<int>(zones.size());
    zones.emplace_back(byId[id] + 1, lab.size());
  }
  for (int y = 0; y < rows; ++y) {
    const int *row = lab.ptr<int>(y);
    for (int x = 0; x < cols;) {
      const int id = row[x], begin = x++;
      while (x < cols && row[x] == id) ++x;
      if (id) zones[byId[id]].append(y, begin, x);
    }
  }

  labels = LabelsInfo{};
  labels.centroidLabels = cv::Mat1i::zeros(rows, cols);
  for (auto &z : zones) {
    z.finish();
    cv::Point c(static_cast<int>(std::lround(double(z.sumX()) / z.area())),
                static_cast<int>(std::lround(double(z.sumY()) / z.area())));
    c.x = std::clamp(c.x, 0, cols - 1);
    c.y = std::clamp(c.y, 0, rows - 1);
    if (!z.contains(c)) {  // non-convex zone: use its widest point instead
      float widest = -std::numeric_limits<float>::infinity();
      for (const auto &run : z.runs())
        for (int x = run.x0; x < run.x1; ++x)
          if (dist(run.y, x) > widest) {
            widest = dist(run.y, x);
            c = cv::Point(x, run.y);
          }
    }
    labels.centroids[z.label] = c;
    labels.centroidLabels(c) = z.label;
  }
  labels.numLabels = static_cast<int>(zones.size()) + 1;
  return zones;
}
