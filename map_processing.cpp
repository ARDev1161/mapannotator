#include "map_processing.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <opencv2/ximgproc.hpp>
#include <optional>
#include <string>
#include <unordered_set>

#include "mapgraph/zone_graph_dot.hpp"
#include "mapgraph/zone_graph_draw.hpp"
#include "segmentation/endpoints.h"
#include "segmentation/room_wall_support.hpp"
#include "segmentation/zoneclassifier.h"
#include "utils.hpp"

using namespace mapping;

cv::Mat1b extendWallsUntilHit(const cv::Mat1b &wallFreeMap,double supportedFallbackResolution,
                               const cv::Mat1b &priorOccupied) {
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

  if (supportedFallbackResolution > 0.0) {
    CV_Assert(std::isfinite(supportedFallbackResolution));
    auto supported = room_wall_support::exteriorConnected(wallMask);
    cv::bitwise_or(supported, room_wall_support::wallShaped(
        wallMask, 1.0 / supportedFallbackResolution, true), supported);
    std::vector<room_wall_support::Ray> measured;
    measured.reserve(active.size());
    for (const auto &e : active) {
      const cv::Point p(cvRound(e.start.x), cvRound(e.start.y));
      measured.push_back({e.start, e.dir, supported(p) != 0});
    }
    std::vector<ActiveEndpoint> kept;
    kept.reserve(active.size());
    const float searchPx = static_cast<float>(1.50 / supportedFallbackResolution);
    for (size_t i = 0; i < active.size(); ++i) {
      if (measured[i].exterior) {
        kept.push_back(active[i]);
      } else if (const auto reach = room_wall_support::pairReach(measured[i], measured, searchPx)) {
        auto candidate = active[i];
        candidate.maxDistance = std::min(candidate.maxDistance, *reach);
        kept.push_back(candidate);
      } else {
        const auto &ln=lines[active[i].lineIdx];
        const double length=std::hypot(ln[2]-ln[0],ln[3]-ln[1]);
        if (const auto reach=room_wall_support::priorRoomReach(measured[i],wallMask,
                priorOccupied,length,1.0/supportedFallbackResolution,active[i].maxDistance)) {
          auto candidate=active[i];
          candidate.maxDistance=*reach;
          kept.push_back(candidate);
        }
      }
    }
    active.swap(kept);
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

  cv::Mat baseColor;
  if (baseImage.channels() == 1)
    cv::cvtColor(baseImage, baseColor, cv::COLOR_GRAY2BGR);
  else if (baseImage.channels() == 3)
    baseColor = baseImage.clone();
  else
    baseColor = baseImage.clone();

  cv::Rect roi(cropInfo.left, cropInfo.top,
               baseColor.cols - cropInfo.left - cropInfo.right,
               baseColor.rows - cropInfo.top - cropInfo.bottom);

  CV_Assert(roi.width > 0 && roi.height > 0);
  cv::Mat roiView = baseColor(roi);
  cv::Mat tinted = roiView.clone();

  for (const auto &zone : zones) {
    CV_Assert(zone.mask.size() == roi.size());
    tinted.setTo(labelColor(zone.label), zone.mask);
  }

  alpha = std::clamp(alpha, 0.0, 1.0);
  cv::addWeighted(roiView, 1.0 - alpha, tinted, alpha, 0.0, tinted);
  return tinted;
}

//--------------------------------------------------------------------------
//  buildZoneIndex()
//--------------------------------------------------------------------------
static std::unordered_map<int, const cv::Mat1b *>
buildZoneIndex(const std::vector<ZoneMask> &zones) {
  std::unordered_map<int, const cv::Mat1b *> index;
  index.reserve(zones.size());

  for (const auto &z : zones)
    index.emplace(z.label, &z.mask);

  return index;
}

//--------------------------------------------------------------------------
//  annotateGraph()
//--------------------------------------------------------------------------
static void annotateGraph(ZoneGraph &graph, const std::string &rulefile) {
  static ZoneClassifier clf{rulefile};

  for (auto &node : graph.allNodes()) {
    ZoneFeatures f = node->features();
    ZoneType t = clf.classify(f);

    node->setType(t);
    // std::cerr << "Zone #" << node->id() << " → " << t.path() << '\n';
  }
}

//--------------------------------------------------------------------------
//  buildGraph()
//--------------------------------------------------------------------------
void buildGraph(ZoneGraph &graphOut, std::vector<ZoneMask> zones,
                cv::Mat1i zonesMat, const MapInfo &mapParams,
                std::unordered_map<int, cv::Point> centroids) {
  CV_Assert(mapParams.resolution > 0 && zonesMat.type() == CV_32S);
  const double res = mapParams.resolution;
  // Construct all nodes before connecting any edges.
  for (const auto &zone : zones) {
    cv::Mat1b mask = (zonesMat == zone.label);
    const int areaPx = cv::countNonZero(mask);
    if (!areaPx) continue;
    std::vector<std::vector<cv::Point>> pixelContours;
    cv::findContours(mask.clone(), pixelContours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
    std::vector<std::vector<cv::Point2d>> contours;
    for (const auto &ring : pixelContours) {
      auto &world = contours.emplace_back();
      for (const auto &p : ring) world.push_back(pixelToWorld(p, mapParams));
    }
    const cv::Rect box = cv::boundingRect(mask);
    // Physical aspect ratio measured in the aligned raster, not world AABB.
    AABB bbox{{0, 0}, {box.width * res, box.height * res}};
    int perimeterPx = 0;
    const std::array<cv::Point,4> dirs{{{1,0},{-1,0},{0,1},{0,-1}}};
    for (int y=box.y; y<box.br().y; ++y)
      for (int x=box.x; x<box.br().x; ++x) {
        if (!mask(y,x)) continue;
        for (auto d : dirs) {
          const int nx=x+d.x, ny=y+d.y;
          if (nx<0 || ny<0 || nx>=mask.cols || ny>=mask.rows || !mask(ny,nx))
            ++perimeterPx;
        }
      }
    auto it = centroids.find(zone.label);
    cv::Point c;
    if (it != centroids.end() && box.contains(it->second) && mask(it->second)) c=it->second;
    else {
      cv::Mat padded, distance;
      cv::copyMakeBorder(mask, padded, 1,1,1,1,cv::BORDER_CONSTANT,0);
      cv::distanceTransform(padded,distance,cv::DIST_L2,cv::DIST_MASK_PRECISE);
      cv::minMaxLoc(distance,nullptr,nullptr,nullptr,&c);
      c -= cv::Point(1,1);
    }
    graphOut.addNode(zone.label, ZoneType{}, areaPx * res * res,
                     perimeterPx * res, pixelToWorld(c,mapParams), std::move(contours),bbox);
  }

  // Each shared cell face is a unit segment on the grid vertex lattice.
  // Connected contact components are separate portals; their extent is an
  // estimated geometric width, not a robot-clearance certificate.
  using Pair=std::pair<int,int>;
  using Face=std::pair<int64_t,int64_t>;
  std::map<Pair,std::vector<Face>> contacts;
  const int64_t stride=static_cast<int64_t>(zonesMat.cols)+1;
  auto addFace=[&](int a,int b,int64_t v,int64_t w) {
    if (a>0 && b>0 && a!=b) contacts[std::minmax(a,b)].emplace_back(v,w);
  };
  for (int y=0;y<zonesMat.rows;++y)
    for (int x=0;x<zonesMat.cols;++x) {
      int a=zonesMat(y,x);
      int64_t v=static_cast<int64_t>(y)*stride+x;
      if (x+1<zonesMat.cols) addFace(a,zonesMat(y,x+1),v+1,v+1+stride);
      if (y+1<zonesMat.rows) addFace(a,zonesMat(y+1,x),v+stride,v+stride+1);
    }
  for (const auto &[pair,faces] : contacts) {
    std::map<int64_t,std::vector<int64_t>> links;
    for (auto [a,b] : faces) { links[a].push_back(b); links[b].push_back(a); }
    std::set<int64_t> seen;
    for (const auto &[start,unused] : links) {
      if (!seen.insert(start).second) continue;
      std::deque<int64_t> queue{start};
      int64_t minX=start%stride,maxX=minX,minY=start/stride,maxY=minY;
      while (!queue.empty()) {
        auto v=queue.front(); queue.pop_front();
        minX=std::min(minX,v%stride); maxX=std::max(maxX,v%stride);
        minY=std::min(minY,v/stride); maxY=std::max(maxY,v/stride);
        for (auto nb : links.at(v)) if (seen.insert(nb).second) queue.push_back(nb);
      }
      double width=res*std::hypot(double(maxX-minX),double(maxY-minY));
      graphOut.connectZones(pair.first,pair.second,width);
    }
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

  annotateGraph(graphOut, locateRules());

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
//  buildFloodMask()
//--------------------------------------------------------------------------
static cv::Mat1b buildFloodMask(const cv::Mat1b &freeMap, const cv::Point &seed,
                                int connectivity = 8) {
  CV_Assert(freeMap.type() == CV_8UC1);
  CV_Assert(seed.x >= 0 && seed.x < freeMap.cols && seed.y >= 0 &&
            seed.y < freeMap.rows);

  if (freeMap(seed) != 0)
    return cv::Mat1b::zeros(freeMap.size());

  cv::Mat1b mask(freeMap.rows + 2, freeMap.cols + 2, uchar(0));

  const int flags = connectivity | cv::FLOODFILL_MASK_ONLY | (255 << 8);
  cv::floodFill(freeMap, mask, seed, 0, nullptr, cv::Scalar(), cv::Scalar(),
                flags);

  return mask(cv::Rect(1, 1, freeMap.cols, freeMap.rows)).clone();
}

//--------------------------------------------------------------------------
//  mergeLonelyFreeAreas()
//--------------------------------------------------------------------------
static int mergeLonelyFreeAreas(cv::Mat1b &occ, const cv::Mat1b &background,
                                std::vector<ZoneMask> &allZones) {
  CV_Assert(occ.size() == background.size() && occ.type() == CV_8UC1 &&
            background.type() == CV_8UC1);

  cv::Mat1i labelMap = cv::Mat1i::zeros(occ.size());
  std::unordered_map<int, std::size_t> label2idx;

  for (std::size_t i = 0; i < allZones.size(); ++i) {
    const auto &z = allZones[i];
    CV_Assert(z.mask.size() == occ.size() && z.mask.type() == CV_8UC1);
    labelMap.setTo(z.label, z.mask);
    label2idx[z.label] = i;
  }

  cv::Mat1b freeMask;
  cv::bitwise_and(occ == 0, background, freeMask);

  cv::Mat1i compLabels;
  int nComp = cv::connectedComponents(freeMask, compLabels, 8, CV_32S);

  const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, {3, 3});
  int mergedCount = 0;

  for (int id = 1; id < nComp; ++id) {
    cv::Mat1b regionMask = (compLabels == id);

    cv::Mat1b dilated;
    cv::dilate(regionMask, dilated, kernel, {-1, -1}, 1);

    std::vector<cv::Point> pts;
    cv::findNonZero(dilated, pts);

    std::unordered_set<int> adjLabels;
    for (const auto &p : pts) {
      int lbl = labelMap.at<int>(p);
      if (lbl > 0)
        adjLabels.insert(lbl);
    }

    if (adjLabels.size() == 1) {
      int lbl = *adjLabels.begin();
      auto it = label2idx.find(lbl);
      if (it == label2idx.end())
        continue;

      ZoneMask &z = allZones[it->second];

      z.mask.setTo(255, regionMask);
      occ.setTo(255, regionMask);

      ++mergedCount;
    }
  }
  return mergedCount;
}

//--------------------------------------------------------------------------
//  eraseWallsFromZones()
//--------------------------------------------------------------------------
static void eraseWallsFromZones(const cv::Mat1b &background,
                                std::vector<ZoneMask> &allZones) {
  CV_Assert(!background.empty() && background.type() == CV_8UC1);

  for (auto &z : allZones) {
    CV_Assert(z.mask.size() == background.size() && z.mask.type() == CV_8UC1);

    cv::bitwise_and(z.mask, background, z.mask);
    cv::threshold(z.mask, z.mask, 0, 255, cv::THRESH_BINARY);
  }
}

//--------------------------------------------------------------------------
//  keepCentroidComponent()
//--------------------------------------------------------------------------
static void
keepCentroidComponent(const std::unordered_map<int, cv::Point> &centroids,
                      std::vector<ZoneMask> &allZones,
                      cv::Mat1b *occ = nullptr) {
  if (occ) {
    CV_Assert(!occ->empty() && occ->type() == CV_8UC1);
  }

  for (auto &z : allZones) {
    auto it = centroids.find(z.label);
    if (it == centroids.end()) {
      // std::cerr << "[keepCentroidComponent] no centroid for label " << z.label
                // << '\n';
      continue;
    }

    const cv::Point &c = it->second;
    cv::Mat1b &m = z.mask;

    CV_Assert(!m.empty() && m.type() == CV_8UC1);

    if (c.x < 0 || c.x >= m.cols || c.y < 0 || c.y >= m.rows) {
      // std::cerr << "[keepCentroidComponent] centroid outside image for label "
                // << z.label << '\n';
      continue;
    }

    cv::threshold(m, m, 0, 255, cv::THRESH_BINARY);

    if (m.at<uchar>(c) == 0) {
      // std::cerr << "[keepCentroidComponent] centroid not inside mask for label "
                // << z.label << '\n';
      continue;
    }

    cv::Mat1i labels;
    cv::connectedComponents(m, labels, 8, CV_32S);

    int compLbl = labels.at<int>(c);

    cv::Mat1b newMask;
    cv::compare(labels, compLbl, newMask, cv::CMP_EQ);

    if (occ) {
      cv::Mat1b removed;
      cv::bitwise_and(m, ~newMask, removed);
      occ->setTo(0, removed);
    }

    m = newMask;
  }
}

//--------------------------------------------------------------------------
//  attachPixelsToNearestZone()
//--------------------------------------------------------------------------
static std::size_t attachPixelsToNearestZone(cv::Mat1b &occupancy,
                                             std::vector<ZoneMask> &allZones) {
  CV_Assert(!occupancy.empty() && occupancy.type() == CV_8UC1);

  const int rows = occupancy.rows, cols = occupancy.cols;
  const int Z = static_cast<int>(allZones.size());

  // ownerMap keeps the index of the zone that currently owns the pixel; -1 =
  // free/unassigned.
  cv::Mat1i ownerMap(occupancy.rows, occupancy.cols, int(-1));
  std::deque<cv::Point> queue;
  queue.clear();

  std::vector<cv::Point> tmpPts;
  tmpPts.reserve(rows * cols / 8);

  // Seed the BFS with all zone pixels.
  for (int zi = 0; zi < Z; ++zi) {
    auto &z = allZones[zi];
    CV_Assert(z.mask.size() == occupancy.size() && z.mask.type() == CV_8UC1);

    tmpPts.clear();
    cv::findNonZero(z.mask, tmpPts);
    for (const auto &p : tmpPts) {
      ownerMap(p) = zi;
      queue.push_back(p);
    }
  }

  const std::array<cv::Point, 4> neighbors = {
      cv::Point{1, 0}, cv::Point{-1, 0}, cv::Point{0, 1}, cv::Point{0, -1}};

  std::size_t attached = 0;

  while (!queue.empty()) {
    const cv::Point p = queue.front();
    queue.pop_front();
    int ownerIdx = ownerMap(p);
    if (ownerIdx < 0 || ownerIdx >= Z)
      continue;

    for (const auto &d : neighbors) {
      int nx = p.x + d.x;
      int ny = p.y + d.y;
      if ((unsigned)nx >= (unsigned)cols || (unsigned)ny >= (unsigned)rows)
        continue;

      if (occupancy(ny, nx) != 0) // already assigned or wall/zone
        continue;

      if (ownerMap(ny, nx) != -1)
        continue;

      ownerMap(ny, nx) = ownerIdx;
      occupancy(ny, nx) = 255;
      allZones[ownerIdx].mask(ny, nx) = 255;
      queue.push_back({nx, ny});
      ++attached;
    }
  }

  return attached;
}

//--------------------------------------------------------------------------
//  segmentByGaussianThreshold()
//--------------------------------------------------------------------------
static cv::Point interiorPoint(const cv::Mat1b &mask) {
  cv::Moments m=cv::moments(mask,true);
  CV_Assert(m.m00>0);
  cv::Point c(cvRound(m.m10/m.m00),cvRound(m.m01/m.m00));
  if (c.x>=0 && c.y>=0 && c.x<mask.cols && c.y<mask.rows && mask(c)) return c;
  cv::Mat padded, dist;
  cv::copyMakeBorder(mask,padded,1,1,1,1,cv::BORDER_CONSTANT,0);
  cv::distanceTransform(padded,dist,cv::DIST_L2,cv::DIST_MASK_PRECISE);
  cv::minMaxLoc(dist,nullptr,nullptr,nullptr,&c);
  return c-cv::Point(1,1);
}

static LabelsInfo buildLabelsFromZones(const std::vector<ZoneMask> &zones) {
  LabelsInfo info{};
  info.numLabels=static_cast<int>(zones.size())+1;
  if (zones.empty()) return info;
  info.centroidLabels=cv::Mat1i::zeros(zones.front().mask.size());
  for (const auto &z : zones) {
    auto c=interiorPoint(z.mask);
    info.centroids[z.label]=c;
    info.centroidLabels(c)=z.label;
  }
  return info;
}

LabelsInfo computePipelineSeeds(const cv::Mat1b &rank, const DilateConfig &cfg,
                                const SegmentationParams &params) {
  CV_Assert(cfg.kernelSize>0 && cfg.kernelSize%2==1 && cfg.iterations>=0);
  cv::Mat1b seeds=erodeBinary(rank,cfg.kernelSize,cfg.iterations);
  if (!cv::countNonZero(seeds)) seeds=rank.clone();
  return LabelMapping::computeLabels(seeds,0,params.seedClearancePx);
}

// A seed restored after failed isolation can survive as a one-cell zone in
// the middle of an already covered room. Reassign such cells geodesically,
// but keep truly disconnected cells (and seed-only components).
static void reassignSingletonFragments(const cv::Mat1b &free255,
                                       std::vector<ZoneMask> &zones) {
  std::vector<size_t> singletons;
  for (size_t i = 0; i < zones.size(); ++i)
    if (cv::countNonZero(zones[i].mask) == 1) singletons.push_back(i);
  if (singletons.empty() || singletons.size() == zones.size()) return;

  cv::Mat1b occupancy = ~free255;
  std::vector<ZoneMask> established, withheld;
  size_t next = 0;
  for (size_t i = 0; i < zones.size(); ++i) {
    if (next < singletons.size() && singletons[next] == i) {
      withheld.push_back(std::move(zones[i]));
      ++next;
    } else {
      occupancy.setTo(255, zones[i].mask);
      established.push_back(std::move(zones[i]));
    }
  }
  attachPixelsToNearestZone(occupancy, established);
  for (auto &zone : withheld) {
    std::vector<cv::Point> points;
    cv::findNonZero(zone.mask, points);
    if (!occupancy(points.front())) established.push_back(std::move(zone));
  }
  std::sort(established.begin(), established.end(),
            [](const auto &a, const auto &b) { return a.label < b.label; });
  zones = std::move(established);
}

// Always enforce non-overlap, 4-connected ownership and free-space coverage.
static void finalizeZones(const cv::Mat1b &free255, const LabelsInfo &labels,
                          std::vector<ZoneMask> &zones, double clearancePx) {
  std::sort(zones.begin(),zones.end(),[](const auto &a,const auto &b){return a.label<b.label;});
  cv::Mat1b occ=~free255;
  int nextId=1;
  for (const auto &kv : labels.centroids) nextId=std::max(nextId,kv.first+1);
  // Protect every surviving seed from another dilated mask.
  for (auto &z : zones) {
    nextId=std::max(nextId,z.label+1);
    cv::bitwise_and(z.mask,~occ,z.mask);
    for (const auto &kv : labels.centroids) {
      const auto c=kv.second;
      if (kv.first!=z.label && c.x>=0 && c.y>=0 && c.x<z.mask.cols && c.y<z.mask.rows)
        z.mask(c)=0;
    }
    cv::Mat1i comp,stats;
    cv::Mat means;
    int n=cv::connectedComponentsWithStats(z.mask,comp,stats,means,4,CV_32S);
    if (n<=1) { z.mask.setTo(0); continue; }
    int chosen=0;
    auto it=labels.centroids.find(z.label);
    if (it!=labels.centroids.end()) {
      auto c=it->second;
      if (c.x>=0 && c.y>=0 && c.x<comp.cols && c.y<comp.rows) chosen=comp(c);
    }
    if (!chosen) {
      chosen=1;
      for(int i=2;i<n;++i) if(stats(i,cv::CC_STAT_AREA)>stats(chosen,cv::CC_STAT_AREA)) chosen=i;
    }
    cv::compare(comp,chosen,z.mask,cv::CMP_EQ);
    occ.setTo(255,z.mask);
  }
  zones.erase(std::remove_if(zones.begin(),zones.end(),[](const auto &z){return !cv::countNonZero(z.mask);}),zones.end());
  // Restore unrepresented valid seeds before geodesic growth.
  std::map<int,cv::Point> ordered(labels.centroids.begin(),labels.centroids.end());
  std::set<int> represented;
  for (const auto &z : zones) represented.insert(z.label);
  for (const auto &[id,c] : ordered) {
    if (represented.count(id) || c.x<0 || c.y<0 || c.x>=occ.cols || c.y>=occ.rows || occ(c)) continue;
    ZoneMask z; z.label=id; z.mask=cv::Mat1b::zeros(occ.size()); z.mask(c)=255;
    occ(c)=255; zones.push_back(std::move(z));
  }
  std::sort(zones.begin(),zones.end(),[](const auto &a,const auto &b){return a.label<b.label;});
  attachPixelsToNearestZone(occ,zones);
  // Disconnected components with no seed must not be silently lost.
  // When a clearance is requested, exclude components with no valid seed.
  cv::Mat1i components;
  int n=cv::connectedComponents(occ==0,components,4,CV_32S);
  for (int id=1;id<n;++id) {
    ZoneMask z; z.label=nextId++;
    cv::compare(components,id,z.mask,cv::CMP_EQ);
    if (clearancePx>0) {
      cv::Mat padded,dist;
      cv::copyMakeBorder(z.mask,padded,1,1,1,1,cv::BORDER_CONSTANT,0);
      cv::distanceTransform(padded,dist,cv::DIST_L2,cv::DIST_MASK_PRECISE);
      double maxDist; cv::minMaxLoc(dist,nullptr,&maxDist);
      if(maxDist<clearancePx) continue;
    }
    zones.push_back(std::move(z));
  }
}

std::vector<ZoneMask>
segmentByGaussianThreshold(const cv::Mat1b &inputBinary, LabelsInfo &labels,
                           const SegmentationParams &params) {
  CV_Assert(!inputBinary.empty() && inputBinary.type()==CV_8UC1);
  CV_Assert(params.maxIter>0 && std::isfinite(params.sigmaStep) && params.sigmaStep>0 &&
            std::isfinite(params.threshold) && params.threshold>=0 && params.threshold<1 &&
            std::isfinite(params.seedClearancePx) && params.seedClearancePx>=0);
  cv::Mat1b src255=(inputBinary!=0),srcBinary;
  src255.convertTo(srcBinary,CV_8U,1.0/255.0);

  // todo holds centroids that still need a separate zone; allZones accumulates
  // results.
  std::unordered_map<int, cv::Point> todo = labels.centroids;
  std::vector<ZoneMask> allZones;

  cv::Mat blurred, bin;

  cv::Mat1b eroded = srcBinary.clone();

  const int stallLimit = 42;
  int prevTodoSize = static_cast<int>(todo.size());
  int stallIters = 0;

  // Small structuring element used both for erosion of the free space
  // and for dilating masks back after a zone is extracted.
  cv::Mat1b kernel =
      cv::getStructuringElement(cv::MORPH_RECT, cv::Size(2 * 1 + 1, 2 * 1 + 1));

  for (int iter = 0; iter < params.maxIter && !todo.empty(); ++iter) {
    double sigma = (iter + 1) * params.sigmaStep;

    // 1) Wall expansion stage with thresholding after Gaussian blurring

    // Erode obstacles a bit to avoid leaking through narrow gaps,
    // blur the binary map, then threshold to obtain a softened free-space mask.
    cv::erode(eroded, eroded, kernel, cv::Point(-1, -1), 1);
    cv::GaussianBlur(eroded, blurred, cv::Size(0, 0), sigma, sigma,
                     cv::BORDER_REPLICATE);
    cv::threshold(blurred, bin, params.threshold, 1, cv::THRESH_BINARY);

    // TODO: maybe add downsample for optimization?

    // 2) Convert to 8U
    cv::Mat1b seg8u;
    bin.convertTo(seg8u, CV_8U, 255);

    // 3) Checking if label located in a wall
    if (cv::countNonZero(bin) == 0) {
        std::cerr << "[warn] free space vanished at iter " << iter << '\n';
        break;
    }

    // 4) Extract zones containing the outstanding centroids;
    // dilate them back to compensate for the prior erosion/blur.
    auto zones =
        LabelMapping::extractIsolatedZones(bin, todo, /*invertFree=*/true);

    for (auto &z : zones) {
      cv::dilate(z.mask, z.mask, kernel, cv::Point(-1, -1), iter + 1);
      allZones.push_back(std::move(z));
      todo.erase(z.label);
      stallIters = 0;
    }

    const int curTodo = static_cast<int>(todo.size());
    if (curTodo == prevTodoSize)
      ++stallIters;
    else
      stallIters = 0;
    prevTodoSize = curTodo;

    if (stallIters >= stallLimit) {
        std::cerr << "[warn] segmentation stalled for " << stallIters
                  << " iterations, breaking early with " << curTodo << " zones pending\n";
        break;
    }
  }

  // If some centroids never got isolated, flood-fill their component and
  // then run the same cleanup/attachment steps as the fast path.
  if (!todo.empty()) {
      cv::Mat out;
      cv::Mat1b occ = LabelMapping::buildOccupancyMask(src255, allZones);
      cv::Mat1b extended = extendWallsUntilHit(srcBinary,params.supportedFallbackResolution,occ);

      // Добавляем продлённые стены в маску занятых
      cv::bitwise_or(occ, extended, occ);

      std::map<int,cv::Point> orderedTodo(todo.begin(),todo.end());
      for (const auto &[id,point] : orderedTodo) {
          if (occ(point) == 0) {
              ZoneMask z;
              z.label = id;
              z.mask = buildFloodMask(occ, point, 4);

              checkMatCompatibility(occ, z.mask);
              occ.setTo(255, z.mask);

              allZones.push_back(std::move(z));

              todo.erase(id);
          }
      }

  }
  finalizeZones(src255,labels,allZones,params.seedClearancePx);
  reassignSingletonFragments(src255, allZones);
  labels = buildLabelsFromZones(allZones);
  return allZones;
}
