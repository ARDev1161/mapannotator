#include "../map_processing.hpp"
#include "endpoints.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <unordered_map>
#include <vector>

// Historical wall-completion helper. Not called by the clearance pipeline.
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
