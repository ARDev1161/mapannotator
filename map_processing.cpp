#include "map_processing.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>
#include <queue>
#include <string>
#include <type_traits>

#include "segmentation/clearance_growth.hpp"
#include "segmentation/grouped_frontier_api.hpp"
#include "segmentation/component_roi.hpp"
#include "segmentation/run_components.hpp"
#include "segmentation/dense_label_grid.hpp"
#include "segmentation/hybrid_label_grid.hpp"
#include "segmentation/compact_distance.hpp"
#include "segmentation/packed_area.hpp"
#include "utils.hpp"

//--------------------------------------------------------------------------
//  segmentByNormalizedClearance()
//--------------------------------------------------------------------------
namespace {
struct LabelCapacityExceeded {};

static std::optional<run_components::Components>
buildCoreComponents(const compact_distance::Field& dist, cv::Rect global,
                    const cv::Mat1b& area, int steps, double ratio, cv::Mat1b& fallback) {
    if (area.total() < 1024U * 1024U) {
        fallback = compact_distance::coreMask(dist, global, area, steps, ratio);
        auto cc = run_components::Components::build(fallback, 8);
        if (cc) fallback.release();
        return cc;
    }
    {
        compact_distance::CoreRows rows(dist, global, area, steps, ratio);
        auto cc = run_components::Components::buildRows(area.size(), 8,
                                                       [&](int y) { return rows.row(y); });
        if (cc) return cc;
    }
    fallback = compact_distance::coreMask(dist, global, area, steps, ratio);
    return std::nullopt;
}

static std::optional<run_components::Components>
buildCoreComponents(const compact_distance::Field& dist, cv::Rect global,
                    const PackedArea& area, int steps, double ratio, cv::Mat1b& fallback) {
    auto fill=[&](cv::Rect roi,cv::Mat1b& out){area.fill(roi,out);};
    {
        compact_distance::SourceCoreRows rows(dist,global,fill,steps,ratio);
        auto cc=run_components::Components::buildRows(area.size(),8,
                                                      [&](int y){return rows.row(y);});
        if(cc)return cc;
    }
    cv::Mat1b dense;
    area.fill(cv::Rect(0,0,area.cols,area.rows),dense);
    fallback=compact_distance::coreMask(dist,global,dense,steps,ratio);
    return std::nullopt;
}

template<class Store, class Components>
void paintComponent(Store& lab, const Components& cc, int component,
                    typename Store::value_type label, int cols) {
  cc.forRuns(component, [&](const auto& r) {
    lab.fill(r.y * cols + r.begin, r.end - r.begin, label);
  });
}

constexpr int dx8[8] = {1, -1, 0, 0, 1, 1, -1, -1};
constexpr int dy8[8] = {0, 0, 1, -1, 1, -1, 1, -1};

template<class Distance>
void floodLocalParts(cv::Mat1i &l, const cv::Mat1b &area, const Distance &distance) {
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
  }

template<class Store, class Area, class AllocateLabel>
void seedZoneCores(Store& lab, const Area& freeMask,
                   const compact_distance::Field& dist,
                   const SegmentationParams& params, double res, double px2,
                   AllocateLabel& allocateLabel) {
  using Label = typename Store::value_type;
  constexpr bool hybrid = Store::is_hybrid;
  const int rows = freeMask.rows, cols = freeMask.cols;
  {
    const int steps = std::max(1, static_cast<int>(std::lround(params.clearanceWindowM / res / 2.0)));
    const cv::Rect whole(0,0,cols,rows);
    const int minCorePx = std::max(1, static_cast<int>(std::lround(params.minCoreAreaM2 / px2)));
    cv::Mat1b core;
    if (auto cc = buildCoreComponents(dist, whole, freeMask, steps, params.clearanceCutRatio, core)) {
      // Preserve the exact OpenCV component order, but write accepted cores
      // directly into the growth raster without native CCL scratch.
      if constexpr (!hybrid) lab.initialize();
      for (int c = 0; c < int(cc->components().size()); ++c)
        if (cc->components()[c].area >= minCorePx)
          paintComponent(lab,*cc,c,allocateLabel(),cols);
    } else {
      cv::Mat stats, centres;
      cv::Mat1i dense;
      const int nCore = connectedComponentsWithStatsST(core, dense, stats, centres, 8, CV_32S);
      std::vector<Label> remap(static_cast<size_t>(std::max(nCore, 1)), 0);
      for (int c = 1; c < nCore; ++c)
        if (stats.at<int>(c, cv::CC_STAT_AREA) >= minCorePx)
          remap[c] = allocateLabel();
      if constexpr (hybrid) {
        for (int y=0;y<rows;++y) {
          const auto* src=dense.ptr<int>(y);
          for(int x=0;x<cols;){const Label v=remap[src[x]];int a=x++;while(x<cols&&remap[src[x]]==v)++x;if(v)lab.fill(y*cols+a,x-a,v);}
        }
      } else {
        if constexpr (std::is_same_v<Label,int>) lab.mat()=dense;
        else lab.initialize();
        for (int y = 0; y < rows; ++y) {
          const int *src = dense.ptr<int>(y);
          auto *row = lab.mat().template ptr<Label>(y);
          for (int x = 0; x < cols; ++x) row[x] = remap[src[x]];
        }
      }
    }
  }

}

template<class Store, class Area>
void growZoneCores(Store& lab, const Area& freeMask,
                   const compact_distance::Field& dist) {
  constexpr bool hybrid = Store::is_hybrid;
  if constexpr (hybrid) {
    if (clearance_growth::useGroupedQueue(lab.total()))
      clearance_growth::growGroupedQueue(lab,freeMask,dist);
    else clearance_growth::growOnGrid(lab,freeMask,dist);
  } else clearance_growth::growByPathClearance(lab.mat(),freeMask,dist);
  lab.finishGrowth();

}

template<class Store, class Area, class AllocateLabel>
void labelUnreachedComponents(Store& lab, const Area& freeMask,
                              int minZonePx, AllocateLabel& allocateLabel) {
  using Label = typename Store::value_type;
  const int rows = freeMask.rows, cols = freeMask.cols;
  {
    // Feed unreached pixels directly one row at a time. No extra full map
    // mask is needed unless a fragmented component set falls back to CCL.
    cv::Mat1b row(1,cols);
    auto rowAt=[&](int y) {
      if constexpr(std::is_same_v<Area,PackedArea>)freeMask.fill({0,y,cols,1},row);
      else std::copy(freeMask.template ptr<uchar>(y),freeMask.template ptr<uchar>(y)+cols,row.template ptr<uchar>());
      auto*p=row.template ptr<uchar>();
      lab.forRowRuns(y,0,cols,[&](int a,int b,Label l){if(l)std::fill(p+a,p+b,uchar(0));});
      return p;
    };
    if(auto cc=run_components::Components::buildRows(freeMask.size(),8,rowAt)){
      for (int c=0;c<int(cc->components().size());++c)
        if(cc->components()[c].area>=minZonePx)paintComponent(lab,*cc,c,allocateLabel(),cols);
    } else {
      cv::Mat1b unreached(freeMask.size());
      for(int y=0;y<rows;++y){const auto* src=rowAt(y);std::copy(src,src+cols,unreached.ptr<uchar>(y));}
      cv::Mat1i ul;cv::Mat ust,uc;
      const int nu=connectedComponentsWithStatsST(unreached,ul,ust,uc,8,CV_32S);
      std::vector<Label> remap(nu,0);
      for(int c=1;c<nu;++c)
        if(ust.at<int>(c,cv::CC_STAT_AREA)>=minZonePx)remap[c]=allocateLabel();
      for(int y=0;y<rows;++y){
        const auto* src=ul.ptr<int>(y);
        for(int x=0;x<cols;){const Label v=remap[src[x]];int a=x++;while(x<cols&&remap[src[x]]==v)++x;if(v)lab.fill(y*cols+a,x-a,v);}
      }
    }
  }

}

template<class Store>
void mergeSmallZones(Store& lab, int rows, int cols, int minZonePx) {
  using Label = typename Store::value_type;
  // Merge zones smaller than minZoneAreaM2 into the neighbour they share the
  // longest border with (or drop them if they have none).
  for (;;) {
    std::unordered_map<int, int> area;
    for(int y=0;y<rows;++y)
      lab.forRowRuns(y,0,cols,[&](int a,int b,Label l){if(l)area[l]+=b-a;});
    int smallest = 0, smallestArea = minZonePx;
    for (const auto &[l, a] : area)
      if (a < smallestArea) { smallest = l; smallestArea = a; }
    if (!smallest) break;
    std::unordered_map<int, int> border;
    for(int y=0;y<rows;++y)
      lab.forRowRuns(y,0,cols,[&](int a,int b,Label l){
        if(l!=smallest)return;
        // Retain the old pixel and direction order for ties.
        for(int x=a;x<b;++x)
          for(int k=0;k<4;++k){
            const int ny=y+dy8[k],nx=x+dx8[k];
            if(ny<0||nx<0||ny>=rows||nx>=cols)continue;
            const int o=lab.get(ny*cols+nx);
            if(o&&o!=smallest)++border[o];
          }
      });
    int target = 0, best = 0;
    for (const auto &[o, b] : border)
      if (b > best) { best = b; target = o; }
    std::vector<std::pair<int,int>> ranges;
    for(int y=0;y<rows;++y){
      ranges.clear();
      lab.forRowRuns(y,0,cols,[&](int a,int b,Label l){if(l==smallest)ranges.emplace_back(a,b);});
      for(auto [a,b]:ranges)lab.fill(y*cols+a,b-a,static_cast<Label>(target));
    }
  }

}

template<class Store, class AllocateLabel>
void splitLargeZones(Store& lab, const compact_distance::Field& dist,
                     const SegmentationParams& params, double res, double px2,
                     int rows, int cols, int nextLabel, AllocateLabel& allocateLabel) {
  using Label = typename Store::value_type;
  constexpr bool hybrid = Store::is_hybrid;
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
      for(int y=0;y<rows;++y)
        lab.forRowRuns(y,0,cols,[&](int a,int b,Label l){
          if(!l)return;
          area[l]+=b-a;
          bounds[l]|=cv::Rect(a,y,b-a,1);
        });
      for (const auto &[l, a] : area)
        if (a >= splitMinPx) big.push_back(l);
    }
    for (int zid : big) {
      // Preserve the 2x2 block alignment of OpenCV's default 8-connected
      // component scan, including odd image borders. Empty padding does not
      // create components; foreground ordering stays the same as full-map.
      const cv::Rect roi = clearance_growth::alignedComponentRoi(bounds[zid], lab.size());
      if (roi.empty()) continue;
      cv::Mat1b zoneRoi;
      auto fillMask=[&](cv::Rect window,cv::Mat1b& out){
        const cv::Rect global=window+roi.tl();
        if constexpr(hybrid){
          out.create(window.size());out.setTo(0);
          for(int y=0;y<window.height;++y){
            auto*p=out.ptr<uchar>(y);
            lab.forRowRuns(global.y+y,global.x,global.br().x,[&](int a,int b,Label l){
              if(l==zid)std::fill(p+a-global.x,p+b-global.x,uchar(255));
            });
          }
        }else cv::compare(lab.mat()(global),zid,out,cv::CMP_EQ);
      };
      const compact_distance::View distRoi{dist, roi};
      cv::Mat1i part;
      int nparts = 0;
      {
        cv::Mat1b subRoi;
        std::optional<run_components::Components> cc;
        if(size_t(roi.area())>=1024U*1024U){
          compact_distance::SourceCoreRows provider(dist,roi,fillMask,
                                                   splitSteps,params.clearanceCutRatio);
          cc=run_components::Components::buildRows(roi.size(),8,
                                                    [&](int y){return provider.row(y);});
        }else{
          fillMask({0,0,roi.width,roi.height},zoneRoi);
          cc=buildCoreComponents(dist,roi,zoneRoi,splitSteps,params.clearanceCutRatio,subRoi);
        }
        if(cc){
          for (const auto &c : cc->components()) if (c.area >= subCorePx) ++nparts;
          if (nparts < 2) continue;
          part = cv::Mat1i::zeros(roi.size());
          int label = 0;
          for (int c = 0; c < int(cc->components().size()); ++c)
            if (cc->components()[c].area >= subCorePx) cc->paint(part, c, ++label);
        } else {
          if(zoneRoi.empty())fillMask({0,0,roi.width,roi.height},zoneRoi);
          if(subRoi.empty())subRoi=compact_distance::coreMask(dist,roi,zoneRoi,
                                                              splitSteps,params.clearanceCutRatio);
          cv::Mat sst, sc;
          const int ns = connectedComponentsWithStatsST(subRoi, part, sst, sc, 8, CV_32S);
          std::vector<int> remap(static_cast<size_t>(ns), 0);
          for (int c = 1; c < ns; ++c)
            if (sst.at<int>(c, cv::CC_STAT_AREA) >= subCorePx) remap[c] = ++nparts;
          if (nparts < 2) continue;
          for (int y = 0; y < roi.height; ++y) {
            int *p = part.ptr<int>(y);
            for (int x = 0; x < roi.width; ++x) p[x] = remap[p[x]];
          }
        }
      } // CCL stats and seed mask are no longer needed by the flood.
      if(zoneRoi.empty())fillMask({0,0,roi.width,roi.height},zoneRoi);
      floodLocalParts(part, zoneRoi, distRoi);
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
        for (int y = 0; y < roi.height; ++y) {
          auto *p = part.ptr<int>(y);
          for (int x = 0; x < roi.width; ++x) if (p[x] == smallest) p[x] = target;
        }
      }
      std::vector<uchar> present(static_cast<size_t>(nparts) + 1, 0);
      for (int y = 0; y < roi.height; ++y)
        for (int x = 0; x < roi.width; ++x)
          if (int q = part(y, x)) present[q] = 1;
      std::vector<int> qs;
      for (int q = 1; q <= nparts; ++q)
        if (present[q]) qs.push_back(q);
      // Preserve the old ascending part-ID order and paint in one scan.
      std::vector<Label> partIds(nparts + 1, 0);
      for (size_t i = 1; i < qs.size(); ++i) partIds[qs[i]] = allocateLabel();
      for(int y=0;y<roi.height;++y){
        const auto*p=part.ptr<int>(y);
        for(int x=0;x<roi.width;){const Label v=partIds[p[x]];int a=x++;while(x<roi.width&&partIds[p[x]]==v)++x;
          if(v)lab.fill((y+roi.y)*cols+roi.x+a,x-a,v);
        }
      }
    }
  }

}

template<class Store>
std::vector<ZoneMask> encodeZones(Store& lab, const compact_distance::Field& dist,
                                  LabelsInfo& labels, int rows, int cols, int nextLabel) {
  using Label = typename Store::value_type;
  // Compact zone IDs in the original ascending order and encode all zones
  // directly from the final raster in one row-major pass. No dense per-zone
  // mask is ever allocated by the clearance segmenter.
  std::vector<int> byId(static_cast<size_t>(nextLabel) + 1, -1);
  for(int y=0;y<rows;++y)
    lab.forRowRuns(y,0,cols,[&](int,int,Label l){if(l)byId[l]=0;});
  std::vector<ZoneMask> zones;
  for (int id = 1; id <= nextLabel; ++id) {
    if (byId[id] < 0) continue;
    byId[id] = static_cast<int>(zones.size());
    zones.emplace_back(byId[id] + 1, lab.size());
  }
  for(int y=0;y<rows;++y)
    lab.forRowRuns(y,0,cols,[&](int a,int b,Label l){if(l)zones[byId[l]].append(y,a,b);});


  labels = LabelsInfo{};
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
  }
  labels.numLabels = static_cast<int>(zones.size()) + 1;
  return zones;
}

template<class Store,class Area>
std::vector<ZoneMask>
segmentWithLabelStore(const Area &freeMask,const compact_distance::Field& dist,
                      LabelsInfo &labels,const SegmentationParams &params)
{
  using Label=typename Store::value_type;
  CV_Assert(!freeMask.empty());
  const double res = params.resolution > 0.0 ? params.resolution : 0.05;
  const int rows = freeMask.rows, cols = freeMask.cols;
  const double px2 = res * res;
  int nextLabel = 0;
  auto allocateLabel = [&]() -> Label {
    if (nextLabel >= std::numeric_limits<Label>::max()) throw LabelCapacityExceeded{};
    return static_cast<Label>(++nextLabel);
  };
  Store lab(freeMask);

  seedZoneCores(lab, freeMask, dist, params, res, px2, allocateLabel);
  growZoneCores(lab, freeMask, dist);
  const int minZonePx = std::max(1, static_cast<int>(std::lround(params.minZoneAreaM2 / px2)));
  labelUnreachedComponents(lab, freeMask, minZonePx, allocateLabel);
  mergeSmallZones(lab, rows, cols, minZonePx);
  splitLargeZones(lab, dist, params, res, px2, rows, cols, nextLabel, allocateLabel);
  return encodeZones(lab, dist, labels, rows, cols, nextLabel);
}

template<class Area>
std::vector<ZoneMask> segmentWithArea(const Area& freeMask,const compact_distance::Field& dist,
                                      LabelsInfo& labels,const SegmentationParams& params){
  // Try the narrow, exact label representation only when its savings are
  // material. Overflow (including late splits) restarts in the wide type.
  // The old 32-bit implementation remains the exact fallback.
  // RLE blocks trade a small amount of lookup work for much less memory
  // on large maps. Keep the contiguous fast path on ordinary maps.
  // Explicit 0/1 overrides support repeatable benchmarks and deployment.
  constexpr size_t hybridThreshold=16U*1024U*1024U;
  const char* overrideMode=std::getenv("MAPANNOTATOR_HYBRID_LABELS");
  bool useHybrid=freeMask.total()>=hybridThreshold;
  if(overrideMode && std::string(overrideMode)=="0")useHybrid=false;
  if(overrideMode && std::string(overrideMode)=="1")useHybrid=true;
  if(useHybrid) {
    try { return segmentWithLabelStore<HybridLabelGridFor<Area>>(freeMask,dist,labels,params); }
    catch (const LabelCapacityExceeded &) {}
  }
  if (freeMask.total() >= 1024U * 1024U) {
    try { return segmentWithLabelStore<DenseLabelGrid<short>>(freeMask,dist,labels,params); }
    catch (const LabelCapacityExceeded &) {}
  }
  return segmentWithLabelStore<DenseLabelGrid<int>>(freeMask,dist,labels,params);
}

} // namespace

std::vector<ZoneMask>
segmentByNormalizedClearance(const cv::Mat1b &srcBinary, LabelsInfo &labels,
                             const SegmentationParams &params)
{
  CV_Assert(!srcBinary.empty()&&srcBinary.type()==CV_8UC1);
  const auto dist=compact_distance::Field::build(srcBinary);
  return segmentWithArea(srcBinary,dist,labels,params);
}

std::vector<ZoneMask>
segmentByNormalizedClearancePacked(cv::Mat1b owned,LabelsInfo& labels,
                                    const SegmentationParams& params)
{
    CV_Assert(!owned.empty()&&owned.type()==CV_8UC1);
    const auto dist=compact_distance::Field::build(owned);
    const PackedArea freeMask(owned);
    owned.release();
    return segmentWithArea(freeMask,dist,labels,params);
}
