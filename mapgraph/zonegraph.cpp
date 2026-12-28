/*-----------------------------------------------------------------------------
 *  zone_graph.cpp
 *---------------------------------------------------------------------------*/
#include "zonegraph.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace mapping {

/* ===== ZoneNode =========================================================== */
ZoneNode::ZoneNode(ZoneId id,
                   ZoneType type,
                   double area,
                   double perimeter,
                   cv::Point2d centroid,
                   std::vector<std::vector<cv::Point2d>> contours,
                   std::optional<AABB> bbox,
                   std::string label)
    : id_{id}
    , type_{type}
    , area_{area}
    , perimeter_{perimeter}
    , centroid_{centroid}
    , contours_{std::move(contours)}
    , bbox_{std::move(bbox)}
    , label_{std::move(label)}
{}

void ZoneNode::addPassage(const NodePtr& neighbour, double width_m,
                          const std::vector<cv::Point2d>& chain_code)
{
    /* search existing entry */
    for (auto& p : passages_)
    {
        auto sp = p.neighbour.lock();
        if (sp && sp->id() == neighbour->id())
        {
            p.widths_m.push_back(width_m);
            p.chain_codes.push_back(chain_code);
            return;
        }
    }
    passages_.push_back({neighbour, {width_m}, {chain_code}});
}

void ZoneNode::removePassageTo(const NodePtr& neighbour, double width_m)
{
    auto isClose = [](double a, double b, double eps=1e-5){
        return std::fabs(a-b)<=eps;
    };

    passages_.erase(
        std::remove_if(passages_.begin(), passages_.end(),
            [&](Passage& p)
            {
                auto sp = p.neighbour.lock();
                if (!sp || sp->id() != neighbour->id()) return false;

                /* remove only the width requested; NaN  => remove all */
                if (std::isnan(width_m))
                {
                    return true; // erase whole passage
                }

                for (size_t i=p.widths_m.size(); i>0; --i) {
                    if (isClose(p.widths_m[i-1],width_m)) {
                        p.widths_m.erase(p.widths_m.begin()+i-1);
                        p.chain_codes.erase(p.chain_codes.begin()+i-1);
                    }
                }
                return p.widths_m.empty();

            }),
            passages_.end());
}

ZoneFeatures ZoneNode::features() const noexcept
{
    ZoneFeatures f{};
    f.A  = area_;
    f.P  = perimeter_;
    f.C  = (perimeter_ > 1e-6)
          ? (4.0 * M_PI * area_) / (perimeter_ * perimeter_)
          : 0.0;

    /* AR вычисляем по bbox, если он есть */
    if (aspect_ratio_)
        f.AR = *aspect_ratio_;
    else if (bbox_)
    {
        double w = bbox_->width();
        double h = bbox_->height();
        f.AR = (h > 1e-6) ? std::max(w, h) / std::min(w, h) : 1.0;
    }
    else
        f.AR = 1.0;

    f.N = static_cast<int>(passages_.size());

    /* ширины проходов */
    double sum = 0.0, minw = std::numeric_limits<double>::max();
    int    cnt = 0;
    f.L=length_m_; f.W=width_m_;
    double minS=std::numeric_limits<double>::infinity(),maxS=-minS;
    double minT=minS,maxT=-minT;
    int positioned=0;
    double biggest=0., second=0., third=0.;
    for (const auto& pas : passages_) {
        bool observed=false;
        for (size_t i=0;i<pas.widths_m.size();++i) {
            const double w=pas.widths_m[i];
            sum  += w;
            minw = std::min(minw, w);
            ++cnt;
            if(w<=0.)continue;
            ++f.D;
            observed=true;
            if(i>=pas.chain_codes.size()||pas.chain_codes[i].empty())continue;
            const auto& points=pas.chain_codes[i];
            const auto mid=((points.front()-centroid_)+(points.back()-centroid_))*.5;
            const double s=mid.dot(major_axis_);
            const double t=mid.x*(-major_axis_.y)+mid.y*major_axis_.x;
            minS=std::min(minS,s);maxS=std::max(maxS,s);
            minT=std::min(minT,t);maxT=std::max(maxT,t);
            ++positioned;
        }
        if(observed)if(auto neighbour=pas.neighbour.lock()) {
            const double a=neighbour->area();
            if(a>biggest){third=second;second=biggest;biggest=a;}
            else if(a>second){third=second;second=a;}
            else if(a>third)third=a;
        }
    }
    f.B=area_>0.?third/area_:0.;
    f.w_avg = cnt ? sum / cnt : 0.0;
    f.w_min = cnt ? minw      : 0.0;
    if(positioned>=2) {
        if(f.L>0.)f.S=std::clamp((maxS-minS)/f.L,0.,1.);
        if(f.W>0.)f.T=std::clamp((maxT-minT)/f.W,0.,1.);
    }

    return f;
}

/* ===== ZoneGraph ========================================================== */
NodePtr ZoneGraph::addNode(ZoneId id,
                           ZoneType type,
                           double area,
                           double perimeter,
                           cv::Point2d centroid,
                           std::vector<std::vector<cv::Point2d>> contours,
                           std::optional<AABB> bbox,
                           std::string label)
{
    auto node = std::make_shared<ZoneNode>(id, type, area, perimeter,
                                           centroid, std::move(contours),
                                           std::move(bbox), std::move(label));
    nodes_.emplace(node->id(), node);
    return node;
}

bool ZoneGraph::removeNode(ZoneId id)
{
    auto it = nodes_.find(id);
    if (it == nodes_.end()) return false;

    NodePtr victim = it->second;

    /* remove references from all other nodes */
    for (auto& kv : nodes_)
        kv.second->removePassageTo(victim, std::numeric_limits<double>::quiet_NaN());

    nodes_.erase(it);
    return true;
}

bool ZoneGraph::connectZones(ZoneId a, ZoneId b, double width_m)
{
    return connectZones(a,b,width_m,{});
}

bool ZoneGraph::connectZones(ZoneId a, ZoneId b, double width_m,
                             const std::vector<cv::Point2d>& chain_code)
{
    auto na = getNode(a);
    auto nb = getNode(b);
    if (!na || !nb) return false;

    na->addPassage(nb, width_m, chain_code);
    nb->addPassage(na, width_m, chain_code);
    return true;
}

bool ZoneGraph::disconnectZones(ZoneId a, ZoneId b, double width_m)
{
    auto na = getNode(a);
    auto nb = getNode(b);
    if (!na || !nb) return false;

    na->removePassageTo(nb, width_m);
    nb->removePassageTo(na, width_m);
    return true;
}

NodePtr ZoneGraph::getNode(ZoneId id) const
{
    auto it = nodes_.find(id);
    return (it == nodes_.end()) ? nullptr : it->second;
}

std::vector<NodePtr> ZoneGraph::allNodes() const
{
    std::vector<NodePtr> vec;
    vec.reserve(nodes_.size());
    for (auto& kv : nodes_) vec.push_back(kv.second);
    return vec;
}

/* ===== helpers ============================================================ */
bool ZoneGraph::equalDouble(double a, double b, double eps)
{
    return std::fabs(a - b) <= eps;
}

} // namespace mapping
