#include "tracker.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tracking {
namespace {
using Matrix = std::vector<std::vector<double>>;

// Maximum weight rectangular assignment. Zero-weight columns allow rejection.
std::vector<int> assignment(const Matrix& weights) {
    const int n = static_cast<int>(weights.size());
    if (!n) return {};
    const int m = static_cast<int>(weights.front().size()) + n;
    std::vector<double> u(n+1), v(m+1);
    std::vector<int> owner(m+1), prev(m+1);
    for (int i = 1; i <= n; ++i) {
        owner[0] = i;
        int j = 0;
        std::vector<double> best(m+1, std::numeric_limits<double>::infinity());
        std::vector<bool> used(m+1);
        do {
            used[j] = true;
            const int row = owner[j];
            int k = 0;
            double delta = std::numeric_limits<double>::infinity();
            for (int c = 1; c <= m; ++c) {
                if (used[c]) continue;
                const double w = c <= m-n ? weights[row-1][c-1] : 0;
                const double cost = -w - u[row] - v[c];
                if (cost < best[c]) { best[c] = cost; prev[c] = j; }
                if (best[c] < delta) { delta = best[c]; k = c; }
            }
            for (int c = 0; c <= m; ++c) {
                if (used[c]) { u[owner[c]] += delta; v[c] -= delta; }
                else best[c] -= delta;
            }
            j = k;
        } while (owner[j]);
        do {
            const int k = prev[j];
            owner[j] = owner[k];
            j = k;
        } while (j);
    }
    std::vector<int> result(n, -1);
    for (int c = 1; c <= m-n; ++c)
        if (owner[c] && weights[owner[c]-1][c-1] > 0)
            result[owner[c]-1] = c-1;
    return result;
}

double peakSimilarity(const Shape& a, const Shape& b) {
    Matrix scores(a.peaks.size(), std::vector<double>(b.peaks.size()));
    for (size_t i = 0; i < a.peaks.size(); ++i)
        for (size_t j = 0; j < b.peaks.size(); ++j) {
            const auto& p = a.peaks[i];
            const auto& q = b.peaks[j];
            double d = std::hypot(p.x-q.x, p.y-q.y);
            double ratio = std::min(p.radius,q.radius) / std::max(p.radius,q.radius);
            if (d < 0.6 && ratio >= 0.5) scores[i][j] = ratio * (1-d/0.6);
        }
    auto matches = assignment(scores);
    double total = 0;
    for (size_t i = 0; i < matches.size(); ++i)
        if (matches[i] >= 0) total += scores[i][matches[i]];
    return 2*total / (a.peaks.size()+b.peaks.size());
}
} // namespace

void Track::remember(const Shape& observation) {
    if (!shape.cells.empty() && shape.cells != observation.cells &&
        std::find(history.begin(), history.end(), shape.cells) == history.end()) {
        if (history.size() == 3) history.erase(history.begin()+1);
        history.push_back(shape.cells);
    }
    shape = observation;
}

std::string Track::observeType(const std::string& observation) {
    if (composite) return type.empty() ? observation : type;
    if (type.empty() || type == "Unknown") type = observation;
    if (observation == type || observation == "Unknown") {
        pending.clear();
        votes = 0;
    } else {
        if (pending != observation) { pending = observation; votes = 0; }
        if (++votes >= 3) { type = observation; pending.clear(); votes = 0; }
    }
    return type;
}

std::map<int,int> Tracker::update(const std::map<int,Shape>& observations) {
    std::vector<int> ids, labels;
    // Index all templates, but infer merges only from the current one.
    using Slot = std::pair<size_t, size_t>;
    std::map<Cell, std::vector<Slot>> index;
    for (const auto& [id, t] : tracks) {
        for (auto cell : t.shape.cells) index[cell].emplace_back(ids.size(), 0);
        for (size_t k = 0; k < t.history.size(); ++k)
            for (auto cell : t.history[k]) index[cell].emplace_back(ids.size(), k+1);
        ids.push_back(id);
    }
    Matrix weights, coverage;
    for (const auto& [label, shape] : observations) {
        if (shape.cells.empty()) throw std::invalid_argument("empty zone footprint");
        labels.push_back(label);
        auto& row = weights.emplace_back(ids.size(), 0.0);
        auto& covered = coverage.emplace_back(ids.size(), 0.0);
        std::vector<std::array<size_t,4>> hits(ids.size());
        std::vector<Slot> touched;
        for (auto cell : shape.cells) {
            auto it = index.find(cell);
            if (it != index.end())
                for (auto [j,k] : it->second)
                    if (++hits[j].at(k) == 1) touched.emplace_back(j,k);
        }
        for (auto [j,k] : touched) {
            const auto intersection = hits[j][k];
            const auto& track = tracks.at(ids[j]);
            const auto& old = track.shape;
            const auto& cells = k ? track.history[k-1] : old.cells;
            const double iou = double(intersection)/(cells.size()+shape.cells.size()-intersection);
            // A precise historical match must beat two weak cross-assignments.
            // Small footprints can alias on the coarse grid, so retain peak scoring.
            if (cells.size() >= 4 && iou > 0.5) {
                double bonus = iou == 1.0 ? 8.0 : 2.0 + iou;
                if (!k) bonus += 0.01;
                row[j] = std::max(row[j],bonus);
            }
            if (k) continue;
            covered[j] = intersection;
            const double dice = 2*covered[j]/(shape.cells.size()+old.cells.size());
            covered[j] /= old.cells.size();
            const double score = old.peaks.empty() || shape.peaks.empty() ? dice :
                0.65*dice + 0.35*peakSimilarity(old,shape);
            if (score >= 0.28 || (covered[j] >= 0.7 && dice >= 0.15)) row[j] = std::max(row[j],score);
        }
    }
    auto matched = assignment(weights);
    std::set<int> taken;
    for (int j : matched) if (j >= 0) taken.insert(ids[j]);
    for (auto& [id,t] : tracks) {
        t.state = "missing";
        t.mergedInto = 0;
        t.composite = false;
    }
    std::map<int,int> result;
    for (size_t i = 0; i < labels.size(); ++i) {
        if (matched[i] < 0 && next == std::numeric_limits<int>::max())
            throw std::overflow_error("zone ID space exhausted");
        const int id = matched[i] < 0 ? next++ : ids[matched[i]];
        result[labels[i]] = id;
        auto& t = tracks[id];
        t.state = "active";
        for (size_t j = 0; j < ids.size(); ++j) {
            if (taken.count(ids[j]) || coverage[i][j] < 0.65) continue;
            auto& child = tracks.at(ids[j]);
            child.state = "merged";
            child.mergedInto = id;
            t.composite = true;
        }
        // Preserve BOTH templates through a temporary merge.
        if (!t.composite || t.shape.cells.empty()) t.remember(observations.at(labels[i]));
    }
    return result;
}
} // namespace tracking
