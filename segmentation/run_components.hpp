#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>
#include <opencv2/core.hpp>

namespace run_components {

// Horizontal half-open intervals, shared by labeling, filtering and local
// component extraction. A component label is index + 1 (zero = background).
class Components {
public:
    struct Run {
        int y, begin, end;
        int parent; // DSU parent until finalized; component index afterward
        int next;
    };
    struct Component {
        cv::Rect bounds;
        int area = 0;
        int first = -1;
        int order = std::numeric_limits<int>::max();
    };

    // Refuse dense/pathologically fragmented inputs if the interval payload
    // is not cheaper than the corresponding 32-bit label raster. Callers
    // must then use their usual exact dense CCL implementation.
    static std::optional<Components> build(const cv::Mat1b &mask, int connectivity,
                                            size_t limit = 0) {
        return buildRows(mask.size(), connectivity,
                         [&](int y) { return mask.ptr<unsigned char>(y); }, limit);
    }

    // Sequential row providers may generate a bounded stripe on demand,
    // eliminating the dense binary input raster completely.
    template<class Row>
    static std::optional<Components> buildRows(cv::Size size, int connectivity,
                                                Row rowAt, size_t limit = 0) {
        CV_Assert(connectivity == 4 || connectivity == 8);
        const size_t total = size_t(size.width)*size.height;
        if (total > static_cast<size_t>(std::numeric_limits<int>::max()))
            return std::nullopt;
        if (!limit) limit = total * sizeof(int);
        Components out;
        const int padding = connectivity == 8 ? 1 : 0;
        int prevBegin = 0, prevEnd = 0;
        for (int y = 0; y < size.height; ++y) {
            const auto *row = rowAt(y);
            const int curBegin = static_cast<int>(out.runs_.size());
            int prev = prevBegin;
            for (int x = 0; x < size.width;) {
                while (x < size.width && !row[x]) ++x;
                if (x == size.width) break;
                const int begin = x++;
                while (x < size.width && row[x]) ++x;
                const int idx = static_cast<int>(out.runs_.size());
                if (!reserveOne(out.runs_, limit)) return std::nullopt;
                out.runs_.push_back({y, begin, x, idx, -1});
                while (prev < prevEnd && out.runs_[prev].end <= begin - padding) ++prev;
                for (int j = prev; j < prevEnd && out.runs_[j].begin < x + padding; ++j)
                    out.join(idx, j);
            }
            prevBegin = curBegin;
            prevEnd = static_cast<int>(out.runs_.size());
        }
        // Flatten every run before repurposing parent indices.
        int roots = 0;
        for (int i = 0; i < static_cast<int>(out.runs_.size()); ++i) {
            out.runs_[i].parent = out.root(i);
            if (out.runs_[i].parent == i) ++roots;
        }
        // A temporary root-ID mapping is unnecessary: roots precede all
        // descendants because join always assigns the smaller root.
        const size_t componentBytes = static_cast<size_t>(roots) * sizeof(Component);
        if (out.storageBytes() > limit || componentBytes > limit - out.storageBytes())
            return std::nullopt;
        out.components_.reserve(roots);
        const int orderWidth = connectivity == 8 ? (size.width + 1) / 2 : size.width;
        const int scale = connectivity == 8 ? 2 : 1;
        for (int i = 0; i < static_cast<int>(out.runs_.size()); ++i) {
            auto &r = out.runs_[i];
            const int rroot = r.parent;
            if (rroot == i) {
                r.parent = static_cast<int>(out.components_.size());
                out.components_.push_back({});
            } else {
                r.parent = out.runs_[rroot].parent;
            }
            auto &c = out.components_[r.parent];
            const cv::Rect runRect(r.begin, r.y, r.end-r.begin, 1);
            c.bounds = c.bounds.empty() ? runRect : (c.bounds | runRect);
            c.area += r.end-r.begin;
            c.order = std::min(c.order, (r.y / scale) * orderWidth + r.begin / scale);
            r.next = c.first;
            c.first = i;
        }
        // OpenCV default 8-connectivity uses BBDT's raster order of 2x2
        // blocks, not pixel raster order. Its IDs influence later tie-breaks.
        std::sort(out.components_.begin(), out.components_.end(),
                  [](const Component &a, const Component &b) { return a.order < b.order; });
        for (int c = 0; c < roots; ++c)
            for (int i = out.components_[c].first; i >= 0; i = out.runs_[i].next)
                out.runs_[i].parent = c;
        return out;
    }

    const std::vector<Component>& components() const { return components_; }
    const std::vector<Run>& runs() const { return runs_; }
    size_t storageBytes() const {
        return runs_.capacity()*sizeof(Run) + components_.capacity()*sizeof(Component);
    }
    template<class Fn>
    void forRuns(int component, Fn fn) const {
        for (int i = components_[component].first; i >= 0; i = runs_[i].next)
            fn(runs_[i]);
    }
    // Allows direct painting into an existing destination, avoiding a
    // full-map temporary component mask for every selected component.
    template<class T>
    void paint(cv::Mat_<T> &dst, int component, T value, cv::Point offset = {}) const {
        forRuns(component, [&](const Run &r) {
            auto *p = dst.template ptr<T>(r.y-offset.y);
            std::fill(p+r.begin-offset.x, p+r.end-offset.x, value);
        });
    }

private:
    std::vector<Run> runs_;
    std::vector<Component> components_;

    template<class T>
    static bool reserveOne(std::vector<T> &v, size_t limit) {
        if (v.size() < v.capacity()) return true;
        const size_t maxCapacity = limit / sizeof(T);
        if (v.size() >= maxCapacity) return false;
        // Count both old and new buffers in peak allocated payload during
        // reallocation. This can conservatively trigger exact dense fallback.
        if (maxCapacity <= 2*v.capacity()) return false;
        size_t cap = std::min(std::max<size_t>(64, v.capacity()*2),
                              maxCapacity-v.capacity());
        v.reserve(cap);
        return true;
    }
    int root(int p) {
        while (runs_[p].parent != p) {
            runs_[p].parent = runs_[runs_[p].parent].parent;
            p = runs_[p].parent;
        }
        return p;
    }
    void join(int a, int b) {
        a = root(a);
        b = root(b);
        if (a != b) runs_[std::max(a,b)].parent = std::min(a,b);
    }
};

inline cv::Mat1b filter(const Components &cc, cv::Size size, double threshold) {
    cv::Mat1b result(size, static_cast<unsigned char>(0));
    for (int c = 0; c < static_cast<int>(cc.components().size()); ++c)
        if (cc.components()[c].area >= threshold)
            cc.paint(result, c, static_cast<unsigned char>(255));
    return result;
}

} // namespace run_components
