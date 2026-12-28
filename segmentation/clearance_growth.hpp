#pragma once

#include <algorithm>
#include <queue>
#include <opencv2/core.hpp>

namespace clearance_growth {

// First flood only. The priority is the minimum clearance on the path from
// its core (the bottleneck), rather than the clearance at its current pixel.
// At equal bottleneck, the shorter path since the last decrease wins. This
// prevents a front from gaining priority again just beyond a narrow saddle.
// No new seeds, masks or post-processing: only the existing frontier queue.
inline void growByPathClearance(cv::Mat1i &labels, const cv::Mat1b &area,
                                const cv::Mat1f &dist) {
    const int rows = labels.rows, cols = labels.cols;
    CV_Assert(area.size() == labels.size() && dist.size() == labels.size());
    static const int dx[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    static const int dy[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    struct Item {
        float capacity;
        float depth;
        int idx;
        int label;
        bool operator<(const Item &o) const {
            if (capacity != o.capacity) return capacity < o.capacity;
            if (depth != o.depth) return depth > o.depth;
            if (label != o.label) return label > o.label;
            return idx > o.idx;
        }
    };
    std::priority_queue<Item> frontier;
    auto enqueue = [&](int y, int x, int label, float capacity, float depth) {
        for (int k = 0; k < 8; ++k) {
            const int ny = y + dy[k], nx = x + dx[k];
            if (ny < 0 || nx < 0 || ny >= rows || nx >= cols ||
                !area(ny, nx) || labels(ny, nx)) continue;
            const float nextCapacity = std::min(capacity, dist(ny, nx));
            const float step = k < 4 ? 1.f : 1.41421356237f;
            const float nextDepth = (nextCapacity < capacity ? 0.f : depth) + step;
            frontier.push({nextCapacity, nextDepth, ny * cols + nx, label});
        }
    };
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x)
            if (labels(y, x) && area(y, x))
                enqueue(y, x, labels(y, x), dist(y, x), 0.f);
    while (!frontier.empty()) {
        const auto item = frontier.top();
        frontier.pop();
        const int y = item.idx / cols, x = item.idx % cols;
        if (labels(y, x)) continue;
        labels(y, x) = item.label;
        enqueue(y, x, item.label, item.capacity, item.depth);
    }
}

} // namespace clearance_growth
