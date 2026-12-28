#pragma once

#include <algorithm>
#include <vector>
#include <limits>
#include <opencv2/core.hpp>

namespace clearance_growth {

// First flood only. The priority is the minimum clearance on the path from
// its core (the bottleneck), rather than the clearance at its current pixel.
// At equal bottleneck, the shorter path since the last decrease wins. This
// prevents a front from gaining priority again just beyond a narrow saddle.
// No new seeds, masks or post-processing: only the existing frontier queue.
template<class Distance>
inline void growByPathClearance(cv::Mat1i &labels, const cv::Mat1b &area,
                                const Distance &dist) {
    const int rows = labels.rows, cols = labels.cols;
    CV_Assert(area.size() == labels.size() && dist.size() == labels.size());
    CV_Assert(labels.total() <= static_cast<size_t>(std::numeric_limits<int>::max()));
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
    // The raster is private to this flood. Zero is an unseen cell, a negative
    // value is -(heap index + 1) for a pending cell, a positive value is a
    // final zone label. This avoids an extra full-map position array.
    std::vector<Item> frontier;
    int *linear = labels.isContinuous() ? labels.ptr<int>() : nullptr;
    auto at = [&](int idx) -> int & {
        return linear ? linear[idx] : labels(idx / cols, idx % cols);
    };
    auto index = [&](size_t i) {
        at(frontier[i].idx) = -static_cast<int>(i + 1);
    };
    auto siftUp = [&](size_t pos) {
        Item item = frontier[pos];
        while (pos > 0) {
            const size_t parent = (pos - 1) / 2;
            if (!(frontier[parent] < item)) break;
            frontier[pos] = frontier[parent];
            index(pos);
            pos = parent;
        }
        frontier[pos] = item;
        index(pos);
    };
    auto offer = [&](const Item &item) {
        const int existing = at(item.idx);
        if (existing > 0) return;
        if (existing == 0) {
            frontier.push_back(item);
            siftUp(frontier.size() - 1);
        } else {
            const size_t pos = static_cast<size_t>(-existing - 1);
            if (frontier[pos] < item) {
                frontier[pos] = item;
                siftUp(pos);
            }
        }
    };
    auto pop = [&]() {
        const Item result = frontier.front();
        const Item last = frontier.back();
        frontier.pop_back();
        if (!frontier.empty()) {
            size_t pos = 0, child = 1;
            while (child < frontier.size()) {
                if (child + 1 < frontier.size() && frontier[child] < frontier[child + 1])
                    ++child;
                if (!(last < frontier[child])) break;
                frontier[pos] = frontier[child];
                index(pos);
                pos = child;
                child = pos * 2 + 1;
            }
            frontier[pos] = last;
            index(pos);
        }
        // Final assignment cannot be superseded by a worse offer.
        at(result.idx) = result.label;
        return result;
    };
    auto enqueue = [&](int y, int x, int label, float capacity, float depth) {
        for (int k = 0; k < 8; ++k) {
            const int ny = y + dy[k], nx = x + dx[k];
            if (ny < 0 || nx < 0 || ny >= rows || nx >= cols ||
                !area(ny, nx) || labels(ny, nx) > 0) continue;
            const float nextCapacity = std::min(capacity, dist(ny, nx));
            const float step = k < 4 ? 1.f : 1.41421356237f;
            const float nextDepth = (nextCapacity < capacity ? 0.f : depth) + step;
            offer({nextCapacity, nextDepth, ny * cols + nx, label});
        }
    };
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x)
            if (labels(y, x) > 0 && area(y, x))
                enqueue(y, x, labels(y, x), dist(y, x), 0.f);
    while (!frontier.empty()) {
        const auto item = pop();
        const int y = item.idx / cols, x = item.idx % cols;
        enqueue(y, x, item.label, item.capacity, item.depth);
    }
}

} // namespace clearance_growth
