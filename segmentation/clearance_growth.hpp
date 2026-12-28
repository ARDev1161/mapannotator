#pragma once

#include <algorithm>
#include <vector>
#include <limits>
#include <type_traits>
#include <opencv2/core.hpp>
#include "radix_frontier.hpp"

namespace clearance_growth {

// First flood only. The priority is the minimum clearance on the path from
// its core (the bottleneck), rather than the clearance at its current pixel.
// At equal bottleneck, the shorter path since the last decrease wins. This
// prevents a front from gaining priority again just beyond a narrow saddle.
// No new seeds, masks or post-processing: only the existing frontier queue.
template<class Grid, class Distance,class Area>
inline void growOnGrid(Grid &labels, const Area &area,
                                const Distance &dist) {
    using Label = typename Grid::value_type;
    static_assert(std::is_same_v<Label, int> || std::is_same_v<Label, short>);
    constexpr bool narrow = std::is_same_v<Label, short>;
    const int rows = labels.rows(), cols = labels.cols();
    CV_Assert(area.size() == cv::Size(cols, rows) && dist.size() == cv::Size(cols, rows));
    CV_Assert(labels.total() <= static_cast<size_t>(std::numeric_limits<int>::max()));
    static const int dx[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    static const int dy[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    struct Item {
        float capacity;
        float depth;
        int idx;
        // Narrow labels and chunk-local pending slot fit in one int32.
        // Keep the item size at 16 bytes while eliminating a label-grid
        // lookup on every heap move. Slot never affects priority ordering.
        int labelSlot;
        int label() const {
            if constexpr (narrow) return labelSlot & 0xffff;
            else return labelSlot;
        }
        int slot() const { return labelSlot >> 16; }
        void setSlot(int slot) { labelSlot = (labelSlot & 0xffff) | (slot << 16); }
        bool operator<(const Item &o) const {
            if (capacity != o.capacity) return capacity < o.capacity;
            if (depth != o.depth) return depth > o.depth;
            if (label() != o.label()) return label() > o.label();
            return idx > o.idx;
        }
    };
    // Zero = unseen, positive = assigned. Wide labels retain a negative
    // heap index directly. Narrow labels instead retain a negative slot
    // into a small per-chunk index table, limited by the chunk's cell count.
    // Slots are reused as fronts advance; no raster-sized heap index array.
    constexpr int chunkShift = 14;
    constexpr int chunkSize = 1 << chunkShift;
    struct Chunk {
        std::vector<int> positions;
        int free = -1, used = 0;
        int allocate() {
            ++used;
            if (free >= 0) {
                int id = free;
                free = positions[id];
                return id;
            }
            CV_Assert(positions.size() < chunkSize);
            positions.push_back(-1);
            return int(positions.size()) - 1;
        }
        void release(int id) {
            positions[id] = free; free = id;
            if (--used == 0 && positions.capacity() > 256) {
                std::vector<int>().swap(positions);
                free = -1;
            }
        }
    };
    std::vector<Chunk> chunks;
    if constexpr (narrow) chunks.resize((labels.total() + chunkSize - 1) / chunkSize);
    std::vector<Item> frontier;
    auto at = [&](int idx) { return labels.get(idx); };
    auto setAt = [&](int idx, Label v) {labels.set(idx,v);};
    auto index = [&](size_t i) {
        const int idx = frontier[i].idx;
        if constexpr (narrow) {
            chunks[idx >> chunkShift].positions[frontier[i].slot()] = int(i);
        } else setAt(idx, -static_cast<int>(i + 1));
    };
    // The comparator is a total order (the pixel index breaks every tie).
    // A 4-ary indexed heap preserves the exact popped item sequence while
    // reducing the number of moves and chunk-position updates per sift.
    constexpr size_t arity=Grid::is_hybrid?4:2;
    auto siftUp = [&](size_t pos) {
        Item item = frontier[pos];
        while (pos > 0) {
            const size_t parent = (pos - 1) / arity;
            if (!(frontier[parent] < item)) break;
            frontier[pos] = frontier[parent];
            index(pos);
            pos = parent;
        }
        frontier[pos] = item;
        index(pos);
    };
    auto offer = [&](Item item) {
        const int existing = at(item.idx);
        if (existing > 0) return;
        if (existing == 0) {
            if constexpr (narrow) {
                const int slot = chunks[item.idx >> chunkShift].allocate();
                setAt(item.idx, static_cast<Label>(-slot - 1));
                item.setSlot(slot);
            }
            frontier.push_back(item);
            siftUp(frontier.size() - 1);
        } else {
            const size_t pos = narrow
                ? static_cast<size_t>(chunks[item.idx >> chunkShift].positions[-existing - 1])
                : static_cast<size_t>(-existing - 1);
            if (frontier[pos] < item) {
                if constexpr (narrow) item.setSlot(-existing - 1);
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
                size_t best=child;
                if constexpr(arity==2){
                    if (child + 1 < frontier.size() && frontier[child] < frontier[child + 1])
                        ++best;
                }else{
                    const size_t end=std::min(child+arity,frontier.size());
                    for(size_t i=child+1;i<end;++i)
                        if(frontier[best]<frontier[i])best=i;
                }
                if (!(last < frontier[best])) break;
                frontier[pos] = frontier[best];
                index(pos);
                pos = best;
                child = pos * arity + 1;
            }
            frontier[pos] = last;
            index(pos);
        }
        // Final assignment cannot be superseded by a worse offer.
        if constexpr (narrow)
            chunks[result.idx >> chunkShift].release(result.slot());
        setAt(result.idx, static_cast<Label>(result.label()));
        return result;
    };
    auto enqueue = [&](int y, int x, int label, float capacity, float depth) {
        for (int k = 0; k < 8; ++k) {
            const int ny = y + dy[k], nx = x + dx[k];
            if (ny < 0 || nx < 0 || ny >= rows || nx >= cols ||
                !area(ny, nx) || labels.finalized(ny*cols+nx)) continue;
            const float nextCapacity = std::min(capacity, dist(ny, nx));
            const float step = k < 4 ? 1.f : 1.41421356237f;
            const float nextDepth = (nextCapacity < capacity ? 0.f : depth) + step;
            offer({nextCapacity, nextDepth, ny * cols + nx, label});
        }
    };
    labels.forSeeds([&](int y,int x,Label label){
        if(area(y,x))enqueue(y,x,label,dist(y,x),0.f);
    });
    while (!frontier.empty()) {
        const auto item = pop();
        const int y = item.idx / cols, x = item.idx % cols;
        enqueue(y, x, item.label(), item.capacity, item.depth);
    }
}

// Existing matrix users share the same priority and frontier implementation.
template<class Label> struct MatGridAccess {
    using value_type=Label;
    static constexpr bool is_hybrid=false;
    cv::Mat_<Label>& data;
    Label* linear;
    explicit MatGridAccess(cv::Mat_<Label>& m):data(m),linear(m.isContinuous()?m.template ptr<Label>():nullptr){}
    int rows()const{return data.rows;} int cols()const{return data.cols;}
    size_t total()const{return data.total();}
    Label get(int i)const{return linear?linear[i]:data(i/data.cols,i%data.cols);}
    void set(int i,Label v){if(linear)linear[i]=v;else data(i/data.cols,i%data.cols)=v;}
    bool finalized(int i)const{return get(i)>0;}
    template<class Fn>void forSeeds(Fn fn){
        for(int y=0;y<rows();++y)for(int x=0;x<cols();++x)
            if(auto l=get(y*cols()+x);l>0)fn(y,x,l);
    }
};

template<class Label,class Distance,class Area>
inline void growByPathClearance(cv::Mat_<Label>& labels,const Area& area,const Distance& dist){
    MatGridAccess<Label> grid(labels);
    if(labels.total() <= (size_t(1)<<24)) growRadix(grid,area,dist);
    else growOnGrid(grid,area,dist);
}

} // namespace clearance_growth
