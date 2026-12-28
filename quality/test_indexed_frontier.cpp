
#include <algorithm>
#include <queue>
#include <opencv2/core.hpp>
// Reference implementation from f2e14d9, used only as a regression oracle.

namespace old_clearance_growth {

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

} // namespace old_clearance_growth

#include "../segmentation/clearance_growth.hpp"
#include <random>
#include <iostream>
#include <opencv2/imgproc.hpp>
struct ReadCountingDistance {
    cv::Mat1f values;
    mutable size_t calls=0;
    cv::Size size()const{return values.size();}
    float operator()(int y,int x)const{++calls;return values(y,x);}
};

int main() {
    cv::setNumThreads(1);
    std::mt19937 rng(103);
    for (int i=0; i<1000; ++i) {
        int rows=2+rng()%70, cols=2+rng()%70;
        cv::Mat1b area(rows,cols,uchar(0));
        cv::Mat1i seed(rows,cols,0);
        for(int y=0;y<rows;++y)for(int x=0;x<cols;++x){
            if(rng()%100 < 68) {
                area(y,x)=255;
                if(rng()%100<5) seed(y,x)=1+rng()%8;
            }
        }
        cv::Mat1f dist;
        cv::distanceTransform(area,dist,cv::DIST_L2,cv::DIST_MASK_PRECISE);
        cv::Mat1i old=seed.clone(), targetBacking(rows+2,cols+2,0);
        cv::Mat1i target=targetBacking(cv::Rect(1,1,cols,rows));
        seed.copyTo(target);
        old_clearance_growth::growByPathClearance(old,area,dist);
        clearance_growth::growByPathClearance(target,area,dist);
        CV_Assert(cv::norm(old,target,cv::NORM_INF)==0);
        // A low strict-depth cutoff exercises the radix bucket's exact
        // local heap path without constructing a 2^24-pixel-long corridor.
        cv::Mat1i forced=seed.clone();
        clearance_growth::MatGridAccess<int> forcedGrid(forced);
        clearance_growth::growRadix<2>(forcedGrid,area,dist);
        CV_Assert(cv::norm(old,forced,cv::NORM_INF)==0);
        cv::Mat1s compactBacking(rows+2,cols+2,short(0));
        cv::Mat1s compact=compactBacking(cv::Rect(1,1,cols,rows));
        seed.convertTo(compact,CV_16S);
        clearance_growth::growByPathClearance(compact,area,dist);
        cv::Mat1i converted; compact.convertTo(converted,CV_32S);
        CV_Assert(cv::norm(old,converted,cv::NORM_INF)==0);
        cv::Mat1s forceNarrow;seed.convertTo(forceNarrow,CV_16S);
        clearance_growth::MatGridAccess<short> forceNarrowGrid(forceNarrow);
        clearance_growth::growRadix<2>(forceNarrowGrid,area,dist);
        forceNarrow.convertTo(converted,CV_32S);
        CV_Assert(cv::norm(old,converted,cv::NORM_INF)==0);
    }
    // More than 32K simultaneous frontier cells and multiple chunks:
    // the narrow raster must not encode global heap positions.
    cv::Mat1b area(512,512,uchar(255));
    cv::Mat1f dist(area.size(),1.f);
    cv::Mat1i wide(area.size(),0);
    for (int y=0;y<wide.rows;++y)
        for (int x=0;x<wide.cols;++x)
            if ((x+y)%2==0) wide(y,x)=1+(y+x)%127;
    cv::Mat1s narrow;wide.convertTo(narrow,CV_16S);
    clearance_growth::growByPathClearance(wide,area,dist);
    clearance_growth::growByPathClearance(narrow,area,dist);
    cv::Mat1i result; narrow.convertTo(result,CV_32S);
    CV_Assert(cv::norm(wide,result,cv::NORM_INF)==0);
    // An equal-clearance plateau never needs to reread the distance of a
    // pending cell: the prior offer already proves its clearance is enough.
    cv::Mat1b plateau(257,269,uchar(255));
    cv::Mat1i plateauLabels(plateau.size(),0);
    plateauLabels(0,0)=1;plateauLabels(256,268)=2;
    ReadCountingDistance counted{cv::Mat1f(plateau.size(),1.f)};
    clearance_growth::growByPathClearance(plateauLabels,plateau,counted);
    CV_Assert(cv::countNonZero(plateauLabels)==int(plateau.total()));
    CV_Assert(counted.calls<=plateau.total());
    std::cout<<"1000 randomized reference comparisons exact for wide and narrow rasters; >32K concurrent frontier test passed\n";
}
