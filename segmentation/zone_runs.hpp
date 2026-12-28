#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <vector>
#include <opencv2/core.hpp>

// Lossless row-major raster of one zone. Each half-open horizontal interval
// is in the coordinate frame of the complete (aligned/cropped) label image.
// The frame is retained even when the zone is only a small part of it.
struct ZoneRun {
    int y;
    int x0;
    int x1;  // exclusive
};

class ZoneMask {
public:
    int label = 0;

    ZoneMask() = default;
    ZoneMask(int id, cv::Size frame) : label(id), frame_(frame) {
        CV_Assert(frame.width >= 0 && frame.height >= 0);
    }
    // Compatibility for callers/recovery that have an existing raster.
    // No full-size raster is retained by the zone.
    ZoneMask(int id, const cv::Mat1b &mask) : ZoneMask(id, mask.size()) {
        for (int y = 0; y < mask.rows; ++y) {
            const auto *row = mask.ptr<uchar>(y);
            for (int x = 0; x < mask.cols;) {
                while (x < mask.cols && !row[x]) ++x;
                const int begin = x;
                while (x < mask.cols && row[x]) ++x;
                if (begin < x) append(y, begin, x);
            }
        }
        finish();
    }

    cv::Size size() const { return frame_; }
    cv::Rect bounds() const { return bounds_; }
    const std::vector<ZoneRun> &runs() const { return runs_; }
    int64_t area() const { return area_; }
    int64_t sumX() const { return sumX_; }
    int64_t sumY() const { return sumY_; }

    // Append maximal disjoint runs in raster order. Adjacent intervals are
    // coalesced, so holes and disconnected components remain exact.
    void append(int y, int x0, int x1) {
        CV_Assert(y >= 0 && y < frame_.height &&
                  x0 >= 0 && x0 < x1 && x1 <= frame_.width);
        if (!runs_.empty()) {
            auto &last = runs_.back();
            CV_Assert(y > last.y || (y == last.y && x0 >= last.x1));
            if (last.y == y && last.x1 == x0) last.x1 = x1;
            else runs_.push_back({y, x0, x1});
        } else {
            runs_.push_back({y, x0, x1});
        }
        const int64_t count = x1 - x0;
        area_ += count;
        sumX_ += count * (int64_t(x0) + x1 - 1) / 2;
        sumY_ += count * y;
        bounds_ |= cv::Rect(x0, y, x1 - x0, 1);
    }

    void finish() { runs_.shrink_to_fit(); }

    bool contains(cv::Point p) const {
        const auto it = std::upper_bound(runs_.begin(), runs_.end(), p,
            [](cv::Point q, const ZoneRun &r) {
                return q.y < r.y || (q.y == r.y && q.x < r.x0);
            });
        if (it == runs_.begin()) return false;
        const auto &r = *std::prev(it);
        return r.y == p.y && p.x >= r.x0 && p.x < r.x1;
    }

    // Paint directly into an existing image (label raster or colour overlay).
    template<class T>
    void paint(cv::Mat_<T> &dst, const T &value) const {
        CV_Assert(dst.size() == frame_);
        for (const auto &r : runs_) {
            auto *row = dst.template ptr<T>(r.y);
            std::fill(row + r.x0, row + r.x1, value);
        }
    }

    // Optional one-zone scratch bitmap, used only for OpenCV operations that
    // need a raster (local contours and border filters).
    cv::Mat1b raster(const cv::Rect &roi) const {
        CV_Assert(roi.x >= 0 && roi.y >= 0 && roi.br().x <= frame_.width &&
                  roi.br().y <= frame_.height);
        cv::Mat1b out(roi.size(), uchar(0));
        for (const auto &r : runs_) {
            if (r.y < roi.y) continue;
            if (r.y >= roi.br().y) break;
            int begin = std::max(r.x0, roi.x), end = std::min(r.x1, roi.br().x);
            if (begin < end) {
                auto *row = out.ptr<uchar>(r.y - roi.y);
                std::fill(row + begin - roi.x, row + end - roi.x, uchar(255));
            }
        }
        return out;
    }

private:
    cv::Size frame_;
    cv::Rect bounds_;
    std::vector<ZoneRun> runs_;
    int64_t area_ = 0, sumX_ = 0, sumY_ = 0;
};
