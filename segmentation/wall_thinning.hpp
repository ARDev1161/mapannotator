#pragma once
#include <array>
#include <limits>
#include <opencv2/core.hpp>
#include <vector>

namespace wall_thinning {
// Zhang-Suen's two phases, applied synchronously to changed neighborhoods.
constexpr auto deletionRule() {
  std::array<std::array<bool, 256>, 2> lut{};
  for (unsigned w = 0; w < 256; ++w) {
    int neighbors = 0, transitions = 0;
    for (int i = 0; i < 8; ++i) {
      neighbors += (w >> i) & 1u;
      transitions += !((w >> i) & 1u) && ((w >> ((i + 1) % 8)) & 1u);
    }
    if (transitions != 1 || neighbors < 2 || neighbors > 6)
      continue;
    lut[0][w] = (w & 21) != 21 && (w & 84) != 84; // N/E/S, E/S/W
    lut[1][w] = (w & 69) != 69 && (w & 81) != 81; // N/E/W, N/S/W
  }
  return lut;
}
inline cv::Mat1b frontier(const cv::Mat1b &mask) {
  CV_Assert(mask.total() <=
            static_cast<size_t>(std::numeric_limits<int>::max()));
  auto out = mask.clone(); // 0/255; non-contiguous inputs accepted
  const int rows = out.rows, w = out.cols;
  if (rows <= 2 || w <= 2)
    return out;
  auto *a = out.ptr<uchar>();
  static constexpr auto lut = deletionRule();
  const int offset[8] = {-w, 1 - w, 1, 1 + w, w, w - 1, -1, -1 - w};
  auto word = [&](int i) {
    unsigned code = 0;
    for (int k = 0; k < 8; ++k)
      code |= unsigned(a[i + offset[k]] != 0) << k;
    return code;
  };
  std::vector<int> q[2], scan, remove;
  std::vector<uchar> flags(out.total(), 0);
  auto queue = [&](int p, int phase) {
    const uchar bit = uchar(1u << phase);
    if (!(flags[p] & bit)) {
      q[phase].push_back(p);
      flags[p] |= bit;
    }
  };
  for (int y = 1; y < rows - 1; ++y)
    for (int x = 1; x < w - 1; ++x) {
      const int p = y * w + x;
      if (!a[p])
        continue;
      const unsigned v = word(p);
      if (lut[0][v])
        queue(p, 0);
      if (lut[1][v])
        queue(p, 1);
    }
  // Only neighbors of deleted pixels can change eligibility. Keep separate
  // queues because each phase tests a different rule on a frozen image.
  for (;;) {
    bool changed = false;
    for (int phase = 0; phase < 2; ++phase) {
      scan.swap(q[phase]);
      remove.clear();
      for (int p : scan) {
        flags[p] &= uchar(~(1u << phase));
        if (a[p] && lut[phase][word(p)])
          remove.push_back(p);
      }
      scan.clear();
      if (remove.empty())
        continue;
      changed = true;
      for (int p : remove)
        a[p] = 0;
      for (int p : remove)
        for (int delta : offset) {
          const int k = p + delta;
          if (!a[k])
            continue;
          const int y = k / w, x = k % w;
          if (y < 1 || y >= rows - 1 || x < 1 || x >= w - 1)
            continue;
          queue(k, 0);
          queue(k, 1);
        }
    }
    if (!changed)
      break;
  }
  return out;
}
} // namespace wall_thinning
