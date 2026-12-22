#include "../segmentation/endpoints.h"
#include <opencv2/ximgproc.hpp>

static void check(const cv::Mat1b &mask) {
  auto original = mask.clone();
  cv::Mat1b expected;
  cv::ximgproc::thinning(mask, expected, cv::ximgproc::THINNING_ZHANGSUEN);
  auto actual = getSkeletonMat(mask);
  CV_Assert(cv::norm(original, mask, cv::NORM_INF) == 0);
  CV_Assert(cv::norm(expected, actual, cv::NORM_INF) == 0);
}

int main() {
  cv::setNumThreads(1);
  for (int bits = 0; bits < 512; ++bits) {
    cv::Mat1b tile(3, 3);
    for (int i = 0; i < 9; ++i)
      tile(i / 3, i % 3) = (bits & (1 << i)) ? 255 : 0;
    check(tile);
  }
  cv::RNG rng(1234);
  for (int density : {0, 10, 50, 85, 100}) {
    for (int i = 1; i <= 48; ++i) {
      cv::Mat1b storage(i, 53);
      rng.fill(storage, cv::RNG::UNIFORM, 0, 100);
      cv::Mat1b mask = storage.colRange(2, 52);
      cv::compare(mask, density, mask, cv::CMP_LT);
      check(mask);
      check(mask.t());
    }
  }
  cv::Mat1b walls(183, 257, uchar(0));
  cv::rectangle(walls, {10, 10}, {240, 170}, 255, cv::FILLED);
  cv::rectangle(walls, {70, 70}, {150, 120}, 0, cv::FILLED);
  check(walls);
}
