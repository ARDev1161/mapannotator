import pathlib,sys
a=pathlib.Path(sys.argv[1]).read_text()
anchor='  cv::Mat1b skeleton = getSkeletonMat(wallMask);'
assert a.count(anchor)==1
a=a.replace(anchor,'''  const auto t1 = Clock::now();
  const char* mode = std::getenv("MAP_THIN_BACKEND");
  const bool compare = mode && std::string_view(mode) == "compare";
  const bool fast = mode && std::string_view(mode) == "frontier";
  cv::Mat1b skeleton = fast ? frontier(wallMask) : getSkeletonMat(wallMask);
  const auto t2 = Clock::now();
  if (compare) {
      const auto candidate = frontier(wallMask);
      const auto t3 = Clock::now();
      CV_Assert(cv::norm(skeleton, candidate, cv::NORM_INF) == 0.0);
      using Microseconds = std::chrono::microseconds;
      std::cerr << "THIN " << wallMask.rows << " " << wallMask.cols
                << " " << std::chrono::duration_cast<Microseconds>(t2-t1).count()
                << " " << std::chrono::duration_cast<Microseconds>(t3-t2).count() << "\\n";
      skeleton = candidate;
  }''')
a='#include <chrono>\n#include <string_view>\n'+a
anchor='using namespace mapping;'
assert a.count(anchor)==1
a=a.replace(anchor,anchor+'\nusing Clock=std::chrono::steady_clock;\n#include "frontier.inc"')
pathlib.Path(sys.argv[2]).write_text(a)
