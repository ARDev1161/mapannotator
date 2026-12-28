#pragma once
#include <cstddef>
#include <opencv2/core.hpp>
template<class Area> class HybridLabelGridFor;
class PackedArea;
namespace compact_distance { class Field; }
namespace clearance_growth {
bool useGroupedQueue(std::size_t cells);
void growGroupedQueue(HybridLabelGridFor<cv::Mat1b>& labels,
                      const cv::Mat1b& area,const compact_distance::Field& dist);
void growGroupedQueue(HybridLabelGridFor<PackedArea>& labels,
                      const PackedArea& area,const compact_distance::Field& dist);
}
