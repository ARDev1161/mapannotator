#include "grouped_frontier_api.hpp"
#include "grouped_frontier.hpp"
#include "hybrid_label_grid.hpp"
#include "compact_distance.hpp"
#include "packed_area.hpp"
#include <cstdlib>
namespace clearance_growth {
bool useGroupedQueue(std::size_t cells){
    // Preserve the existing indexed heap on smaller rasters, where group
    // metadata is not amortized. Explicit override is for controlled tests
    // and deployments that have measured their own geometry.
    constexpr size_t groupedThreshold=128U*1024U*1024U;
    bool grouped=cells>=groupedThreshold;
    if(const char* mode=std::getenv("MAPANNOTATOR_GROUPED_QUEUE")){
        if(mode[0]=='0'&&mode[1]=='\0')grouped=false;
        if(mode[0]=='1'&&mode[1]=='\0')grouped=true;
    }
    return grouped;
}


void growGroupedQueue(HybridLabelGridFor<cv::Mat1b>& labels,
                      const cv::Mat1b& area,const compact_distance::Field& dist){
    growGroupedHybrid(labels,area,dist);
}
void growGroupedQueue(HybridLabelGridFor<PackedArea>& labels,
                      const PackedArea& area,const compact_distance::Field& dist){
    growGroupedHybrid(labels,area,dist);
}
}
