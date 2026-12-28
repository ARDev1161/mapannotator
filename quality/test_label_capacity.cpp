#include "../map_processing.hpp"
#include <iostream>

int main() {
    cv::setNumThreads(1);
    cv::Mat1b free(1024,1024,uchar(0));
    int count=0;
    for(int y=2;y<free.rows-2;y+=5)
        for(int x=2;x<free.cols-2;x+=5){
            free(y,x)=1; ++count;
        }
    CV_Assert(count>32767);
    SegmentationParams p;
    p.resolution=0.05;
    p.minCoreAreaM2=0.0025;
    p.minZoneAreaM2=0.0025;
    p.splitMinAreaM2=0.;
    LabelsInfo labels;
    auto zones=segmentByNormalizedClearance(free,labels,p);
    CV_Assert(int(zones.size())==count && labels.numLabels==count+1);
    for(const auto& z:zones)CV_Assert(z.area()==1);
    std::cout<<"Capacity fallback returned all "<<count<<" distinct one-cell zones\n";
}
