#include "seed_centroid_hole_probe.hpp"
#include <cassert>
#include <iostream>
int main() {
    cv::Mat1b ring(13,13,uchar(0)), peaks(13,13,uchar(0));
    cv::Mat1f dist(13,13,0.f);
    cv::rectangle(ring,{2,2},{10,10},255,1);
    const cv::Point a(2,5), b(10,6), c(2,7), outside(11,11);
    for (auto p:{a,b,c,outside}) { peaks(p)=255; dist(p)=.5f; }
    dist(b)=.8f; dist(outside)=1.f;
    const cv::Point center(6,6);
    std::unordered_map<int,cv::Point> starts{{1,center}};
    auto restored=repairBlockedPeakCentroids(peaks,ring,dist,starts,true);
    assert(restored.size()==1 && restored.at(1)==b);
    dist(a)=.8f; dist(c)=.8f;
    restored=repairBlockedPeakCentroids(peaks,ring,dist,starts,true);
    assert(restored.size()==1 && restored.at(1)==b); // nearer than a or c.
    dist(b)=.5f;
    restored=repairBlockedPeakCentroids(peaks,ring,dist,starts,true);
    assert(restored.size()==1 && restored.at(1)==a); // ordinal tie.
    auto opened=ring.clone(); opened(2,6)=0;
    assert(repairBlockedPeakCentroids(peaks,opened,dist,starts,true).empty());
    assert(repairBlockedPeakCentroids(peaks,opened,dist,starts,false).at(1)==a);
    dist(center)=.6f;
    assert(repairBlockedPeakCentroids(peaks,ring,dist,starts,true).empty());
    dist(center)=0;
    peaks.setTo(0);
    assert(repairBlockedPeakCentroids(peaks,ring,dist,starts,true).empty());
    std::cout<<"PASS enclosed ring, best-peak group, tie order, open ring, valid centroid, no peak\n";
}
