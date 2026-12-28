#include "../mapgraph/rle_portals.hpp"
#include <cmath>

using namespace mapping;
int main() {
    cv::Mat1b left(12,20,uchar(0)),right(left.size(),uchar(0)),raw(left.size(),uchar(0));
    left(cv::Rect(1,1,8,10)).setTo(255);
    right(cv::Rect(10,1,9,10)).setTo(255);
    left(cv::Rect(9,2,1,4)).setTo(255);
    left(cv::Rect(9,8,1,2)).setTo(255);
    raw=left|right;
    MapInfo map{0.1,10.,-2.,0.4,12,20};
    std::vector<ZoneMask> zones{ZoneMask(1,left),ZoneMask(2,right)};
    ObservedFree observed(raw,250);
    ObservedView view(observed,0.,{0,0});
    auto portals=rle_portals::measure(zones,map,view,0.);
    CV_Assert(portals.size()==2);
    std::sort(portals.begin(),portals.end(),[](auto a,auto b){return a.width_m<b.width_m;});
    CV_Assert(std::abs(portals[0].width_m-.2)<1e-8);
    CV_Assert(std::abs(portals[1].width_m-.4)<1e-8);
    for(auto& p:portals) {
        CV_Assert(p.a==1&&p.b==2&&p.chain_code.size()==2);
        CV_Assert(cv::norm(p.chain_code[1]-p.chain_code[0])>=p.width_m-1e-9);
    }
    CV_Assert(rle_portals::measure(zones,map,view,.3).size()==1);
    CV_Assert(rle_portals::measure(zones,map,view,.5).empty());
    raw(cv::Rect(9,2,1,4)).setTo(205); // unknown at the larger interface
    ObservedFree blocked(raw,250);
    ObservedView blockedView(blocked,0.,{0,0});
    CV_Assert(rle_portals::measure(zones,map,blockedView,0.).size()==1);
    // Asymmetric nearby obstacles: the adaptive scan must equal exhaustive
    // half-cell crossing samples, not simply the interface chord.
    left.setTo(0);right.setTo(0);
    left(cv::Rect(1,1,9,10)).setTo(255);
    right(cv::Rect(10,1,9,10)).setTo(255);
    zones={ZoneMask(1,left),ZoneMask(2,right)};
    raw=left|right;
    raw(cv::Rect(12,2,2,3)).setTo(0);
    raw(cv::Rect(6,7,2,3)).setTo(0);
    ObservedFree asymmetric(raw,250);
    ObservedView asymmetricView(asymmetric,0.,{0,0});
    auto measured=rle_portals::measure(zones,map,asymmetricView,0.);
    CV_Assert(measured.size()==1);
    double best=0.;
    for(int i=0;i<=20;++i)
        best=std::max(best,asymmetricView.crossingClearance({10.,1.+i*.5},{.5,0.},5.));
    CV_Assert(std::abs(measured[0].width_m-2.*best*map.resolution)<1e-9);
    // Touching corners are never portals.
    left.setTo(0);right.setTo(0);left(2,2)=255;right(3,3)=255;raw=left|right;
    zones={ZoneMask(1,left),ZoneMask(2,right)};
    ObservedFree diagonal(raw,250);ObservedView diagonalView(diagonal,0.,{0,0});
    CV_Assert(rle_portals::measure(zones,map,diagonalView,0.).empty());
}
