#include "../mapgraph/observed_free.hpp"
#include <random>
#include <cmath>

using mapping::ObservedFree;
int main() {
    cv::Mat1b m(9,13,uchar(255));
    m(2,3)=205;
    m(5,8)=0;
    ObservedFree observed(m,250);
    CV_Assert(observed.freeAt(3,2)==false && observed.freeAt(8,5)==false);
    CV_Assert(observed.freeAt(1,1) && !observed.freeAt(-1,1));
    // A blocked cell occupies the entire square [3,4] x [2,3].
    CV_Assert(std::abs(observed.clearance({4.5,3.5},10.)-std::sqrt(.5))<1e-10);
    CV_Assert(observed.clearance({0.5,0.5},20.)==.5);
    CV_Assert(observed.clearance({3.5,2.5},10.)==0.);
    std::mt19937 rng(51);
    for(int i=0;i<100;++i) {
        for(int y=0;y<m.rows;++y)for(int x=0;x<m.cols;++x)m(y,x)=rng()%2?255:205;
        ObservedFree a(m,250);
        for(int k=0;k<80;++k) {
            cv::Point2d p((rng()%1300)/100.,(rng()%900)/100.);
            double expected=std::min({p.x,p.y,m.cols-p.x,m.rows-p.y});
            for(int y=0;y<m.rows;++y)for(int x=0;x<m.cols;++x)if(m(y,x)<250){
                double dx=std::max({double(x)-p.x,0.,p.x-double(x+1)});
                double dy=std::max({double(y)-p.y,0.,p.y-double(y+1)});
                expected=std::min(expected,std::hypot(dx,dy));
            }
            CV_Assert(std::abs(a.clearance(p,100.)-expected)<1e-9);
            CV_Assert(std::abs(a.clearance(p,.75)-std::min(expected,.75))<1e-9);
        }
    }
    mapping::ObservedView rotated(observed,27.,{0,0});
    for(int y=1;y<8;++y)for(int x=1;x<12;++x) {
        cv::Point2d p(x+.5,y+.5),normal(0.,.5);
        double upper=10.;
        for(int i=0;i<=100;++i)
            upper=std::min(upper,rotated.clearance(p+normal*(-1.+i*.02),10.));
        CV_Assert(rotated.crossingClearance(p,normal,10.)<=upper+1e-9);
    }
    // Smooth long rows exercise RLE rather than bit-packed fallback.
    cv::Mat1b smooth(100,2000,uchar(255));
    smooth(cv::Rect(900,20,200,60)).setTo(0);
    ObservedFree b(smooth,250);
    CV_Assert(b.storageBytes()<smooth.total()/8);
    CV_Assert(std::abs(b.clearance({899.5,30.5},1000.)-.5)<1e-9);
}
