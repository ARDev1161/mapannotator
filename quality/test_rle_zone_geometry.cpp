#include "../mapgraph/rle_zone_geometry.hpp"
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <random>

namespace {
double signedArea(const std::vector<cv::Point2d>& p) {
    CV_Assert(p.size() >= 5 && p.front() == p.back());
    double s=0.0;
    const auto origin=p.front();
    for(size_t i=1;i<p.size();++i) {
        auto a=p[i-1]-origin,b=p[i]-origin;
        s+=a.x*b.y-a.y*b.x;
    }
    return s/2;
}
void check(const cv::Mat1b& mask, const MapInfo& map) {
    ZoneMask z(7,mask);
    const auto m=mapping::rle_zone_geometry::measure(z,map);
    int area=0,perimeter=0;
    for(int y=0;y<mask.rows;++y)for(int x=0;x<mask.cols;++x)if(mask(y,x)){
        ++area;
        perimeter+=(x==0||!mask(y,x-1))+(x+1==mask.cols||!mask(y,x+1))+
                   (y==0||!mask(y-1,x))+(y+1==mask.rows||!mask(y+1,x));
    }
    CV_Assert(std::abs(m.area_m2-area*map.resolution*map.resolution)<1e-8);
    CV_Assert(std::abs(m.perimeter_m-perimeter*map.resolution)<1e-8);
    double ringArea=0.,ringPerimeter=0.;
    for(const auto& ring:m.rings) {
        ringArea+=signedArea(ring);
        for(size_t i=1;i<ring.size();++i)ringPerimeter+=cv::norm(ring[i]-ring[i-1]);
    }
    CV_Assert(std::abs(ringArea+m.area_m2)<1e-8);
    CV_Assert(std::abs(ringPerimeter-m.perimeter_m)<1e-8);
}
}
int main(){
    MapInfo map{0.17,12.31,-9.73,0.73,11,13};
    cv::Mat1b m(11,13,uchar(0));
    m(cv::Rect(1,2,8,4)).setTo(255);
    auto rect=mapping::rle_zone_geometry::measure(ZoneMask(1,m),map);
    CV_Assert(rect.rings.size()==1);
    CV_Assert(std::abs(rect.aspect_ratio-2.)<1e-6);
    check(m,map);
    m(cv::Rect(3,3,2,2)).setTo(0);
    auto withHole=mapping::rle_zone_geometry::measure(ZoneMask(1,m),map);
    CV_Assert(withHole.rings.size()==2);
    CV_Assert(signedArea(withHole.rings[0]) * signedArea(withHole.rings[1]) < 0);
    check(m,map);
    m.setTo(0);
    m(0,0)=255;m(1,1)=255;m(10,12)=255;
    CV_Assert(mapping::rle_zone_geometry::measure(ZoneMask(1,m),map).rings.size()==3);
    check(m,map);
    std::mt19937 rng(99);
    for(int i=0;i<500;++i){
        for(int y=0;y<m.rows;++y)for(int x=0;x<m.cols;++x)m(y,x)=rng()%3?255:0;
        check(m,map);
    }
}
