#include "../segmentation/zone_overlay.hpp"
#include <random>
#include <stdexcept>
#include <iostream>

static cv::Vec3b color(int label) {
    cv::RNG rng(static_cast<uint64_t>(label)*9781u+13579u);
    return cv::Vec3b(rng.uniform(60,255),rng.uniform(60,255),rng.uniform(60,255));
}
static cv::Mat reference(const std::vector<ZoneMask>& zones,const cv::Mat& base,cv::Rect roi,double alpha){
    cv::Mat view;
    if(base.channels()==1)cv::cvtColor(base(roi),view,cv::COLOR_GRAY2BGR);
    else view=base(roi);
    cv::Mat3b tinted=view.clone();
    for(const auto& z:zones)z.paint(tinted,color(z.label));
    alpha=std::clamp(alpha,0.,1.);
    cv::addWeighted(view,1-alpha,tinted,alpha,0,tinted);
    return tinted;
}
int main(){
    std::mt19937 rng(812);
    const double alphas[]={0.,.05,.333,.5,.65,.95,1.};
    for(int i=0;i<700;++i){
        cv::Size s(1+rng()%83,1+rng()%81);
        cv::Mat parent(s.height+4,s.width+4,i%2?CV_8UC3:CV_8UC1);
        cv::randu(parent,cv::Scalar::all(0),cv::Scalar::all(255));
        cv::Mat base=parent(cv::Rect(1,1,s.width+2,s.height+2));
        cv::Rect roi(1,1,s.width,s.height);
        std::vector<ZoneMask> zones;
        for(int z=1;z<=5;++z){
            cv::Mat1b mask(s,uchar(0));
            for(auto& v:mask)if(rng()%7==0)v=255;
            zones.emplace_back(z*173,mask);
        }
        const double alpha=alphas[i%7];
        std::vector<uchar> storage(s.area()*3);
        cv::Mat out(s,CV_8UC3,storage.data());
        const auto old=parent.clone();
        zone_overlay::render(zones,base,roi,alpha,color,out);
        auto expect=reference(zones,base,roi,alpha);
        if(out.data!=storage.data() || cv::norm(out,expect,cv::NORM_INF)!=0 ||
           cv::norm(parent,old,cv::NORM_INF)!=0)
            throw std::runtime_error("overlay pixels, input mutation or caller-buffer ownership differs");
    }
    std::cout<<"700 gray/BGR, overlap, alpha and caller-buffer cases exact\n";
}
