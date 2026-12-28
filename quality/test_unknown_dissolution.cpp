#include "../preparing/mappreprocessing.hpp"
#include "../preparing/tiled_unknown.hpp"
#include <random>
#include <stdexcept>
#include <iostream>
static cv::Mat reference(const cv::Mat1b& src) {
    cv::Mat1b black=src<=190, white=src>=230, gray=~(black|white);
    if(!cv::countNonZero(gray))return src.clone();
    const bool b=cv::countNonZero(black)>0,w=cv::countNonZero(white)>0;
    cv::Mat1b dst(src.size(),uchar(205));dst.setTo(0,black);dst.setTo(254,white);
    if(!b&&!w)return dst;
    if(!b||!w){dst.setTo(b?0:254,gray);return dst;}
    cv::Mat1f db,dw;
    cv::distanceTransform(~black,db,cv::DIST_L2,3);
    cv::distanceTransform(~white,dw,cv::DIST_L2,3);
    for(int y=0;y<src.rows;++y)for(int x=0;x<src.cols;++x)if(gray(y,x))dst(y,x)=db(y,x)<=dw(y,x)?0:254;
    return dst;
}
int main(){
    std::mt19937 rng(9240);
    for(int i=0;i<1500;++i){
        cv::Mat1b parent(3+rng()%80,3+rng()%80);
        for(auto& v:parent)v=rng()%256;
        if(i%5==0)parent.setTo(205);
        if(i%10==0)parent(rng()%parent.rows,rng()%parent.cols)=i%20==0?0:255;
        if(i%7==0)for(auto& v:parent)v=rng()%2?0:255;
        cv::Mat1b src=parent(cv::Rect(1,1,parent.cols-2,parent.rows-2));
        auto original=parent.clone();
        auto expected=reference(src);
        auto actual=MapPreprocessing::unknownRegionsDissolution(src);
        auto tiled=tiled_unknown::dissolve(src,32);
        if(cv::countNonZero(actual!=expected)||cv::countNonZero(tiled!=expected)||cv::countNonZero(parent!=original))
            throw std::runtime_error("unknown dissolution parity");
    }
    for (int size : {512,1024,2048}) {
        cv::Mat1b src(size,size,uchar(205));src(2,3)=0;src(size-3,size-6)=255;
        if(cv::countNonZero(MapPreprocessing::unknownRegionsDissolution(src)!=reference(src)) ||
           cv::countNonZero(tiled_unknown::dissolve(src,256)!=reference(src)))
            throw std::runtime_error("large sparse source parity");
    }
    std::cout<<"1500 random inputs and three large sparse inputs exact\n";
}
