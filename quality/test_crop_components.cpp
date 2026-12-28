#include "../preparing/crop_components.hpp"
#include <opencv2/imgproc.hpp>
#include <random>
#include <iostream>
static cv::Rect ref(const cv::Mat1b& a,double threshold){
    cv::Mat1b binary;cv::threshold(a,binary,threshold,255,cv::THRESH_BINARY);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(binary,contours,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE);
    double bestArea=0;cv::Rect best;
    for(const auto&c:contours){double ar=cv::contourArea(c);if(ar>bestArea){bestArea=ar;best=cv::boundingRect(c);}}
    return best;
}
int main(){
    cv::setNumThreads(1);std::mt19937 rng(205);
    int shortcut=0;
    for(int t=0;t<15000;++t){
        cv::Mat1b parent(3+rng()%125,4+rng()%150);
        cv::Mat1b a=parent(cv::Rect(1,1,parent.cols-2,parent.rows-2));
        int density=rng()%101;
        for(auto&v:a)v=rng()%100<density?255:0;
        if(t%7==0){cv::rectangle(a,{a.cols/5,a.rows/5,a.cols/2+1,a.rows/2+1},cv::Scalar(255),-1);}
        if(t%7==1)cv::circle(a,{a.cols/2,a.rows/2},std::max(1,a.rows/3),cv::Scalar(0),-1);
        if(t%7==2)for(auto&v:a)v=rng()%256;
        double threshold=t%3==0?51.:rng()%255+.5;
        auto got=crop_components::dominantCrop(a,threshold);
        if(got){++shortcut;CV_Assert(*got==ref(a,threshold));}
    }
    for(int t=0;t<100;++t){
        cv::Mat1b a(500,900,uchar(0));
        cv::rectangle(a,{10,15,800,440},cv::Scalar(255),-1);
        cv::rectangle(a,{40,40,500,300},cv::Scalar(0),-1);
        cv::rectangle(a,{100,100,200,100},cv::Scalar(255),-1);
        cv::rectangle(a,{850,20,40,40},cv::Scalar(255),-1);
        auto got=crop_components::dominantCrop(a,51);
        CV_Assert(got && *got==ref(a,51));
    }
    CV_Assert(shortcut>0);
    std::cout<<"15000 randomized crop controls, "<<shortcut<<" proven shortcuts, zero differences\n";
}
