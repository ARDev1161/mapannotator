#include "../segmentation/packed_area.hpp"
#include <opencv2/imgproc.hpp>
#include <random>
#include <iostream>
int main(){
 std::mt19937 rng(12);
 for(int k=0;k<500;++k){
   cv::Mat1b storage(3+rng()%129,4+rng()%149);
   auto raw=storage(cv::Rect(1,1,storage.cols-2,storage.rows-2));
   for(auto& p:raw)p=rng()%2?0:255;
   PackedArea packed(raw);
   for(int y=0;y<raw.rows;++y)for(int x=0;x<raw.cols;++x)CV_Assert((raw(y,x)!=0)==(packed(y,x)!=0));
   int x=rng()%raw.cols,y=rng()%raw.rows;
   cv::Rect roi(x,y,1+rng()%(raw.cols-x),1+rng()%(raw.rows-y));
   cv::Mat1b actual;packed.fill(roi,actual);cv::Mat1b expected;raw(roi).convertTo(expected,CV_8U,1./255);
   CV_Assert(cv::countNonZero(actual!=expected)==0);
   int start=rng()%raw.total(),n=std::min<int>(1+rng()%300,raw.total()-start),count=0;
   for(int i=start;i<start+n;++i)count+=raw(i/raw.cols,i%raw.cols)!=0;
   CV_Assert(packed.countRange(start,n)==count);
 }
 std::cout<<"500 random strided bitmaps: point and rectangular reads exact\n";
}
