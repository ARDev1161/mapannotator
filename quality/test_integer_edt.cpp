#include "../segmentation/integer_edt.hpp"
#include "../segmentation/compact_distance.hpp"
#include <opencv2/imgproc.hpp>
#include <random>
#include <iostream>
int main(){
 cv::setNumThreads(1);std::mt19937 rng(182);
 integer_edt::Scratch scratch;cv::Mat1i sq;
 for(int n=0;n<500;++n){
   int h=1+rng()%310,w=1+rng()%330;
   cv::Mat1b a(h,w,uchar(255));
   if(n%5==0)a.setTo(0);
   else if(n%5==1)a(rng()%h,rng()%w)=0;
   else if(n%5==2)a.col(0).setTo(0);
   else for(auto&v:a)v=rng()%100<5?0:255;
   a(0,0)=0;
   cv::Mat1f ref;cv::distanceTransform(a,ref,cv::DIST_L2,cv::DIST_MASK_PRECISE);
   CV_Assert(integer_edt::transform(a,sq,scratch));
   for(int y=0;y<h;++y)for(int x=0;x<w;++x){
     int q=sq(y,x);
     // Test exact integer value against the original EDT; values beyond the
     // uint16 range are not eligible for the production optimization.
     if(q<=65535&&compact_distance::integerLatticeCompatible())CV_Assert(compact_distance::roots()[q]==ref(y,x));
     else CV_Assert(std::abs(std::sqrt(float(q))-ref(y,x))<.0001f);
   }
 }
 // Independently check the integer transform, not just OpenCV rounding.
 for(int n=0;n<50;++n){
     cv::Mat1b small(1+rng()%20,1+rng()%25,uchar(255));
     std::vector<cv::Point> walls;
     for(int y=0;y<small.rows;++y)for(int x=0;x<small.cols;++x)
         if(rng()%5==0||(x==0&&y==0)){small(y,x)=0;walls.emplace_back(x,y);}
     CV_Assert(integer_edt::transform(small,sq,scratch));
     for(int y=0;y<small.rows;++y)for(int x=0;x<small.cols;++x){
         int best=std::numeric_limits<int>::max();
         for(const auto&w:walls){int dx=x-w.x,dy=y-w.y;best=std::min(best,dx*dx+dy*dy);}
         CV_Assert(sq(y,x)==best);
     }
 }
 // A distant single site exercises the sentinel and both directions.
 for(int yWall:{0,513}){
   cv::Mat1b strip(514,7,uchar(255));strip(yWall,3)=0;
   CV_Assert(integer_edt::transform(strip,sq,scratch));
   for(int y=0;y<strip.rows;++y)for(int x=0;x<strip.cols;++x)
     CV_Assert(sq(y,x)==(y-yWall)*(y-yWall)+(x-3)*(x-3));
 }
 cv::Mat1b a(50,50,uchar(255));CV_Assert(!integer_edt::transform(a,sq,scratch));
 std::cout<<"500 exact squared integer EDT controls\n";
}
