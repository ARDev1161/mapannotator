#include "../preparing/tiled_canny.hpp"
#include <random>
#include <iostream>
#include <stdexcept>
int main(){
 cv::setNumThreads(1);
 std::mt19937 rng(81);
 for(int t=0;t<800;++t){
   cv::Mat1b backing(3+rng()%150,4+rng()%160);
   for(auto& v:backing)v=rng()%256;
   cv::Mat1b raw=backing(cv::Rect(1,1,backing.cols-2,backing.rows-2));
   if(t%8==0)raw.setTo(0);
   if(t%8==1)raw.setTo(255);
   if(t%8==2)cv::rectangle(raw,{0,0,raw.cols/2,raw.rows},cv::Scalar(255),-1);
   int aperture=std::vector<int>{3,5,7}[t%3];bool l2=t%3==0;
   double low=t%5==0?100.:rng()%1500, high=t%5==0?150.:rng()%1500;
   cv::Mat1b bin,ref;
   cv::threshold(raw,bin,128,255,cv::THRESH_BINARY);
   cv::Canny(bin,ref,low,high,aperture,l2);
   auto test=tiled_canny::edges(raw,low,high,aperture,l2,16+rng()%40);
   if(cv::countNonZero(ref!=test)){
      std::cerr<<"mismatch t="<<t<<" aperture="<<aperture<<" l2="<<l2<<" low="<<low<<" high="<<high<<" pixels="<<cv::countNonZero(ref!=test)<<"\n";
      throw std::runtime_error("Canny parity");
   }
 }
 std::cout<<"800 tiled Canny reference comparisons, weak/strong seams exact\n";
}
