#include "../preparing/compressed_gray.hpp"
#include "../preparing/tiled_unknown.hpp"
#include "../preparing/mappreprocessing.hpp"
#include <iostream>
int main(){
 cv::RNG random(71);int tested=0;
 for(int n=0;n<500;++n){
   cv::Mat1b raw(70+random.uniform(0,70),80+random.uniform(0,70),uchar(205));
   for(int i=0;i<12;++i){
     int x=random.uniform(0,raw.cols),y=random.uniform(0,raw.rows);
     cv::Rect r(x,y,std::min(1+random.uniform(0,40),raw.cols-x),std::min(1+random.uniform(0,40),raw.rows-y));
     raw(r).setTo(random.uniform(0,256));
   }
   auto c=CompressedGray::build(raw,raw.total()*4);
   CV_Assert(c);
   CV_Assert(cv::countNonZero((*c)(cv::Rect(0,0,raw.cols,raw.rows))!=raw)==0);
   for(int k=0;k<100;++k){int x=random.uniform(0,raw.cols),y=random.uniform(0,raw.rows);CV_Assert((*c)(y,x)==raw(y,x));}
   if(!c->mixed())continue;
   cv::Mat1b expected=tiled_unknown::dissolveMixed(raw);
   cv::Mat1b owned=raw.clone();
   cv::Mat1b result=tiled_unknown::dissolveMixed(*c,32,owned);
   CV_Assert(result.data==owned.data);
   CV_Assert(cv::countNonZero(expected!=result)==0);
   DenoiseConfig config;
   const auto legacy=MapPreprocessing::generateDenoisedAlone(raw,config,.05);
   const auto alternative=MapPreprocessing::generateDenoisedOwned(raw.clone(),*c,config,.05);
   CV_Assert(legacy.second.left==alternative.second.left&&legacy.second.right==alternative.second.right&&
             legacy.second.top==alternative.second.top&&legacy.second.bottom==alternative.second.bottom);
   CV_Assert(legacy.first.size()==alternative.first.size()&&cv::countNonZero(legacy.first!=alternative.first)==0);
   ++tested;
 }
 cv::Mat1b fragmented(300,301);
 for(int y=0;y<fragmented.rows;++y)for(int x=0;x<fragmented.cols;++x)
   fragmented(y,x)=uchar((x+y)%2?0:255);
 CV_Assert(!CompressedGray::build(fragmented));
 // The source must remain exact even when the original raster has a stride.
 cv::Mat1b padded(64,81,uchar(205));cv::Mat1b roi=padded(cv::Rect(3,5,70,50));
 roi(cv::Rect(0,0,12,50)).setTo(0);roi(cv::Rect(40,0,30,50)).setTo(255);
 auto source=CompressedGray::build(roi,roi.total()*4);
 CV_Assert(source && cv::countNonZero((*source)(cv::Rect(0,0,70,50))!=roi)==0);
 std::cout<<"Exact source and in-place unknown dissolution "<<tested<<" mixed cases\n";
}
