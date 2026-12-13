#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>
#include "room_area_support_probe.inc"
int main() {
  for(double r : {.05,.025}) {
    int k=cvRound(.05/r);
    auto execute=[&](int fixture) {
      cv::Mat1b z=cv::Mat1b::zeros(130*k,180*k);
      auto add=[&](int a,int b,int w,int h) {z(cv::Rect(a*k,b*k,w*k,h*k)).setTo(255);};
      add(59,54,26,2);
      if(fixture!=2) add(10,43,30,23);
      if(fixture==0) add(109,43,26,23);
      if(fixture==3) add(130,43,26,23);
      if(fixture==4) add(109,60,26,23);
      if(fixture==5) { add(109,43,26,23); add(94,51,3,8); }
      cv::Mat1b filtered=cv::Mat1b::zeros(z.size());
      auto out=retainThinLineComponents(z,filtered,400*k*k,r);
      bool keep=cv::countNonZero(out(cv::Rect(59*k,54*k,26*k,2*k)))==52*k*k;
      return keep;
    };
    CV_Assert(execute(0));
    for(int kind=1;kind<6;++kind) CV_Assert(!execute(kind));
  }
  for(double r : {.05,.025}) for(int transform=0;transform<4;++transform) {
    const int k=cvRound(.05/r);
    auto verify=[&](int fixture) {
      cv::Mat1b z=cv::Mat1b::zeros(130*k,180*k);
      auto add=[&](int a,int b,int w,int h) {z(cv::Rect(a*k,b*k,w*k,h*k)).setTo(255);};
      add(59,54,26,2); // candidate (separated)
      add(10,43,30,26); add(109,43,26,26); // expected end witnesses
      add(39,45,70,1); // same 4-connected ID for both witness ends
      if(fixture==1) add(39,51,71,1); // close continuous protected track
      if(fixture==2) {add(39,51,33,1); add(73,51,37,1);} // close track, interrupted
      if(fixture==3) add(39,48,71,1); // too far away for a duplicate
      if(fixture==4) { // closest edge jumps one raster cell, but wall is unbroken
        add(39,51,71,1);
        z(cv::Rect(70*k,52*k,40*k,1)).setTo(255);
      }
      cv::Mat1b candidate=cv::Mat1b::zeros(z.size());
      candidate(cv::Rect(59*k,54*k,26*k,2*k)).setTo(255);
      if(transform&1) {cv::flip(z,z,0);cv::flip(candidate,candidate,0);}
      if(transform&2) {cv::transpose(z,z);cv::transpose(candidate,candidate);}
      auto out=retainThinLineComponents(z,cv::Mat1b::zeros(z.size()),400*k*k,r);
      int retained=cv::countNonZero(out & candidate);
      CV_Assert(retained==((fixture==1 || fixture==4)?0:52*k*k));
    };
    for(int f=0;f<5;++f) verify(f);
  }
  std::cout << "PASS 52 checks: original cases plus straight and stepped near edge, path gaps, large clearance, mirrors and transpose at two resolutions\n";
}
