#include "../segmentation/hybrid_label_grid.hpp"
#include "../segmentation/packed_area.hpp"
#include "../segmentation/clearance_growth.hpp"
#include "../segmentation/grouped_frontier.hpp"
#include <opencv2/imgproc.hpp>
#include <random>
#include <iostream>
static void compare(const cv::Mat1b& area,const cv::Mat1s& seed,const cv::Mat1f& dist){
    cv::Mat1s dense=seed.clone();
    HybridLabelGrid hybrid(area);
    for(int y=0;y<seed.rows;++y)for(int x=0;x<seed.cols;){
        short v=seed(y,x);int a=x++;while(x<seed.cols&&seed(y,x)==v)++x;
        if(v)hybrid.fill(y*seed.cols+a,x-a,v);
    }
    clearance_growth::growByPathClearance(dense,area,dist);
    clearance_growth::growOnGrid(hybrid,area,dist);
    hybrid.finishGrowth();
    cv::Mat1s reconstructed(seed.size(),short(0));
    for(int y=0;y<seed.rows;++y)hybrid.forRowRuns(y,0,seed.cols,[&](int a,int b,short l){
        std::fill(reconstructed.ptr<short>(y)+a,reconstructed.ptr<short>(y)+b,l);
    });
    CV_Assert(cv::norm(dense,reconstructed,cv::NORM_INF)==0);
    HybridLabelGrid grouped(area);
    for(int y=0;y<seed.rows;++y)for(int x=0;x<seed.cols;){
        short v=seed(y,x);int a=x++;while(x<seed.cols&&seed(y,x)==v)++x;
        if(v)grouped.fill(y*seed.cols+a,x-a,v);
    }
    clearance_growth::growGroupedHybrid(grouped,area,dist);
    grouped.finishGrowth();
    for(int y=0;y<seed.rows;++y)for(int x=0;x<seed.cols;++x)
        CV_Assert(grouped.get(y*seed.cols+x)==dense(y,x));
    PackedArea packed(area);
    HybridLabelGridFor<PackedArea> compact(packed);
    for(int y=0;y<seed.rows;++y)for(int x=0;x<seed.cols;){
        short v=seed(y,x);int a=x++;while(x<seed.cols&&seed(y,x)==v)++x;
        if(v)compact.fill(y*seed.cols+a,x-a,v);
    }
    clearance_growth::growGroupedHybrid(compact,packed,dist);
    compact.finishGrowth();
    for(int y=0;y<seed.rows;++y)for(int x=0;x<seed.cols;++x)
        CV_Assert(compact.get(y*seed.cols+x)==dense(y,x));
    // Force compact-handle promotion and the local tie heap on modest
    // fixtures rather than needing enormous production index ranges.
    HybridLabelGridFor<PackedArea> exceptional(packed);
    for(int y=0;y<seed.rows;++y)for(int x=0;x<seed.cols;){
        short v=seed(y,x);int a=x++;while(x<seed.cols&&seed(y,x)==v)++x;
        if(v)exceptional.fill(y*seed.cols+a,x-a,v);
    }
    clearance_growth::growGroupedHybrid<14,2>(exceptional,packed,dist);
    exceptional.finishGrowth();
    for(int y=0;y<seed.rows;++y)for(int x=0;x<seed.cols;++x)
        CV_Assert(exceptional.get(y*seed.cols+x)==dense(y,x));
    // Exercise block-boundary writes after frontier storage is released.
    if(seed.cols>4)for(int y=0;y<seed.rows;++y){
        hybrid.fill(y*seed.cols+1,3,short(71));
        reconstructed.row(y).colRange(1,4).setTo(71);
    }
    for(int y=0;y<seed.rows;++y)for(int x=0;x<seed.cols;++x)
        CV_Assert(hybrid.get(y*seed.cols+x)==reconstructed(y,x));
}
int main(){
    cv::setNumThreads(1);std::mt19937 rng(42);
    for(int n=0;n<500;++n){
        cv::Mat1b area(4+rng()%75,4+rng()%83,uchar(0));cv::Mat1s seed(area.size(),short(0));
        for(int y=0;y<area.rows;++y)for(int x=0;x<area.cols;++x)
            if(rng()%100<75){area(y,x)=255;if(rng()%100<6)seed(y,x)=1+rng()%15;}
        cv::Mat1f d;cv::distanceTransform(area,d,cv::DIST_L2,cv::DIST_MASK_PRECISE);
        compare(area,seed,d);
    }
    cv::Mat1b area(512,513,uchar(255));cv::Mat1f d(area.size(),1.f);
    cv::Mat1s seed(area.size(),short(0));
    for(int y=0;y<seed.rows;++y)for(int x=0;x<seed.cols;++x)
        if((x+y)%2==0)seed(y,x)=1+(y+x)%127;
    compare(area,seed,d);
    std::cout<<"500 exact dense, hybrid, grouped packed and forced fallback growth cases plus >32K pending cells and row runs\n";
}
