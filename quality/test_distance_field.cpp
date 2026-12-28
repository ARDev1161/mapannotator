#include "../segmentation/compact_distance.hpp"
#include "../segmentation/run_components.hpp"
#include <opencv2/imgproc.hpp>
#include <random>
#include <stdexcept>
#include <iostream>

void equal(const cv::Mat& a,const cv::Mat& b,const char* what) {
    if(a.size()!=b.size()||a.type()!=b.type()||cv::norm(a,b,cv::NORM_INF)!=0)
        throw std::runtime_error(what);
}
static cv::Mat1b referenceCore(const cv::Mat1f& d,const cv::Mat1b& area,int steps,double ratio) {
    const cv::Mat kernel=cv::getStructuringElement(cv::MORPH_ELLIPSE,{5,5});
    cv::Mat1b wall=area==0;cv::Mat1f w=d.clone(),next;w.setTo(0,wall);
    for(int i=0;i<steps;++i){cv::dilate(w,next,kernel);next.setTo(0,wall);std::swap(w,next);}
    cv::Mat1b core(d.size(),uchar(0));
    for(int y=0;y<d.rows;++y) for(int x=0;x<d.cols;++x)
        if(area(y,x)&&d(y,x)>2.f&&w(y,x)>0.f&&d(y,x)>ratio*w(y,x))core(y,x)=255;
    return core;
}
int main() {
    cv::setNumThreads(1);
    std::mt19937 rng(39810);
    for(int t=0;t<300;++t) {
        const int w=t<280?1+rng()%330:500+rng()%250,h=t<280?1+rng()%330:500+rng()%250;
        cv::Mat1b padded(h+2,w+2);auto a=padded(cv::Rect(1,1,w,h));
        if(t%9==0){a.setTo(1);if(t%18==0)a(0,0)=0;}
        else if(t%11==0)a.setTo(0);
        else for(auto& v:a)v=(rng()%100<95)?255:0;
        cv::Mat1f baseline;cv::distanceTransform(a,baseline,cv::DIST_L2,cv::DIST_MASK_PRECISE);
        auto d=compact_distance::Field::build(a,128,0);
        equal(d.materialize({0,0,w,h}),baseline,"full distance field differs");
        for(int k=0;k<10;++k){int x=rng()%w,y=rng()%h;if(d(y,x)!=baseline(y,x))throw std::runtime_error("random access differs");}
        int ox=rng()%w,oy=rng()%h;cv::Rect roi(ox,oy,1+rng()%(w-ox),1+rng()%(h-oy));
        equal(d.materialize(roi),baseline(roi),"strided crop differs");
        auto area=a(roi).clone();if(t%2)area.setTo(0,cv::Mat1b(area.size(),uchar(0))); // leave data unchanged
        if(t%4==0 && area.cols>3)area.col(area.cols/2).setTo(0);
        int steps=1+rng()%12;
        auto core=compact_distance::coreMask(d,roi,area,steps,.6,64);
        equal(core,referenceCore(baseline(roi),area,steps,.6),"tile core differs");
        compact_distance::CoreRows striped(d,roi,area,steps,.6,64);
        auto cc=run_components::Components::buildRows(area.size(),8,
            [&](int y){return striped.row(y);},std::numeric_limits<size_t>::max()/2);
        if(!cc)throw std::runtime_error("forced row components refused");
        cv::Mat1i denseLabels;
        const int n=cv::connectedComponents(core,denseLabels,8);
        cv::Mat1i painted(area.size(),0);
        if(size_t(n)!=cc->components().size()+1)throw std::runtime_error("row count differs");
        for(int c=0;c<n-1;++c)cc->paint(painted,c,c+1);
        equal(painted,denseLabels,"streamed core component raster differs");
        auto maskSource=[&](cv::Rect window,cv::Mat1b& out){area(window).copyTo(out);};
        compact_distance::SourceCoreRows source(d,roi,maskSource,steps,.6,64);
        cv::Mat1b streamed(area.size());
        for(int y=0;y<area.rows;++y){const auto* p=source.row(y);std::copy(p,p+area.cols,streamed.ptr<uchar>(y));}
        equal(streamed,core,"source-mask tiled core differs");
    }
    // Occupied margins may be excluded from the dilation rectangle, but
    // a free pixel in the original halo must still influence the tile.
    for(const auto& bounds : {cv::Rect(17,19,124,102), cv::Rect(61,58,5,9),
                              cv::Rect(0,40,28,113), cv::Rect(130,0,63,33)}) {
        cv::Mat1b a(193,193,uchar(0));
        a(bounds).setTo(255);
        if(bounds.width>10) a.col(bounds.x+bounds.width/2).setTo(0);
        cv::Mat1f baseline;
        cv::distanceTransform(a,baseline,cv::DIST_L2,cv::DIST_MASK_PRECISE);
        auto d=compact_distance::Field::build(a,128,0);
        for(int tileSide : {32,64,128}) for(int steps : {1,5,15}) {
            auto core=compact_distance::coreMask(d,{0,0,a.cols,a.rows},a,steps,.6,tileSide);
            equal(core,referenceCore(baseline,a,steps,.6),"occupied margin / halo differs");
        }
    }
    // This strip contains >255 squared-distance values, yet each 128-cell
    // tile has only 128 distinct values: a local dictionary can represent it.
    cv::Mat1b ramp(64,256,uchar(255));ramp.col(0).setTo(0);
    cv::Mat1f rampRef;cv::distanceTransform(ramp,rampRef,cv::DIST_L2,cv::DIST_MASK_PRECISE);
    auto rampField=compact_distance::Field::build(ramp);
    equal(rampField.materialize({0,0,ramp.cols,ramp.rows}),rampRef,"dictionary strip differs");
    for(bool transpose:{false,true}){
        // Long regular walls produce exact constant/one-axis micro-tiles.
        // Unequal dimensions and edge blocks exercise partial tiles.
        cv::Mat1b regular(263,257,uchar(255));
        for(int x=0;x<regular.cols;x+=43)regular.col(x).setTo(0);
        if(transpose)cv::transpose(regular,regular);
        cv::Mat1f expected;cv::distanceTransform(regular,expected,cv::DIST_L2,cv::DIST_MASK_PRECISE);
        auto axisField=compact_distance::Field::build(regular);
        equal(axisField.materialize({0,0,regular.cols,regular.rows}),expected,"axis micro-tile decode differs");
        cv::Mat1w sq;
        CV_Assert(axisField.materializeSquared({0,0,regular.cols,regular.rows},sq));
        for(int y=0;y<regular.rows;++y)for(int x=0;x<regular.cols;++x)
            CV_Assert(axisField(y,x)==expected(y,x)&&compact_distance::roots()[sq(y,x)]==expected(y,x));
        CV_Assert(axisField.payloadBytes()<regular.total()/2);
    }
    std::cout<<"300 random/large exact EDT/crop/core/streamed component comparisons plus axis strips\n";
}
