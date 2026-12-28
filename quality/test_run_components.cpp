#include "../segmentation/run_components.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <chrono>
#include <iostream>
#include <random>
#include <stdexcept>
using run_components::Components;
void require(bool b, const char *message) { if(!b) throw std::runtime_error(message); }
cv::Mat1b dense(const cv::Mat1b &input, int conn, int threshold) {
    cv::Mat1i lab;
    cv::Mat stats, cent;
    cv::connectedComponentsWithStats(input,lab,stats,cent,conn,CV_32S);
    cv::Mat1b out(input.size(),uchar(0));
    for(int y=0;y<input.rows;++y) for(int x=0;x<input.cols;++x)
        if(lab(y,x) && stats.at<int>(lab(y,x),cv::CC_STAT_AREA)>=threshold) out(y,x)=255;
    return out;
}
void check(const cv::Mat1b &input, int conn, int &orderMismatch) {
    cv::Mat1i lab;
    cv::Mat stats, cent;
    int n = cv::connectedComponentsWithStats(input,lab,stats,cent,conn,CV_32S);
    auto cc=Components::build(input,conn,std::numeric_limits<size_t>::max()/2);
    require(bool(cc),"forced intervals refused");
    require(cc->components().size()+1==static_cast<size_t>(n),"component count");
    cv::Mat1i rendered(input.size(),0);
    for(int c=0;c<n-1;++c) {
        const auto &p=cc->components()[c];
        const auto &r=cc->runs()[p.first];
        const int ref=lab(r.y,r.begin);
        require(ref>0,"positive label");
        if(ref!=c+1) ++orderMismatch;
        require(p.area==stats.at<int>(ref,cv::CC_STAT_AREA),"area");
        require(p.bounds==cv::Rect(stats.at<int>(ref,0),stats.at<int>(ref,1),stats.at<int>(ref,2),stats.at<int>(ref,3)),"bounds");
        cc->forRuns(c,[&](const Components::Run &r) {
            for(int x=r.begin;x<r.end;++x) {require(lab(r.y,x)==ref,"run membership"); require(rendered(r.y,x)==0,"run overlap");}
        });
        cc->paint(rendered,c,ref);
    }
    require(cv::countNonZero(rendered!=lab)==0,"label raster");
    for(int t:{0,1,4,11,30,100})
        require(cv::countNonZero(run_components::filter(*cc,input.size(),t)!=dense(input,conn,t))==0,"area filter");
}
int main(int argc,char**argv) {
    cv::setNumThreads(1);
    int miss4=0,miss8=0;
    std::mt19937 rng(45);
    for(int t=0;t<2000;t++) {
        cv::Mat1b storage(1+rng()%79,4+rng()%87,uchar(0));
        cv::Mat1b m=storage(cv::Rect(1,0,storage.cols-3,storage.rows));
        int density=rng()%101;
        for(int y=0;y<m.rows;++y)for(int x=0;x<m.cols;++x)m(y,x)=rng()%100<density?1+rng()%255:0;
        check(m,4,miss4);check(m,8,miss8);
    }
    cv::Mat1b holes(103,101,uchar(255));cv::circle(holes,{40,40},20,cv::Scalar(0),-1);cv::circle(holes,{40,40},10,cv::Scalar(10),-1);
    check(holes,4,miss4);check(holes,8,miss8);require(miss8==0,"BBDT labels");
    cv::Mat1b checker(128,128);
    for(int y=0;y<128;++y)for(int x=0;x<128;++x)checker(y,x)=(x+y)%2;
    require(!Components::build(checker,4),"dense fallback missing");
    std::cout<<"4002 cases passed; 4-connectivity numeric mismatches="<<miss4<<"; 8-connectivity="<<miss8<<"\n";
    for(int i=1;i<argc;++i) {
        auto raw=cv::imread(argv[i],cv::IMREAD_GRAYSCALE);
        require(!raw.empty(),"read failed");
        for(bool obstacles:{false,true}) {
            cv::Mat1b mask; cv::compare(raw,obstacles?190:230,mask,obstacles?cv::CMP_LE:cv::CMP_GE);
            for(int conn:{4,8}) {
                auto cc=Components::build(mask,conn);
                if(!cc){std::cout<<argv[i]<<" fallback\n";continue;}
                require(cv::countNonZero(run_components::filter(*cc,mask.size(),100)!=dense(mask,conn,100))==0,"map mask");
                std::vector<double> rleTime,denseTime;
                auto test=[&](bool sparse) {
                    auto a=std::chrono::steady_clock::now();
                    cv::Mat1b result;
                    if(sparse) {auto c=Components::build(mask,conn);result=run_components::filter(*c,mask.size(),100);}
                    else result=dense(mask,conn,100);
                    auto b=std::chrono::steady_clock::now();
                    (sparse?rleTime:denseTime).push_back(std::chrono::duration<double,std::milli>(b-a).count());
                };
                for(int j=0;j<7;++j){test(j%2);test(!(j%2));}
                std::sort(rleTime.begin(),rleTime.end());std::sort(denseTime.begin(),denseTime.end());
                std::cout<<argv[i]<<" "<<mask.cols<<"x"<<mask.rows<<" "<<(obstacles?"occupied":"free")<<" C"<<conn
                         <<" runs="<<cc->runs().size()<<" comps="<<cc->components().size()<<" RLE_bytes="<<cc->storageBytes()<<" label_bytes="<<mask.total()*4<<" ms RLE="<<rleTime[3]<<" dense="<<denseTime[3]<<"\n";
            }
        }
    }
}
