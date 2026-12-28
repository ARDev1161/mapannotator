#include <opencv2/imgproc.hpp>
#include "../preparing/mappreprocessing.hpp"
#include "../preparing/crop_components.hpp"
#include <queue>
#include <random>
#include <iostream>
#include <stdexcept>

static cv::Mat reference(const cv::Mat1b& m,bool diagonal) {
    cv::Mat1b visited(m.size(),uchar(0)), out=m.clone();
    std::queue<cv::Point> q;
    for(int y=0;y<m.rows;++y) for(int x=0;x<m.cols;++x)
        if(m(y,x)==0) {visited(y,x)=1;q.emplace(x,y);}
    while(!q.empty()) {
        auto p=q.front();q.pop();
        for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
            if((!dx&&!dy)||(!diagonal&&dx&&dy)) continue;
            int x=p.x+dx,y=p.y+dy;
            if((unsigned)x>=(unsigned)m.cols||(unsigned)y>=(unsigned)m.rows||visited(y,x)||m(y,x)==255) continue;
            visited(y,x)=1;q.emplace(x,y);
        }
    }
    for(int y=0;y<m.rows;++y) for(int x=0;x<m.cols;++x)
        if(m(y,x)!=0&&m(y,x)!=255&&!visited(y,x)) out(y,x)=255;
    return out;
}
int main() {
    std::mt19937 random(2073);
    for(int i=0;i<1000;++i) {
        cv::Mat1b parent(4+random()%35,4+random()%35);
        const uchar values[]={0,1,100,205,254,255,255,255};
        for(auto& v:parent) v=values[random()%8];
        // Include all black/all gray/all white, narrow and noncontiguous crops.
        if(i%9==0) parent.setTo(values[(i/9)%8]);
        cv::Mat1b m=parent(cv::Rect(1,1,parent.cols-2,parent.rows-2));
        auto before=parent.clone();
        for(int conn:{4,8}) {
            auto expect=reference(m,conn==8);
            auto actual=MapPreprocessing::removeGrayIslands(m,conn);
            if(cv::countNonZero(actual!=expect)||cv::countNonZero(parent!=before)) throw std::runtime_error("island parity or input mutation");
            const double threshold=(i%3==0)?51.:random()%256+.5;
            if(crop_components::grayThresholdEquivalent(m,threshold)){
                cv::Mat direct,after;
                cv::threshold(m,direct,threshold,255,cv::THRESH_BINARY);
                cv::threshold(expect,after,threshold,255,cv::THRESH_BINARY);
                CV_Assert(cv::countNonZero(direct!=after)==0);
            }
            cv::Mat1f f;m.convertTo(f,CV_32F,1./255.);
            auto result=MapPreprocessing::removeGrayIslands(f,conn);
            cv::Mat1b quantized; result.convertTo(quantized,CV_8U,255.);
            if(cv::countNonZero(quantized!=expect)) throw std::runtime_error("float path parity");
        }
    }
    std::cout<<"1000 random maps incl strided input and both connectivity modes: exact\n";
}
