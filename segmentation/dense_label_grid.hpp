#pragma once
#include <opencv2/core.hpp>
#include <algorithm>

// Dense fallback / small-map path with the same read/write/run interface as
// the sparse block grid. All scans stay sequential for dense labels.
template<class Label> class DenseLabelGrid {
public:
    using value_type=Label;
    static constexpr bool is_hybrid=false;
    template<class Area> explicit DenseLabelGrid(const Area& area):size_(area.size()){}
    void initialize(){mat_=cv::Mat_<Label>::zeros(size_);}
    cv::Mat_<Label>& mat(){return mat_;}
    cv::Size size()const{return size_;}
    int rows()const{return size_.height;}int cols()const{return size_.width;}
    size_t total()const{return size_t(rows())*cols();}
    Label get(int i)const{return mat_.template ptr<Label>()[i];}
    void set(int i,Label v){mat_.template ptr<Label>()[i]=v;}
    void fill(int i,int count,Label v){auto*p=mat_.template ptr<Label>()+i;std::fill(p,p+count,v);}
    void finishGrowth(){}
    template<class Fn>void forRowRuns(int y,int from,int to,Fn fn)const{
        const auto*p=mat_.template ptr<Label>(y);
        for(int x=from;x<to;){const auto v=p[x];int a=x++;while(x<to&&p[x]==v)++x;fn(a,x,v);}
    }
private:
    cv::Size size_;
    cv::Mat_<Label> mat_;
};
