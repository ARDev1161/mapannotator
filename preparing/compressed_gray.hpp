#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>
#include <opencv2/core.hpp>

// Exact row-indexed grayscale source for an owned, reusable working raster.
// A fragmented input is rejected before compressed storage becomes expensive.
class CompressedGray {
    std::vector<uint32_t> ends_;
    std::vector<uchar> values_;
    static constexpr size_t runBytes=sizeof(uint32_t)+sizeof(uchar);
    std::vector<size_t> offsets_;
    mutable std::vector<uchar> row_;
    mutable int cachedY_=-1;
    bool black_=false,white_=false,gray_=false;
    static constexpr uchar Black=190,White=230;
    size_t first(int y,int x)const {
        return std::upper_bound(ends_.begin()+offsets_[y],ends_.begin()+offsets_[y+1],uint32_t(x))-ends_.begin();
    }
public:
    int rows=0,cols=0;
    cv::Size size()const{return {cols,rows};}
    bool empty()const{return rows==0||cols==0;}
    bool mixed()const{return black_&&white_&&gray_;}
    size_t total()const{return size_t(rows)*cols;}
    size_t bytes()const{return ends_.capacity()*sizeof(uint32_t)+values_.capacity()*sizeof(uchar)+offsets_.capacity()*sizeof(size_t)+row_.capacity();}
    static std::optional<CompressedGray> build(const cv::Mat1b& src,size_t limit=0) {
        CompressedGray out;out.rows=src.rows;out.cols=src.cols;
        if(!limit)limit=src.total()/3;
        if(limit<runBytes*16+(size_t(src.rows)+1)*sizeof(size_t)+size_t(src.cols))return std::nullopt;
        // Count first, so every buffer is allocated exactly once; rejected
        // fragmented inputs do not create a large partial compressed raster.
        const size_t fixed=(size_t(src.rows)+1)*sizeof(size_t)+size_t(src.cols);
        const size_t runLimit=(limit-fixed)/runBytes;
        size_t count=0;
        for(int y=0;y<src.rows;++y){
            const auto* p=src.ptr<uchar>(y);
            for(int x=0;x<src.cols;){
                const uchar value=p[x++];
                out.black_|=value<=Black;out.white_|=value>=White;
                out.gray_|=value>Black&&value<White;
                if(++count>runLimit)return std::nullopt;
                while(x<src.cols&&p[x]==value)++x;
            }
        }
        out.offsets_.reserve(size_t(src.rows)+1);
        out.row_.resize(src.cols);out.ends_.reserve(count);out.values_.reserve(count);
        for(int y=0;y<src.rows;++y){
            out.offsets_.push_back(out.ends_.size());
            const auto* p=src.ptr<uchar>(y);
            for(int x=0;x<src.cols;){
                const uchar value=p[x++];
                while(x<src.cols&&p[x]==value)++x;
                out.ends_.push_back(uint32_t(x));out.values_.push_back(value);
            }
        }
        out.offsets_.push_back(out.ends_.size());
        return out;
    }
    uchar operator()(int y,int x)const{return values_[first(y,x)];}
    template<class U> const U* ptr(int y)const {
        static_assert(std::is_same_v<U,uchar>,"Grayscale row only");
        if(cachedY_!=y){
            auto* dst=row_.data();int x=0;
            for(size_t i=offsets_[y];i<offsets_[y+1];++i){
                std::fill(dst+x,dst+ends_[i],values_[i]);x=ends_[i];
            }
            cachedY_=y;
        }
        return row_.data();
    }
    cv::Mat1b operator()(cv::Rect roi)const {
        CV_Assert(roi.x>=0&&roi.y>=0&&roi.br().x<=cols&&roi.br().y<=rows);
        cv::Mat1b out(roi.size());
        for(int y=roi.y;y<roi.br().y;++y){
            auto* dst=out.ptr<uchar>(y-roi.y);int x=roi.x;
            auto it=first(y,x);
            while(x<roi.br().x){
                int end=std::min<int>(ends_[it],roi.br().x);
                std::fill(dst+x-roi.x,dst+end-roi.x,values_[it]);x=end;++it;
            }
        }
        return out;
    }
    cv::Mat1b observedOccupied()const {
        cv::Mat1b result(size());
        for(int y=0;y<rows;++y){
            auto* dst=result.ptr<uchar>(y);int x=0;
            for(size_t i=offsets_[y];i<offsets_[y+1];++i){
                std::fill(dst+x,dst+ends_[i],values_[i]<=Black?255:0);x=ends_[i];
            }
        }
        return result;
    }
};
