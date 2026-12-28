#pragma once
#include <cstdint>
#include <algorithm>
#include <vector>
#include <opencv2/core.hpp>

// Immutable one-bit map of traversable pixels, with constant-time lookup
// and bounded rectangular materialization for OpenCV tile kernels.
class PackedArea {
public:
    explicit PackedArea(const cv::Mat1b& src):rows(src.rows),cols(src.cols),
      bits_((src.total()+63)/64,0) {
        size_t i=0;
        for(int y=0;y<rows;++y){
            const auto*p=src.ptr<uchar>(y);
            for(int x=0;x<cols;++x,++i)if(p[x])bits_[i>>6]|=uint64_t(1)<<(i&63);
        }
    }
    cv::Size size()const{return {cols,rows};}
    size_t total()const{return size_t(rows)*cols;}
    bool empty()const{return !rows||!cols;}
    uchar operator()(int y,int x)const{
        const size_t i=size_t(y)*cols+x;
        return uchar((bits_[i>>6]>>(i&63))&1);
    }
    void fill(cv::Rect roi,cv::Mat1b& dst)const{
        dst.create(roi.size());
        for(int y=0;y<roi.height;++y){
            auto*p=dst.ptr<uchar>(y);
            size_t i=size_t(roi.y+y)*cols+roi.x;
            for(int x=0;x<roi.width;){
                uint64_t word=bits_[i>>6]>>(i&63);
                int n=std::min(roi.width-x,64-int(i&63));
                // Common all-zero / all-one aligned blocks avoid scalar decode.
                if(n==64&&(word==0||word==~uint64_t(0)))std::fill(p+x,p+x+n,word?uchar(1):uchar(0));
                else for(int j=0;j<n;++j)p[x+j]=uchar((word>>j)&1);
                x+=n;i+=n;
            }
        }
    }
    int countRange(int start,int length)const{
        int count=0;size_t i=start;
        while(length){
            int shift=i&63,n=std::min(length,64-shift);
            uint64_t v=bits_[i>>6]>>shift;
            if(n<64)v&=(uint64_t(1)<<n)-1;
            count+=__builtin_popcountll(v);i+=n;length-=n;
        }
        return count;
    }
    int rows,cols;
private:
    std::vector<uint64_t> bits_;
};
