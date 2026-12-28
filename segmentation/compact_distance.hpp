#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <variant>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include "integer_edt.hpp"

namespace compact_distance {

// A distance transform on a pixel lattice has integer squared distances.
// Store each tile in the narrowest exact format; retain floats for tiles whose
// range or values do not permit a lossless integer representation.
inline const std::array<float, 65536>& roots() {
    static const auto lut = [] {
        std::array<float, 65536> result{};
        for (size_t q=0;q<result.size();++q) result[q]=std::sqrt(static_cast<float>(q));
        return result;
    }();
    return lut;
}

// Verify the platform's OpenCV precise EDT rounding for each reachable
// uint16 squared lattice distance. If it differs from the LUT, retain
// OpenCV's original float path instead of changing the comparison values.
inline bool integerLatticeCompatible(){
    static const bool result=[] {
        cv::Mat1b probe(256,256,uchar(255));
        probe(0,0)=0;
        cv::Mat1f d;cv::distanceTransform(probe,d,cv::DIST_L2,cv::DIST_MASK_PRECISE);
        for(int y=0;y<probe.rows;++y)for(int x=0;x<probe.cols;++x){
            unsigned q=unsigned(x*x+y*y);
            if(q<=65535&&d(y,x)!=roots()[q])return false;
        }
        return true;
    }();
    return result;
}

class Field {
    static constexpr int side=128;
    using U8=std::vector<uint8_t>;
    using U16=std::vector<uint16_t>;
    using F32=std::vector<float>;
    struct Indexed8 {
        U8 indices;
        U16 squared;
        F32 values;
    };
    // Each 8x8 micro-tile may be constant, depend only on x, depend
    // only on y, or retain all values. This is lossless and offers bounded
    // random access without traversing RLE chains on every frontier step.
    template<class T> struct AxisValues {
        static constexpr int block=8,shift=3,mask=7;
        static constexpr uint16_t offsetMask=(1u<<14)-1;
        int width=0,blockCols=0;
        std::vector<uint16_t> index;
        std::vector<T> values;
        static std::optional<AxisValues> encode(const std::vector<T>& input,int w,int h){
            AxisValues out;out.width=w;out.blockCols=(w+mask)>>shift;
            out.index.reserve(size_t(out.blockCols)*((h+mask)>>shift));
            for(int y=0;y<h;y+=block)for(int x=0;x<w;x+=block){
                int bw=std::min(block,w-x),bh=std::min(block,h-y);
                const T* first=input.data()+size_t(y)*w+x;
                bool horizontal=true,vertical=true;
                for(int j=0;j<bh&&(horizontal||vertical);++j){
                    const auto* row=first+size_t(j)*w;
                    for(int k=0;k<bw;++k){
                        horizontal &= row[k]==first[k];
                        vertical &= row[k]==row[0];
                        if(!horizontal&&!vertical)break;
                    }
                }
                CV_DbgAssert(out.values.size()<=offsetMask);
                unsigned mode=horizontal?(vertical?1u:2u):(vertical?3u:0u);
                out.index.push_back(uint16_t(out.values.size()|(mode<<14)));
                if(mode==1)out.values.push_back(first[0]);
                else if(mode==2)out.values.insert(out.values.end(),first,first+bw);
                else if(mode==3)for(int j=0;j<bh;++j)out.values.push_back(first[size_t(j)*w]);
                else for(int j=0;j<bh;++j)
                    out.values.insert(out.values.end(),first+size_t(j)*w,first+size_t(j)*w+bw);
            }
            if((out.index.size()*sizeof(uint16_t)+out.values.size()*sizeof(T))*100>=input.size()*sizeof(T)*85)
                return std::nullopt;
            out.values.shrink_to_fit();
            return out;
        }
        T at(int y,int x)const{
            uint16_t desc=index[size_t(y>>shift)*blockCols+(x>>shift)];
            const T* base=values.data()+(desc&offsetMask);
            switch(desc>>14){
                case 1:return base[0];
                case 2:return base[x&mask];
                case 3:return base[y&mask];
                default:return base[(y&mask)*std::min(block,width-(x&~mask))+(x&mask)];
            }
        }
        template<class Out,class Decode>
        void copyRow(int y,int x,int n,Out* dst,Decode decode)const {
            while(n){
                const int localX=x&mask, localY=y&mask;
                const int count=std::min(n,block-localX);
                const uint16_t desc=index[size_t(y>>shift)*blockCols+(x>>shift)];
                const T* base=values.data()+(desc&offsetMask);
                switch(desc>>14){
                    case 1:std::fill_n(dst,count,decode(base[0]));break;
                    case 3:std::fill_n(dst,count,decode(base[localY]));break;
                    case 0:base+=localY*std::min(block,width-(x&~mask));[[fallthrough]];
                    case 2:for(int k=0;k<count;++k)dst[k]=decode(base[localX+k]);break;
                }
                x+=count;dst+=count;n-=count;
            }
        }
        size_t payload()const{return index.size()*sizeof(uint16_t)+values.size()*sizeof(T);}
    };
    using Axis8=AxisValues<uint8_t>;
    using Axis16=AxisValues<uint16_t>;
    struct AxisIndexed8 {Axis8 indices; U16 squared; F32 values;};
    struct DictionaryScratch {
        std::array<uint16_t,65536> code;
        DictionaryScratch(){code.fill(65535);}
    };
    struct Tile {
        int width=0,height=0;
        std::variant<float,U8,U16,F32,Indexed8,Axis8,Axis16,AxisIndexed8> data{0.f};

        void store8(U8 out){
            if(auto axis=Axis8::encode(out,width,height))data=std::move(*axis);
            else data=std::move(out);
        }
        void store16(U16 out,DictionaryScratch& scratch){
            const auto& lut=roots();
            if(out.size()>512){
                auto& code=scratch.code;Indexed8 indexed;
                indexed.indices.resize(out.size());indexed.squared.reserve(256);
                bool fits=true;
                for(size_t i=0;i<out.size();++i){
                    const uint16_t q=out[i];
                    if(code[q]==65535){
                        if(indexed.squared.size()==256){fits=false;break;}
                        code[q]=static_cast<uint16_t>(indexed.squared.size());indexed.squared.push_back(q);
                    }
                    indexed.indices[i]=static_cast<uint8_t>(code[q]);
                }
                for(uint16_t q:indexed.squared)code[q]=65535;
                if(fits&&indexed.indices.size()+indexed.squared.size()*6<out.size()*2){
                    indexed.squared.shrink_to_fit();indexed.values.reserve(indexed.squared.size());
                    for(uint16_t q:indexed.squared)indexed.values.push_back(lut[q]);
                    if(auto axis=Axis8::encode(indexed.indices,width,height))
                        data=AxisIndexed8{std::move(*axis),std::move(indexed.squared),std::move(indexed.values)};
                    else data=std::move(indexed);
                    return;
                }
            }
            if(auto axis=Axis16::encode(out,width,height))data=std::move(*axis);
            else data=std::move(out);
        }
        void encodeSquared(const cv::Mat1i& a,DictionaryScratch& scratch){
            width=a.cols;height=a.rows;
            double mn,mx;cv::minMaxLoc(a,&mn,&mx);
            CV_DbgAssert(mn>=0&&mx<=65535);
            if(mn==mx){data=roots()[static_cast<unsigned>(mn)];return;}
            if(mx<=255){
                U8 out(a.total());size_t k=0;
                for(int y=0;y<a.rows;++y){const auto* row=a.ptr<int>(y);
                    for(int x=0;x<a.cols;++x)out[k++]=uint8_t(row[x]);}
                store8(std::move(out));
            }else{
                U16 out(a.total());size_t k=0;
                for(int y=0;y<a.rows;++y){const auto* row=a.ptr<int>(y);
                    for(int x=0;x<a.cols;++x)out[k++]=uint16_t(row[x]);}
                store16(std::move(out),scratch);
            }
        }
        void encode(const cv::Mat1f& a, DictionaryScratch& scratch) {
            width=a.cols;height=a.rows;
            double mn,mx;cv::minMaxLoc(a,&mn,&mx);
            if(mn==mx){data=static_cast<float>(mn);return;}
            if(mx<=roots().back() && mn>=0) {
                const bool byte=mx<=roots()[255];
                const auto& lut=roots();
                bool exact=true;
                if(byte) {
                    U8 out(a.total());size_t k=0;
                    for(int y=0;y<a.rows&&exact;++y) {
                        const auto* row=a.ptr<float>(y);
                        for(int x=0;x<a.cols;++x) {
                            unsigned q=static_cast<unsigned>(row[x]*row[x]+.5f);
                            if(q>255||lut[q]!=row[x]){exact=false;break;}
                            out[k++]=static_cast<uint8_t>(q);
                        }
                    }
                    if(exact){store8(std::move(out));return;}
                } else {
                    U16 out(a.total());size_t k=0;
                    for(int y=0;y<a.rows&&exact;++y) {
                        const auto* row=a.ptr<float>(y);
                        for(int x=0;x<a.cols;++x) {
                            unsigned q=static_cast<unsigned>(row[x]*row[x]+.5f);
                            if(q>65535||lut[q]!=row[x]){exact=false;break;}
                            out[k++]=static_cast<uint16_t>(q);
                        }
                    }
                    if(exact){store16(std::move(out),scratch);return;}
                }
            }
            F32 out(a.total());size_t k=0;
            for(int y=0;y<a.rows;++y) {
                const auto* row=a.ptr<float>(y);
                std::copy(row,row+a.cols,out.begin()+k);k+=a.cols;
            }
            data=std::move(out);
        }
        float at(int y,int x)const {
            size_t i=size_t(y)*width+x;
            if(auto p=std::get_if<U8>(&data))return roots()[(*p)[i]];
            if(auto p=std::get_if<U16>(&data))return roots()[(*p)[i]];
            if(auto p=std::get_if<Indexed8>(&data))return p->values[p->indices[i]];
            if(auto p=std::get_if<Axis8>(&data))return roots()[p->at(y,x)];
            if(auto p=std::get_if<Axis16>(&data))return roots()[p->at(y,x)];
            if(auto p=std::get_if<AxisIndexed8>(&data))return p->values[p->indices.at(y,x)];
            if(auto p=std::get_if<F32>(&data))return (*p)[i];
            return std::get<float>(data);
        }
        void copyRow(int y,int x,int n,float* dst)const {
            size_t i=size_t(y)*width+x;
            const auto& lut=roots();
            if(auto p=std::get_if<U8>(&data)) {
                const auto* s=p->data()+i;
                for(int k=0;k<n;++k)dst[k]=lut[s[k]];
            } else if(auto p=std::get_if<U16>(&data)) {
                const auto* s=p->data()+i;
                for(int k=0;k<n;++k)dst[k]=lut[s[k]];
            } else if(auto p=std::get_if<Indexed8>(&data)) {
                const auto* s=p->indices.data()+i;
                for(int k=0;k<n;++k)dst[k]=p->values[s[k]];
            } else if(auto p=std::get_if<Axis8>(&data)){
                p->copyRow(y,x,n,dst,[&](auto q){return lut[q];});
            } else if(auto p=std::get_if<Axis16>(&data)){
                p->copyRow(y,x,n,dst,[&](auto q){return lut[q];});
            } else if(auto p=std::get_if<AxisIndexed8>(&data)){
                p->indices.copyRow(y,x,n,dst,[&](auto i){return p->values[i];});
            } else if(auto p=std::get_if<F32>(&data))
                std::copy_n(p->data()+i,n,dst);
            else
                std::fill_n(dst,n,std::get<float>(data));
        }
        bool squaredAvailable()const {
            if(std::holds_alternative<U8>(data)||std::holds_alternative<U16>(data)||std::holds_alternative<Indexed8>(data)||std::holds_alternative<Axis8>(data)||std::holds_alternative<Axis16>(data)||std::holds_alternative<AxisIndexed8>(data))return true;
            if(const auto* c=std::get_if<float>(&data)){
                if(*c<0.f||*c>roots().back())return false;
                unsigned q=static_cast<unsigned>((*c)*(*c)+.5f);
                return q<=65535 && roots()[q]==*c;
            }
            return false;
        }
        void copySquared(int y,int x,int n,uint16_t* dst)const{
            size_t i=size_t(y)*width+x;
            if(auto p=std::get_if<U8>(&data)) {
                const auto* s=p->data()+i;
                for(int k=0;k<n;++k)dst[k]=s[k];
            } else if(auto p=std::get_if<U16>(&data)) std::copy_n(p->data()+i,n,dst);
            else if(auto p=std::get_if<Indexed8>(&data)) {
                const auto* s=p->indices.data()+i;
                for(int k=0;k<n;++k)dst[k]=p->squared[s[k]];
            } else if(auto p=std::get_if<Axis8>(&data)){
                p->copyRow(y,x,n,dst,[](auto q){return q;});
            } else if(auto p=std::get_if<Axis16>(&data)){
                p->copyRow(y,x,n,dst,[](auto q){return q;});
            } else if(auto p=std::get_if<AxisIndexed8>(&data)){
                p->indices.copyRow(y,x,n,dst,[&](auto i){return p->squared[i];});
            } else {
                float c=std::get<float>(data);
                std::fill_n(dst,n,static_cast<uint16_t>(c*c+.5f));
            }
        }
        size_t payload()const{
            if(auto p=std::get_if<U8>(&data))return p->size();
            if(auto p=std::get_if<U16>(&data))return p->size()*sizeof(uint16_t);
            if(auto p=std::get_if<F32>(&data))return p->size()*sizeof(float);
            if(auto p=std::get_if<Indexed8>(&data))return p->indices.size()+p->squared.size()*sizeof(uint16_t)+p->values.size()*sizeof(float);
            if(auto p=std::get_if<Axis8>(&data))return p->payload();
            if(auto p=std::get_if<Axis16>(&data))return p->payload();
            if(auto p=std::get_if<AxisIndexed8>(&data))return p->indices.payload()+p->squared.size()*sizeof(uint16_t)+p->values.size()*sizeof(float);
            return sizeof(float);
        }
    };
    cv::Size size_;
    int cols_=0;
    std::vector<Tile> tiles_;
    Field(cv::Size s):size_(s),cols_((s.width+side-1)/side),
        tiles_(size_t(cols_)*((s.height+side-1)/side)){}
    Tile& tile(int y,int x){return tiles_[size_t(y/side)*cols_+x/side];}
    const Tile& tile(int y,int x)const{return tiles_[size_t(y/side)*cols_+x/side];}
    static cv::Rect expand(cv::Rect r,int h,cv::Size s){
        int x0=std::max(0,r.x-h),y0=std::max(0,r.y-h);
        int x1=std::min(s.width,r.br().x+h),y1=std::min(s.height,r.br().y+h);
        return {x0,y0,x1-x0,y1-y0};
    }
public:
    cv::Size size()const{return size_;}
    float operator()(int y,int x)const{return tile(y,x).at(y%side,x%side);}
    size_t payloadBytes()const{
        size_t n=tiles_.size()*sizeof(Tile);
        for(const auto& t:tiles_)n+=t.payload();
        return n;
    }
    cv::Mat1f materialize(cv::Rect r)const{
        CV_Assert(r.x>=0&&r.y>=0&&r.br().x<=size_.width&&r.br().y<=size_.height);
        cv::Mat1f out(r.size());
        for(int y=0;y<r.height;++y){
            float* dst=out.ptr<float>(y);
            for(int x=r.x;x<r.br().x;){
                const auto& t=tile(r.y+y,x);
                int n=std::min(r.br().x-x,t.width-x%side);
                t.copyRow((r.y+y)%side,x%side,n,dst+x-r.x);
                x+=n;
            }
        }
        return out;
    }
    bool materializeSquared(cv::Rect r,cv::Mat1w& out)const {
        // Verify every intersecting tile before allocation or decoding.
        for(int y=(r.y/side)*side;y<r.br().y;y+=side)
            for(int x=(r.x/side)*side;x<r.br().x;x+=side)
                if(!tile(y,x).squaredAvailable())return false;
        out.create(r.size());
        for(int y=0;y<r.height;++y){
            auto* dst=out.ptr<uint16_t>(y);
            for(int x=r.x;x<r.br().x;){
                const auto& t=tile(r.y+y,x);
                int n=std::min(r.br().x-x,t.width-x%side);
                t.copySquared((r.y+y)%side,x%side,n,dst+x-r.x);
                x+=n;
            }
        }
        return true;
    }
    static Field build(const cv::Mat1b& a,int workSide=1024,size_t fullScratchBudget=16*1024*1024){
        CV_Assert(!a.empty()&&workSide>=side&&workSide%side==0);
        Field field(a.size());
        DictionaryScratch dictionary;
        // With no zero pixels OpenCV uses a constant sentinel. Ask OpenCV for
        // that value and represent it without allocating a full distance map.
        if(static_cast<size_t>(cv::countNonZero(a))==a.total()){
            cv::Mat1b one(1,1,uchar(1));cv::Mat1f d;cv::distanceTransform(one,d,cv::DIST_L2,cv::DIST_MASK_PRECISE);
            for(int y=0;y<a.rows;y+=side)for(int x=0;x<a.cols;x+=side){
                auto& t=field.tile(y,x);t.width=std::min(side,a.cols-x);t.height=std::min(side,a.rows-y);t.data=d(0,0);
            }
            return field;
        }
        // A bounded full transform avoids overlapping halo work on ordinary
        // maps while keeping the scratch budget independent of larger maps.
        if(a.total()<=fullScratchBudget/sizeof(float)){
            cv::Mat1f d;cv::distanceTransform(a,d,cv::DIST_L2,cv::DIST_MASK_PRECISE);
            for(int y=0;y<a.rows;y+=side)for(int x=0;x<a.cols;x+=side){
                const cv::Rect r(x,y,std::min(side,a.cols-x),std::min(side,a.rows-y));
                field.tile(y,x).encode(d(r),dictionary);
            }
            return field;
        }
        cv::Mat1f local;cv::Mat1i localSquared;
        integer_edt::Scratch integerScratch;
        // Normal-size maps have a well-tested fast OpenCV path. Only large
        // maps (or tests explicitly forcing bounded tiled work) opt in.
        bool tryInteger=(a.total()>=16U*1024U*1024U||fullScratchBudget==0)
                         &&integerLatticeCompatible();
        for(int y0=0;y0<a.rows;y0+=workSide)for(int x0=0;x0<a.cols;x0+=workSide) {
            cv::Rect core(x0,y0,std::min(workSide,a.cols-x0),std::min(workSide,a.rows-y0));
            int halo=128;
            cv::Rect roi;bool integer=false;
            // Expand until every computed core distance is no greater than
            // the distance to the closest omitted pixel. Then a nearer
            // obstacle outside the ROI is mathematically impossible.
            for(;;){
                roi=expand(core,halo,a.size());
                integer=tryInteger&&integer_edt::transform(a(roi),localSquared,integerScratch);
                double maxD=0;
                if(integer){
                    cv::minMaxLoc(localSquared(core-roi.tl()),nullptr,&maxD);
                    if(maxD>65535)integer=false;
                }
                if(!integer){
                    // A failed range/geometry attempt should not repeatedly
                    // charge unusual open maps for both distance transforms.
                    tryInteger=false;
                    localSquared.release();integerScratch.vertical.release();
                    cv::distanceTransform(a(roi),local,cv::DIST_L2,cv::DIST_MASK_PRECISE);
                    cv::minMaxLoc(local(core-roi.tl()),nullptr,&maxD);
                }else local.release();
                int bound=std::numeric_limits<int>::max();
                if(roi.x>0)bound=std::min(bound,core.x-roi.x+1);
                if(roi.y>0)bound=std::min(bound,core.y-roi.y+1);
                if(roi.br().x<a.cols)bound=std::min(bound,roi.br().x-core.br().x+1);
                if(roi.br().y<a.rows)bound=std::min(bound,roi.br().y-core.br().y+1);
                if((integer?maxD<=double(bound)*bound:maxD<=bound)||roi.size()==a.size())break;
                halo=std::min(std::max(a.rows,a.cols),halo*2);
            }
            for(int y=core.y;y<core.br().y;y+=side)for(int x=core.x;x<core.br().x;x+=side){
                const cv::Rect r(x,y,std::min(side,a.cols-x),std::min(side,a.rows-y));
                if(integer)field.tile(y,x).encodeSquared(localSquared(r-roi.tl()),dictionary);
                else field.tile(y,x).encode(local(r-roi.tl()),dictionary);
            }
        }
        return field;
    }
};

struct View {
    const Field& field;cv::Rect roi;
    cv::Size size()const{return roi.size();}
    float operator()(int y,int x)const{return field(y+roi.y,x+roi.x);}
};

// A radius-2 structuring element can propagate through at most 2*steps
// pixels in each coordinate. The exact halo guarantees no artificial seam.
struct CoreScratch {
    cv::Mat1b wall;
    cv::Mat1w w16,grown16,d16,keep16;
    cv::Mat1f w32,grown32;
};

inline void coreTile(const Field& field,cv::Rect global,const cv::Mat1b& area,
                     cv::Rect tile,int steps,double ratio,const cv::Mat& kernel,
                     CoreScratch& scratch,cv::Mat1b output) {
    CV_Assert(output.size()==tile.size());
    // A tile with no traversable cells has an empty core.
    if(cv::countNonZero(area(tile))==0){output.setTo(0);return;}
    const int halo=steps*2;
    auto& wall=scratch.wall;
    auto& w16=scratch.w16;auto& grown16=scratch.grown16;auto& d16=scratch.d16;
    auto& w32=scratch.w32;auto& grown32=scratch.grown32;
    const int x0=std::max(0,tile.x-halo),y0=std::max(0,tile.y-halo);
    const int x1=std::min(area.cols,tile.br().x+halo),y1=std::min(area.rows,tile.br().y+halo);
    cv::Rect window(x0,y0,x1-x0,y1-y0);
    // The discarded rim contains only occupied cells, permanently clamped
    // to zero after dilation. Keep the original halo around all free cells.
    const cv::Rect bounds=cv::boundingRect(area(window));
    if(bounds.size()!=window.size()){
        const cv::Rect oldTile=tile;
        window=bounds+window.tl();
        tile&=window;
        output.setTo(0);
        if(tile.empty())return;
        output=output(tile-oldTile.tl());
    }
    cv::compare(area(window),0,wall,cv::CMP_EQ);
    const cv::Rect inner=tile-window.tl();
    if(field.materializeSquared(window+global.tl(),w16)){
        // Maxima are monotone under squaring, so integer dilation yields
        // exactly the same winning distance value. Decode only when
        // applying the original floating-point threshold.
        const bool hasWall=cv::countNonZero(wall)!=0;
        if(hasWall){
            // A 16-bit all-one/zero mask preserves the exact integer
            // distance maxima and enables SIMD AND instead of masked copies.
            wall.convertTo(scratch.keep16,CV_16U,-257.,65535.);
            cv::bitwise_and(w16,scratch.keep16,w16);
        }
        for(int i=0;i<steps;++i){
            cv::dilate(w16,grown16,kernel);
            if(hasWall)cv::bitwise_and(grown16,scratch.keep16,grown16);
            std::swap(w16,grown16);
        }
        CV_Assert(field.materializeSquared(tile+global.tl(),d16));
        const auto& lut=roots();
        for(int row=0;row<tile.height;++row){
            const auto* a=area.ptr<uchar>(tile.y+row)+tile.x;
            const auto* d=d16.ptr<uint16_t>(row);
            const auto* maxima=w16.ptr<uint16_t>(inner.y+row)+inner.x;
            auto* out=output.ptr<uchar>(row);
            for(int col=0;col<tile.width;++col)
                out[col]=(a[col]&&d[col]>4&&maxima[col]>0&&lut[d[col]]>ratio*lut[maxima[col]])?255:0;
        }
    }else{
        w32=field.materialize(window+global.tl());w32.setTo(0.f,wall);
        for(int i=0;i<steps;++i){
            cv::dilate(w32,grown32,kernel);grown32.setTo(0.f,wall);std::swap(w32,grown32);
        }
        cv::Mat1f orig=field.materialize(tile+global.tl());
        for(int row=0;row<tile.height;++row){
            const auto* a=area.ptr<uchar>(tile.y+row)+tile.x;
            const auto* d=orig.ptr<float>(row);
            const auto* maxima=w32.ptr<float>(inner.y+row)+inner.x;
            auto* out=output.ptr<uchar>(row);
            for(int col=0;col<tile.width;++col)
                out[col]=(a[col]&&d[col]>2.f&&maxima[col]>0.f&&d[col]>ratio*maxima[col])?255:0;
        }
    }
}

inline cv::Mat1b coreMask(const Field& field,cv::Rect global,const cv::Mat1b& area,
                         int steps,double ratio,int tileSide=1024){
    CV_Assert(area.size()==global.size()&&steps>0&&tileSide>0);
    cv::Mat1b core(area.size());
    const auto kernel=cv::getStructuringElement(cv::MORPH_ELLIPSE,{5,5});
    CoreScratch scratch;
    for(int y=0;y<area.rows;y+=tileSide)for(int x=0;x<area.cols;x+=tileSide){
        const cv::Rect tile(x,y,std::min(tileSide,area.cols-x),std::min(tileSide,area.rows-y));
        coreTile(field,global,area,tile,steps,ratio,kernel,scratch,core(tile));
    }
    return core;
}

// Bounded horizontal stripe, generated with the original full-map halo.
// Row consumers must advance sequentially and consume the pointer before
// requesting a row in the next stripe. Never keep the entire core mask.
class CoreRows {
public:
    CoreRows(const Field& field,cv::Rect global,const cv::Mat1b& area,
             int steps,double ratio,int tileSide=1024)
      : field_(field),global_(global),area_(area),steps_(steps),ratio_(ratio),
        side_(tileSide),kernel_(cv::getStructuringElement(cv::MORPH_ELLIPSE,{5,5})) {
        CV_Assert(area.size()==global.size()&&steps>0&&tileSide>0);
    }
    const uchar* row(int y) {
        CV_Assert(y>=0&&y<area_.rows);
        if(stripe_.empty()||y<top_||y>=top_+stripe_.rows){
            top_=(y/side_)*side_;
            const int height=std::min(side_,area_.rows-top_);
            stripe_.create(height,area_.cols);
            for(int x=0;x<area_.cols;x+=side_){
                const cv::Rect tile(x,top_,std::min(side_,area_.cols-x),height);
                coreTile(field_,global_,area_,tile,steps_,ratio_,kernel_,scratch_,
                         stripe_(cv::Rect(x,0,tile.width,height)));
            }
        }
        return stripe_.ptr<uchar>(y-top_);
    }
private:
    const Field& field_;
    cv::Rect global_;
    const cv::Mat1b& area_;
    int steps_;double ratio_;int side_,top_=-1;
    cv::Mat kernel_;
    CoreScratch scratch_;
    cv::Mat1b stripe_;
};
// A synthetic area (e.g. pixels owned by one zone) can be evaluated from
// a label source only for each halo window. This avoids a bounding-box-sized
// binary mask merely to decide whether a secondary split has enough cores.
template<class Fill>
class SourceCoreRows {
public:
    SourceCoreRows(const Field& field,cv::Rect global,Fill fill,
                   int steps,double ratio,int tileSide=1024)
      : field_(field),global_(global),fill_(std::move(fill)),steps_(steps),ratio_(ratio),
        side_(tileSide),kernel_(cv::getStructuringElement(cv::MORPH_ELLIPSE,{5,5})) {
        CV_Assert(global.width>0&&global.height>0&&steps>0&&tileSide>0);
    }
    const uchar* row(int y) {
        CV_Assert(y>=0&&y<global_.height);
        if(stripe_.empty()||y<top_||y>=top_+stripe_.rows){
            top_=(y/side_)*side_;
            const int height=std::min(side_,global_.height-top_);
            stripe_.create(height,global_.width);
            for(int x=0;x<global_.width;x+=side_){
                const cv::Rect tile(x,top_,std::min(side_,global_.width-x),height);
                const int halo=steps_*2;
                const int x0=std::max(0,tile.x-halo),y0=std::max(0,tile.y-halo);
                const int x1=std::min(global_.width,tile.br().x+halo);
                const int y1=std::min(global_.height,tile.br().y+halo);
                const cv::Rect window(x0,y0,x1-x0,y1-y0);
                fill_(window,local_);
                CV_Assert(local_.size()==window.size()&&local_.type()==CV_8UC1);
                coreTile(field_,cv::Rect(global_.tl()+window.tl(),window.size()),
                         local_,tile-window.tl(),steps_,ratio_,kernel_,scratch_,
                         stripe_(cv::Rect(x,0,tile.width,height)));
            }
        }
        return stripe_.ptr<uchar>(y-top_);
    }
private:
    const Field& field_;
    cv::Rect global_; Fill fill_;
    int steps_;double ratio_;int side_,top_=-1;
    cv::Mat kernel_;
    CoreScratch scratch_;
    cv::Mat1b stripe_,local_;
};

} // namespace compact_distance
