#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <memory>
#include <stdexcept>
#include <vector>
#include <opencv2/core.hpp>
#include <type_traits>

// Exact working-grid representation. Logical linear address space is split
// into 128-cell blocks; an untouched block occupies only its index entry.
// Uniform/low-fragment blocks are encoded by (exclusive end, signed label).
// Highly fragmented blocks temporarily use dense shorts (not full-map dense).
template<class Area> class HybridLabelGridFor {
public:
    using value_type = short;
    static constexpr bool is_hybrid=true;
    static constexpr int blockShift=7, blockSize=1<<blockShift;
    explicit HybridLabelGridFor(const Area& area)
        : rows_(area.rows),cols_(area.cols),count_(area.total()),area_(&area),
          index_((count_+blockSize-1)/blockSize,0),final_((count_+63)/64,0) {
    }
    cv::Size size() const { return {cols_, rows_}; }
    int rows() const { return rows_; }
    int cols() const { return cols_; }
    size_t total() const { return count_; }
    short get(int i) const {
        uint32_t id=index_[unsigned(i)>>blockShift];
        return id ? blocks_[id-1].get(i&(blockSize-1)) : 0;
    }
    bool finalized(int i) const {
        CV_DbgAssert(growing_);
        return (final_[unsigned(i)>>6]>>(i&63))&1;
    }
    void set(int i,short v) {
        auto& id=index_[unsigned(i)>>blockShift];
        if(!id&&!v)return;
        auto& b=ensure(i);
        if(v<0 && !b.dense)b.promote();
        b.set(i&(blockSize-1),v);
        if(growing_ && v>0) {
            auto& word=final_[unsigned(i)>>6];const uint64_t bit=uint64_t(1)<<(i&63);
            if(!(word&bit)){
                word|=bit;
                if(++b.assigned==b.expected && b.dense)b.compress();
            }
        }
    }
    void fill(int i,int len,short v) {
        while(len>0) {
            const int off=i&(blockSize-1),n=std::min(len,blockSize-off);
            auto& id=index_[unsigned(i)>>blockShift];
            if(id||v){
                auto& b=ensure(i);
                if(off==0&&n==blockSize)b.uniform(v);
                else if(b.dense)std::fill(b.dense.get()+off,b.dense.get()+off+n,v);
                else for(int k=off;k<off+n;++k)b.set(k,v);
                if(growing_&&v>0){
                    // Seed runs are disjoint. Set final bits by words rather
                    // than performing a full block lookup for every pixel.
                    int k=i,stop=i+n;
                    while(k<stop){
                        const int shift=k&63,count=std::min(stop-k,64-shift);
                        const uint64_t m=(count==64?~uint64_t(0):((uint64_t(1)<<count)-1))<<shift;
                        auto& word=final_[unsigned(k)>>6];
                        b.assigned+=__builtin_popcountll(m&~word);word|=m;k+=count;
                    }
                    if(b.assigned==b.expected&&b.dense)b.compress();
                }
            }
            i+=n;len-=n;
        }
    }
    template<class Fn>void forSeeds(Fn fn)const{
        struct SeedRun{int a,b;short l;};
        std::vector<SeedRun> runs;
        for(int y=0;y<rows_;++y){
            runs.clear();
            // Copy only the current row's immutable positive seeds; fn can
            // insert pending cells into this or adjacent rows.
            forRowRuns(y,0,cols_,[&](int a,int b,short l){if(l>0)runs.push_back({a,b,l});});
            for(const auto&r:runs)for(int x=r.a;x<r.b;++x)fn(y,x,r.l);
        }
    }
    void finishGrowth() {
        growing_=false;
        std::vector<uint64_t>().swap(final_);
        area_=nullptr;
        for(auto& b:blocks_)if(b.dense)b.compress();
    }
    template<class Fn> void forRowRuns(int row,int from,int to,Fn fn)const {
        int i=row*cols_+from,limit=row*cols_+to;
        bool have=false;int begin=from,end=from;short value=0;
        auto emit=[&](int a,int b,short v){
            a-=row*cols_;b-=row*cols_;
            if(have&&value==v&&end==a){end=b;return;}
            if(have)fn(begin,end,value);
            have=true;begin=a;end=b;value=v;
        };
        while(i<limit){
            int off=i&(blockSize-1),n=std::min(limit-i,blockSize-off),base=i-off;
            auto id=index_[unsigned(i)>>blockShift];
            if(!id)emit(i,i+n,0);
            else {
                auto& b=blocks_[id-1];
                if(b.dense){
                    for(int x=off;x<off+n;){int a=x;short v=b.dense[x++];while(x<off+n&&b.dense[x]==v)++x;emit(base+a,base+x,v);}
                }else if(b.runs.empty())emit(i,i+n,b.value);
                else{
                    int x=0;
                    for(const auto&r:b.runs){
                        const int a=std::max(x,off),z=std::min<int>(r.end,off+n);
                        if(a<z)emit(base+a,base+z,r.label);
                        x=r.end;if(x>=off+n)break;
                    }
                }
            }
            i+=n;
        }
        if(have)fn(begin,end,value);
    }
    size_t bytes() const {
        size_t n=index_.capacity()*sizeof(uint32_t)+final_.capacity()*sizeof(uint64_t)+blocks_.capacity()*sizeof(Block);
        for(auto &b:blocks_)n+=b.runs.capacity()*sizeof(Run)+(b.dense?blockSize*sizeof(short):0);
        return n;
    }
    size_t blocks() const {return blocks_.size();}
    size_t denseBlocks() const {size_t n=0;for(auto &b:blocks_)n+=bool(b.dense);return n;}
private:
    struct Run {uint8_t end; short label;};
    struct Block {
        short value=0; uint16_t expected=0,assigned=0;
        std::vector<Run> runs;
        std::unique_ptr<short[]> dense;
        void uniform(short v) {
            value=v;std::vector<Run>().swap(runs);dense.reset();
        }
        int find(int pos) const {
            int k=0;
            if(runs.size()<8) {while(pos>=runs[k].end)++k;}
            else k=std::lower_bound(runs.begin(),runs.end(),pos+1,[](const Run&r,int x){return r.end<x;})-runs.begin();
            return k;
        }
        short get(int pos) const {
            if(dense)return dense[pos];
            if(runs.empty())return value;
            return runs[find(pos)].label;
        }
        void promote() {
            dense=std::make_unique<short[]>(blockSize);
            if(runs.empty())std::fill(dense.get(),dense.get()+blockSize,value);
            else{int x=0;for(const auto&r:runs){std::fill(dense.get()+x,dense.get()+r.end,r.label);x=r.end;}}
            std::vector<Run>().swap(runs);
        }
        void compress() {
            Run compressed[32];int n=0;
            for(int x=0;x<blockSize;){
                short v=dense[x++];while(x<blockSize&&dense[x]==v)++x;
                if(n==32)return;
                compressed[n++]={uint8_t(x),v};
            }
            if(n==1){value=compressed[0].label;dense.reset();return;}
            runs.assign(compressed,compressed+n);
            dense.reset();
        }
        void set(int pos,short v) {
            if(dense){dense[pos]=v;return;}
            if(runs.empty()){
                if(v==value)return;
                if(pos)runs.push_back({uint8_t(pos),value});
                runs.push_back({uint8_t(pos+1),v});
                if(pos+1<blockSize)runs.push_back({uint8_t(blockSize),value});
                return;
            }
            int k=find(pos);
            const Run old=runs[k];
            if(old.label==v)return;
            int begin=k?runs[k-1].end:0;
            // Fast common cases: extension of neighboring run at either end.
            if(pos==begin && k>0 && runs[k-1].label==v) {
                if(pos+1==old.end) {
                    runs[k-1].end=old.end;runs.erase(runs.begin()+k);
                    if(k<int(runs.size()) && runs[k].label==v) {
                        runs[k-1].end=runs[k].end;runs.erase(runs.begin()+k);
                    }
                } else runs[k-1].end=uint8_t(pos+1);
            } else if(pos+1==old.end && k+1<int(runs.size()) && runs[k+1].label==v) {
                if(pos==begin){runs.erase(runs.begin()+k);} else runs[k].end=uint8_t(pos);
            } else if(pos==begin && pos+1==old.end) {
                runs[k].label=v;
            } else if(pos==begin) {
                runs.insert(runs.begin()+k,{uint8_t(pos+1),v});
            } else if(pos+1==old.end) {
                runs[k].end=uint8_t(pos);
                runs.insert(runs.begin()+k+1,{old.end,v});
            } else {
                runs[k].end=uint8_t(pos);
                const Run replacement[]={{uint8_t(pos+1),v},old};
                runs.insert(runs.begin()+k+1,std::begin(replacement),std::end(replacement));
            }
            if(runs.size()==1){uniform(runs.front().label);return;}
            // 32 runs already cost at least half of a dense block, and
            // random updates are more expensive. Retain exact values.
            if(runs.size()>32){
                promote();
            }
        }
    };
    Block& ensure(int i) {
        auto& id=index_[unsigned(i)>>blockShift];
        if(!id){
            blocks_.emplace_back();id=uint32_t(blocks_.size());
            auto& b=blocks_.back();
            if(growing_){
                int start=i&~(blockSize-1),stop=std::min<int>(start+blockSize,count_);
                if constexpr(std::is_same_v<Area,cv::Mat1b>){
                    if(area_->isContinuous()){
                        const auto*p=area_->template ptr<uchar>();
                        for(int k=start;k<stop;++k)b.expected+=p[k]!=0;
                    }else for(int k=start;k<stop;++k)b.expected+=(*area_)(k/cols_,k%cols_)!=0;
                }else b.expected=area_->countRange(start,stop-start);
            }
        }
        return blocks_[id-1];
    }
    int rows_,cols_;size_t count_;const Area* area_;bool growing_=true;
    std::vector<uint32_t> index_;std::vector<uint64_t> final_;
    std::vector<Block> blocks_;
};

using HybridLabelGrid=HybridLabelGridFor<cv::Mat1b>;
