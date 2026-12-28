#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <vector>
#include <variant>
#include <opencv2/core.hpp>

namespace clearance_growth {
inline bool useGroupedQueue(size_t cells){
    // Preserve the existing indexed heap on smaller rasters, where group
    // metadata is not amortized. Explicit override is for controlled tests
    // and deployments that have measured their own geometry.
    constexpr size_t groupedThreshold=128U*1024U*1024U;
    bool grouped=cells>=groupedThreshold;
    if(const char* mode=std::getenv("MAPANNOTATOR_GROUPED_QUEUE")){
        if(mode[0]=='0'&&mode[1]=='\0')grouped=false;
        if(mode[0]=='1'&&mode[1]=='\0')grouped=true;
    }
    return grouped;
}

// Exact grouped queue for the 16-bit hybrid store. Store the
// priority pair once per bucket, rather than once per pixel. Keep a distinct
// full offer comparator. Strict priority layers can be finalized as a group.
template<unsigned OffsetBits=22,unsigned StrictDepthExp=24,class Grid,class Distance,class Area>
void growGroupedHybrid(Grid& labels,const Area& area,const Distance& dist){
    static_assert(Grid::is_hybrid);
    // Free links are 14-bit chunk-local positions. Keep the compact handle
    // offset wide enough to represent every free link during promotion.
    static_assert(OffsetBits>=14&&OffsetBits<=22&&StrictDepthExp>0&&StrictDepthExp<=24);
    const int rows=labels.rows(),cols=labels.cols();
    CV_Assert(area.size()==cv::Size(cols,rows)&&dist.size()==area.size());
    CV_Assert(labels.total()<=size_t(std::numeric_limits<int>::max()));
    struct Key{float cap,depth;};
    struct Better {
        bool operator()(const Key& a,const Key& b)const{
            return a.cap!=b.cap?a.cap>b.cap:a.depth<b.depth;
        }
    };
    auto equivalent=[](Key a,Key b){return a.cap==b.cap&&a.depth==b.depth;};
    struct Node{
        int idx;
        uint32_t labelSlot;
        int label()const{return int(labelSlot&65535);}
        int slot()const{return int(labelSlot>>16);}
    };
    constexpr float strictDepth=float(uint32_t(1)<<StrictDepthExp);
    auto nodeBetter=[](const Node&a,const Node&b){
        return a.label()!=b.label()?a.label()<b.label():a.idx<b.idx;
    };
    struct Bucket{
        Key key;std::deque<Node> items;
        explicit Bucket(Key k):key(k){}
    };
    constexpr int shift=14,chunkSize=1<<shift;
    struct Chunk{
        enum : uint32_t {offsetMask=(1U<<OffsetBits)-1,groupLimit=(1U<<(32-OffsetBits))};
        std::variant<std::vector<uint32_t>,std::vector<uint64_t>> pos;
        uint32_t free=UINT32_MAX;
        int used=0;
        int allocate(){
            ++used;
            if(free!=UINT32_MAX){
                unsigned n=free;
                std::visit([&](const auto& v){free=uint32_t(v[n]);},pos);
                return int(n);
            }
            return std::visit([](auto& v){CV_Assert(v.size()<chunkSize);v.push_back(0);return int(v.size()-1);},pos);
        }
        uint64_t get(int i)const{
            if(auto v=std::get_if<std::vector<uint32_t>>(&pos)){
                const uint32_t k=(*v)[i];
                return (uint64_t(k>>OffsetBits)<<32)|(k&offsetMask);
            }
            return std::get<std::vector<uint64_t>>(pos)[i];
        }
        void set(int i,uint32_t group,uint32_t offset){
            if(auto v=std::get_if<std::vector<uint32_t>>(&pos)){
                if(group<groupLimit&&offset<=offsetMask&&!(group==groupLimit-1&&offset==offsetMask)){
                    (*v)[i]=(group<<OffsetBits)|offset;return;
                }
                // Exact overflow fallback per chunk. Free links are small
                // integers; all-ones is reserved for the free sentinel.
                std::vector<uint64_t> wide;wide.reserve(v->capacity());
                for(uint32_t k:*v)
                    wide.push_back(k==UINT32_MAX?UINT64_MAX:(uint64_t(k>>OffsetBits)<<32)|(k&offsetMask));
                pos=std::move(wide);
            }
            std::get<std::vector<uint64_t>>(pos)[i]=(uint64_t(group)<<32)|offset;
        }
        void release(int i){
            std::visit([&](auto& v){v[i]=free;},pos);free=uint32_t(i);
            if(--used==0&&std::visit([](const auto& v){return v.capacity()>256;},pos)){
                pos=std::vector<uint32_t>();free=UINT32_MAX;
            }
        }
    };
    std::vector<Chunk> chunks((labels.total()+chunkSize-1)/chunkSize);
    std::map<Key,uint32_t,Better> order;
    std::vector<std::unique_ptr<Bucket>> buckets;
    std::vector<uint32_t> recycled;
    auto locate=[&](const Node& n,uint32_t group,uint32_t offset){
        chunks[n.idx>>shift].set(n.slot(),group,offset);
    };
    // Exceptional depth plateaus retain the original full queue order.
    // A local indexed binary heap keeps inserts/removals logarithmic.
    auto fixHeap=[&](uint32_t id,uint32_t pos){
        auto& items=buckets[id]->items;
        const Node item=items[pos];
        if(pos&&nodeBetter(item,items[(pos-1)/2])){
            while(pos){
                uint32_t parent=(pos-1)/2;
                if(!nodeBetter(item,items[parent]))break;
                items[pos]=items[parent];locate(items[pos],id,pos);pos=parent;
            }
        }else{
            while(size_t(pos)*2+1<items.size()){
                uint32_t child=pos*2+1;
                if(size_t(child)+1<items.size()&&nodeBetter(items[child+1],items[child]))++child;
                if(!nodeBetter(items[child],item))break;
                items[pos]=items[child];locate(items[pos],id,pos);pos=child;
            }
        }
        items[pos]=item;locate(item,id,pos);
    };
    auto acquire=[&](Key key)->uint32_t{
        auto it=order.find(key);
        if(it!=order.end())return it->second;
        uint32_t id;
        if(recycled.empty()){
            CV_Assert(buckets.size()<UINT32_MAX);
            id=uint32_t(buckets.size());buckets.emplace_back();
        }else{id=recycled.back();recycled.pop_back();}
        buckets[id]=std::make_unique<Bucket>(key);
        order.emplace(key,id);return id;
    };
    auto dropBucket=[&](uint32_t id){
        order.erase(buckets[id]->key);buckets[id].reset();recycled.push_back(id);
    };
    auto remove=[&](uint32_t id,uint32_t offset){
        auto& items=buckets[id]->items;
        const auto last=uint32_t(items.size()-1);
        if(offset!=last){items[offset]=items[last];locate(items[offset],id,offset);}
        items.pop_back();
        if(items.empty())dropBucket(id);
        else if(offset<items.size()&&buckets[id]->key.depth>=strictDepth)fixHeap(id,offset);
    };
    auto offer=[&](Key key,int idx,int label){
        int existing=labels.get(idx);
        if(existing>0)return;
        int slot;
        if(existing==0){
            slot=chunks[idx>>shift].allocate();
            labels.set(idx,short(-slot-1));
        }else{
            slot=-existing-1;
            const uint64_t handle=chunks[idx>>shift].get(slot);
            const uint32_t id=uint32_t(handle>>32),offset=uint32_t(handle);
            auto& old=*buckets[id];
            auto& node=old.items[offset];
            if(!Better{}(key,old.key)){
                // If the key is equal, the smaller label wins at this pixel.
                if(equivalent(key,old.key)&&label<node.label()){
                    node.labelSlot=uint32_t(label)|(uint32_t(slot)<<16);
                    if(key.depth>=strictDepth)fixHeap(id,offset);
                }
                return;
            }
            remove(id,offset);
        }
        const uint32_t id=acquire(key);
        auto& items=buckets[id]->items;
        CV_Assert(items.size()<UINT32_MAX);
        Node n{idx,uint32_t(label)|(uint32_t(slot)<<16)};
        const uint32_t offset=uint32_t(items.size());items.push_back(n);
        locate(n,id,offset);
        if(key.depth>=strictDepth)fixHeap(id,offset);
    };
    static constexpr int dx[8]={1,-1,0,0,1,1,-1,-1},dy[8]={0,0,1,-1,1,-1,1,-1};
    auto expand=[&](int y,int x,int label,Key key){
        for(int k=0;k<8;++k){
            int ny=y+dy[k],nx=x+dx[k];
            if(ny<0||nx<0||ny>=rows||nx>=cols||!area(ny,nx)||labels.finalized(ny*cols+nx))continue;
            float cap=std::min(key.cap,dist(ny,nx));
            float depth=(cap<key.cap?0.f:key.depth)+(k<4?1.f:1.41421356237f);
            offer({cap,depth},ny*cols+nx,label);
        }
    };
    labels.forSeeds([&](int y,int x,short label){if(area(y,x))expand(y,x,label,{dist(y,x),0.f});});
    auto assign=[&](const Node& n){
        chunks[n.idx>>shift].release(n.slot());
        labels.set(n.idx,short(n.label()));
    };
    while(!order.empty()){
        const uint32_t id=order.begin()->second;
        const Key key=buckets[id]->key;
        if(key.depth>=strictDepth){
            // Very long float plateaus may have equal-depth descendants.
            // Their local heap preserves the complete original tie order.
            const Node n=buckets[id]->items.front();
            remove(id,0);assign(n);
            expand(n.idx/cols,n.idx%cols,n.label(),key);
            continue;
        }
        // No descendant can have this same key. Finalize the entire bucket
        // and reuse the group ID before generating new offers.
        auto active=std::move(buckets[id]);
        order.erase(order.begin());recycled.push_back(id);
        for(const auto& n:active->items)assign(n);
        // Spatially coherent canonical label/index order preserves cache
        // locality and the original deterministic proposal commit order.
        if(!std::is_sorted(active->items.begin(),active->items.end(),nodeBetter))
            std::sort(active->items.begin(),active->items.end(),nodeBetter);
        // Release consumed blocks as later-priority buckets grow.
        while(!active->items.empty()){
            const Node n=active->items.front();active->items.pop_front();
            expand(n.idx/cols,n.idx%cols,n.label(),key);
        }
    }
}
}
