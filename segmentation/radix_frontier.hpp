#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>
#include <opencv2/core.hpp>

namespace clearance_growth {

// Monotone radix frontier for ordinary dense maps. Offers can never exceed
// the last popped priority; 65 buckets cover a 64-bit exact priority. Each
// pending pixel has only one item, indexed by its existing negative label
// (or chunk-local slot). No raster-sized extra array is allocated.
// The 24-bit offset covers up to 2^24 cells. Larger/hybrid maps use the
// existing indexed heap. The rare non-strict floating-depth group retains
// exact canonical tie ordering via a local binary heap.
template<int StrictDepthExp=24,class Grid,class Distance,class Area>
inline void growRadix(Grid &labels, const Area &area,
                                const Distance &dist) {
    static_assert(StrictDepthExp>0 && StrictDepthExp<=24);
    static_assert(sizeof(float)==sizeof(uint32_t) && std::numeric_limits<float>::is_iec559);
    using Label = typename Grid::value_type;
    static_assert(std::is_same_v<Label, int> || std::is_same_v<Label, short>);
    constexpr bool narrow = std::is_same_v<Label, short>;
    const int rows = labels.rows(), cols = labels.cols();
    CV_Assert(area.size() == cv::Size(cols, rows) && dist.size() == cv::Size(cols, rows));
    CV_Assert(labels.total() <= (size_t(1)<<24));
    static const int dx[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    static const int dy[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    // Nonnegative binary32 clearances and path lengths have monotonic
    // unsigned representations. The rank is exact: clearance descending,
    // depth ascending. Label and index break ties, as in growOnGrid.
    struct Item {
        uint64_t priority=0;
        static uint32_t bits(float x) {
            // Canonicalize signed zero; valid clearance and path lengths are
            // nonnegative (or +infinity). Use exact IEEE binary32 ordering.
            uint32_t b=0; if(x!=0.f) std::memcpy(&b,&x,sizeof(b)); return b;
        }
        static float fromBits(uint32_t b) {
            float x; std::memcpy(&x,&b,sizeof(x)); return x;
        }
        static uint64_t rank(float capacity,float depth) {
            return (uint64_t(bits(capacity))<<32) | uint32_t(~bits(depth));
        }
        float capacity() const {return fromBits(uint32_t(priority>>32));}
        float depth() const {return fromBits(uint32_t(~priority));}
        int idx=0;
        // Narrow labels and chunk-local pending slot fit in one int32.
        // Keep the item size at 16 bytes while eliminating a label-grid
        // lookup on every heap move. Slot never affects priority ordering.
        int labelSlot=0;
        Item()=default;
        Item(float capacity,float depth,int idx,int label)
            :priority(rank(capacity,depth)),idx(idx),labelSlot(label) {}
        int label() const {
            if constexpr (narrow) return labelSlot & 0xffff;
            else return labelSlot;
        }
        int slot() const { return labelSlot >> 16; }
        void setSlot(int slot) { labelSlot = (labelSlot & 0xffff) | (slot << 16); }
        bool operator<(const Item &o) const {
            if (priority != o.priority) return priority < o.priority;
            if (label() != o.label()) return label() > o.label();
            return idx > o.idx;
        }
    };
    // Zero = unseen, positive = assigned. Wide labels retain a negative
    // encoded bucket/offset directly. Narrow labels retain a negative slot
    // into a small per-chunk index table, limited by the chunk's cell count.
    // Slots are reused as fronts advance; no separate raster-sized index.
    static_assert(sizeof(Item)==16, "Frontier entries must stay compact");
    constexpr int chunkShift = 14;
    constexpr int chunkSize = 1 << chunkShift;
    struct Chunk {
        std::vector<int> positions;
        int free = -1, used = 0;
        int allocate() {
            ++used;
            if (free >= 0) {
                int id = free;
                free = positions[id];
                return id;
            }
            CV_Assert(positions.size() < chunkSize);
            positions.push_back(-1);
            return int(positions.size()) - 1;
        }
        void release(int id) {
            positions[id] = free; free = id;
            if (--used == 0 && positions.capacity() > 256) {
                std::vector<int>().swap(positions);
                free = -1;
            }
        }
    };
    std::vector<Chunk> chunks;
    if constexpr (narrow) chunks.resize((labels.total() + chunkSize - 1) / chunkSize);
    constexpr uint32_t offsetMask=(1u<<24)-1;
    // All buckets share one contiguous reusable block pool. Draining a
    // bucket releases blocks as items are redistributed, so allocations do
    // not accumulate in independent vectors or fragment the process heap.
    struct BlockPool {
        using Block=std::array<Item,64>;
        std::vector<Block> blocks;
        int freeHead=-1;
        uint32_t take(){
            if(freeHead>=0){
                const uint32_t id=uint32_t(freeHead);
                freeHead=blocks[id][0].idx;
                return id;
            }
            blocks.emplace_back();return uint32_t(blocks.size()-1);
        }
        void release(uint32_t id){
            blocks[id][0].idx=freeHead;freeHead=int(id);
        }
    } pool;
    struct Bucket {
        BlockPool* pool=nullptr;
        // Most buckets have only a few blocks. Keep their IDs inline,
        // allocating an overflow list only for genuinely large buckets.
        std::array<uint32_t,16> inlineIds{};
        std::vector<uint32_t> overflow;
        size_t count=0;
        size_t numBlocks=0;
        size_t size()const{return count;}
        bool empty()const{return count==0;}
        uint32_t blockId(size_t n)const{return n<inlineIds.size()?inlineIds[n]:overflow[n-inlineIds.size()];}
        void addBlock(uint32_t id){
            if(numBlocks<inlineIds.size())inlineIds[numBlocks]=id;
            else overflow.push_back(id);
            ++numBlocks;
        }
        void removeBlock(){
            const auto id=blockId(--numBlocks);
            if(numBlocks>=inlineIds.size())overflow.pop_back();
            pool->release(id);
        }
        Item& operator[](size_t n){return pool->blocks[blockId(n/64)][n%64];}
        const Item& operator[](size_t n)const{return pool->blocks[blockId(n/64)][n%64];}
        Item& back(){return (*this)[count-1];}
        Item& front(){return (*this)[0];}
        void push_back(Item item){
            if(count%64==0)addBlock(pool->take());
            (*this)[count++]=item;
        }
        void pop_back(){
            --count;
            if(count%64==0)removeBlock();
        }
        void clear(){while(numBlocks)removeBlock();count=0;}
    };
    // Reserve capacity (not initialized elements) for a modest initial
    // frontier. A single allocation avoids repeated small pool growth.
    pool.blocks.reserve(std::min<size_t>((labels.total()+63)/64,128));
    std::array<Bucket,65> buckets;
    for(auto& b:buckets)b.pool=&pool;
    uint64_t last=std::numeric_limits<uint64_t>::max();
    size_t pending=0;
    uint64_t active=0;
    auto at=[&](int idx){return labels.get(idx);};
    auto setAt=[&](int idx,Label v){labels.set(idx,v);};
    auto bucketOf=[&](uint64_t rank){
        CV_DbgAssert(rank<=last);
        const uint64_t diff=last^rank;
        if(!diff)return 0;
#if defined(__GNUC__) || defined(__clang__)
        return 64-__builtin_clzll(diff);
#else
        int bit=0;for(uint64_t x=diff;x;x>>=1)++bit;return bit;
#endif
    };
    auto handle=[&](int bucket,size_t offset){
        CV_DbgAssert(offset<=offsetMask);
        return int((uint32_t(bucket)<<24)|uint32_t(offset));
    };
    auto setHandle=[&](int b,size_t offset){
        const auto& item=buckets[b][offset];
        const int h=handle(b,offset);
        if constexpr(narrow) chunks[item.idx>>chunkShift].positions[item.slot()]=h;
        else setAt(item.idx,-h-1);
    };
    auto readHandle=[&](int idx,int existing){
        if constexpr(narrow) return chunks[idx>>chunkShift].positions[-existing-1];
        else return -existing-1;
    };
    // Only non-strict exact-key peers use a heap. The last key is monotone; all other
    // buckets are unsorted. A pending update removes the old item in O(1).
    auto siftUp0=[&](size_t pos){
        auto& q=buckets[0];Item item=q[pos];
        while(pos>0){
            const size_t p=(pos-1)/2;
            if(!(q[p]<item))break;
            q[pos]=q[p];setHandle(0,pos);pos=p;
        }
        q[pos]=item;setHandle(0,pos);
    };
    auto strictGroup=[&](){return Item::fromBits(uint32_t(~last))<float(1u<<StrictDepthExp);};
    auto add=[&](Item item){
        const int b=bucketOf(item.priority);
        auto& q=buckets[b];
        q.push_back(item);
        if(b)active|=(uint64_t(1)<<(b-1));
        if(b==0&&!strictGroup())siftUp0(q.size()-1);
        else setHandle(b,q.size()-1);
    };
    auto offer=[&](Item item,int existing,int h){
        if(existing==0){
            if constexpr(narrow){
                int slot=chunks[item.idx>>chunkShift].allocate();
                setAt(item.idx,static_cast<Label>(-slot-1));
                item.setSlot(slot);
            }
            add(item);++pending;return;
        }
        const int b=uint32_t(h)>>24;
        const size_t o=uint32_t(h)&offsetMask;
        auto& q=buckets[b];if(!(q[o]<item))return;
        if constexpr(narrow)item.setSlot(-existing-1);
        if(b==0){q[o]=item;if(!strictGroup())siftUp0(o);return;} // key cannot exceed last
        if(o+1!=q.size()){q[o]=q.back();setHandle(b,o);}
        q.pop_back();if(q.empty())active&=~(uint64_t(1)<<(b-1));add(item);
    };
    auto advance=[&](){
        if(!buckets[0].empty())return;
        CV_Assert(active!=0);
#if defined(__GNUC__) || defined(__clang__)
        int b=1+__builtin_ctzll(active);
#else
        int b=1;for(uint64_t x=active;!(x&1);x>>=1)++b;
#endif
        active&=~(uint64_t(1)<<(b-1));
        auto& q=buckets[b];
        last=0;for(size_t i=0;i<q.size();++i)last=std::max(last,q[i].priority);
        // Redistribution always moves items to smaller buckets. Preserve
        // handle validity; return source blocks to the pool as we drain.
        while(!q.empty()){Item item=q.back();q.pop_back();add(item);}
    };
    auto pop=[&](){
        advance();auto& q=buckets[0];
        const Item result=q.front(), tail=q.back();q.pop_back();
        if(!q.empty()){
            size_t pos=0,child=1;
            while(child<q.size()){
                size_t best=child;
                if(child+1<q.size()&&q[child]<q[child+1])++best;
                if(!(tail<q[best]))break;
                q[pos]=q[best];setHandle(0,pos);pos=best;child=pos*2+1;
            }
            q[pos]=tail;setHandle(0,pos);
        }
        if constexpr(narrow) chunks[result.idx>>chunkShift].release(result.slot());
        setAt(result.idx,static_cast<Label>(result.label()));
        --pending;return result;
    };
    auto enqueue=[&](int y,int x,int label,float capacity,float depth,auto seed){
        bool needCapacity=decltype(seed)::value;
        for(int k=0;k<8;++k){
            const int ny=y+dy[k],nx=x+dx[k];
            if(ny<0||nx<0||ny>=rows||nx>=cols)continue;
            const int idx=ny*cols+nx,existing=at(idx);
            if(existing>0||(existing==0&&!area(ny,nx)))continue;
            if constexpr(decltype(seed)::value){
                if(needCapacity){capacity=dist(y,x);needCapacity=false;}
            }
            const float step=k<4?1.f:1.41421356237f;
            float nextCapacity;
            int h=0;
            if(existing<0){
                h=readHandle(idx,existing);
                const float prior=buckets[uint32_t(h)>>24][uint32_t(h)&offsetMask].capacity();
                if(prior>capacity)continue;
                nextCapacity=prior==capacity?capacity:std::min(capacity,dist(ny,nx));
            }else nextCapacity=std::min(capacity,dist(ny,nx));
            const float nextDepth=(nextCapacity<capacity?0.f:depth)+step;
            offer({nextCapacity,nextDepth,idx,label},existing,h);
        }
    };
    labels.forSeeds([&](int y,int x,Label label){
        if(area(y,x))enqueue(y,x,label,0.f,0.f,std::true_type{});
    });
    while(pending){
        advance();
        if(!strictGroup()){
            const auto item=pop();const int y=item.idx/cols,x=item.idx%cols;
            enqueue(y,x,item.label(),item.capacity(),item.depth(),std::false_type{});
            continue;
        }
        // Equal-capacity/equal-depth parents cannot improve one another:
        // a child either reduces clearance or strictly increases depth.
        // Finalize the whole group before emitting competing offers.
        auto& q=buckets[0];
        const size_t count=q.size();
        for(size_t i=0;i<q.size();++i){
            const auto item=q[i];
            if constexpr(narrow) chunks[item.idx>>chunkShift].release(item.slot());
            setAt(item.idx,static_cast<Label>(item.label()));
        }
        pending-=count;
        for(size_t i=0;i<q.size();++i){
            const auto item=q[i];
            const int y=item.idx/cols,x=item.idx%cols;
            enqueue(y,x,item.label(),item.capacity(),item.depth(),std::false_type{});
        }
        CV_DbgAssert(q.size()==count);
        q.clear();
    }
}

} // namespace clearance_growth
