#include "closed_room_seed.hpp"
#include <stdexcept>
#include <iostream>

int main() {
    cv::Mat1b raw(18,20,uchar(0)), unknown(raw.size(),uchar(0));
    const cv::Rect roi(4,3,12,11);
    raw(roi).setTo(254);
    cv::Mat1b rank(roi.size(),uchar(1));
    auto require=[](bool p,const char* reason){if(!p)throw std::runtime_error(reason);};
    require(closed_room_seed::candidate(raw,unknown,rank,roi,0,0).has_value(),"observed rectangle dropped");
    require(!closed_room_seed::candidate(raw,unknown,rank,roi,0,8).has_value(),"bypasses configured clearance");
    rank(2,4)=0;
    require(!closed_room_seed::candidate(raw,unknown,rank,roi,0,0).has_value(),"nonuniform rank accepted");
    rank(2,4)=1;
    unknown(2,6)=255;
    require(!closed_room_seed::candidate(raw,unknown,rank,roi,0,0).has_value(),"unknown is not a wall");
    unknown(2,6)=0;
    raw(1,1)=254;
    require(!closed_room_seed::candidate(raw,unknown,rank,roi,0,0).has_value(),"separate measured free fragment accepted");
    raw(1,1)=0;
    require(!closed_room_seed::candidate(raw,unknown,rank,roi,1.0,0).has_value(),"interpolated boundary accepted");
    raw(11,3)=0; unknown(11,3)=255;
    require(!closed_room_seed::candidate(raw,unknown,rank,roi,0,0).has_value(),"expanding frontier accepted");
    std::cout << "Closed-room seed tests passed\n";
}
