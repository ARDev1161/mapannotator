#include "segmentation/room_wall_support.hpp"

#include <cassert>
#include <cmath>
#include <limits>

int main() {
    using room_wall_support::Ray;
    cv::Mat1b occupied(64,64,uchar(0));
    occupied.col(0).setTo(255);
    occupied(cv::Rect(0,30,20,1)).setTo(255);
    occupied(cv::Rect(30,30,10,1)).setTo(255);
    const auto connected=room_wall_support::exteriorConnected(occupied);
    assert(connected(30,19));
    assert(!connected(30,30));
    assert(!connected(31,19));

    cv::Mat1b shaped(64,64,uchar(0));
    cv::line(shaped,{4,4},{25,25},255,1);
    shaped(cv::Rect(40,40,16,16)).setTo(255);
    auto thin=room_wall_support::wallShaped(shaped,20);
    assert(thin(9,9) && !thin(45,45));
    assert(!room_wall_support::wallShaped(shaped,40)(9,9));

    // A broad detached partition bank isn't a slender stripe or a small desk.
    cv::Mat1b bank(180,180,uchar(0));
    cv::line(bank,{5,30},{105,30},255,1);
    for(int x=5;x<=105;x+=20)
        cv::line(bank,{x,5},{x,55},255,1);
    assert(!room_wall_support::wallShaped(bank,20)(30,50));
    assert(room_wall_support::wallShaped(bank,20,true)(30,50));
    assert(!room_wall_support::wallShaped(shaped,20,true)(45,45));

    const Ray fragment{{30.f,30.f},{-1.f,0.f},false};
    const Ray wall{{19.f,30.f},{1.f,0.f},true};
    const Ray furniture{{19.f,30.f},{1.f,0.f},false};
    const Ray across{{20.f,34.f},{1.f,0.f},true};
    const Ray away{{19.f,30.f},{-1.f,0.f},true};
    const Ray perpendicular{{19.f,30.f},{0.f,-1.f},true};
    assert(room_wall_support::pairReach(fragment,{wall},30)==11.f);
    for (const auto &bad : {furniture,across,away,perpendicular})
        assert(!room_wall_support::pairReach(fragment,{bad},30));
    assert(!room_wall_support::pairReach(fragment,{wall},10));
    // A short fragment can close a room against an already segmented mask.
    // The origin's original wall and unrelated walls are not prior-room evidence.
    cv::Mat1b prior(64,64,uchar(0));
    prior(cv::Rect(30,30,5,1)).setTo(255);
    auto claimed=prior.clone();
    claimed.col(38).setTo(255);
    const Ray outgoing{{34.f,30.f},{1.f,0.f},false};
    assert(room_wall_support::priorRoomReach(outgoing,prior,claimed,50,20,100)==4.f);
    assert(!room_wall_support::priorRoomReach(outgoing,prior,prior,50,20,100));
    assert(!room_wall_support::priorRoomReach(outgoing,prior,claimed,39,20,100));
    assert(!room_wall_support::priorRoomReach(outgoing,prior,claimed,50,20,3));
    auto unrelated=prior.clone();
    unrelated.col(36).setTo(255);
    assert(!room_wall_support::priorRoomReach(outgoing,unrelated,claimed,50,20,100));
    const Ray adjacent{{38.f,30.f},{1.f,0.f},false};
    prior.col(38).setTo(255);
    claimed.col(39).setTo(255);
    assert(!room_wall_support::priorRoomReach(adjacent,prior,claimed,50,20,100));
}
