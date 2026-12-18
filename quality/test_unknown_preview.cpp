#include "unknown_preview.hpp"
#include <iostream>
#include <stdexcept>

static void require(bool ok, const char* reason)
{
    if (!ok) throw std::runtime_error(reason);
}

int main()
{
    const cv::Vec3b gray(205,205,205), colored(20,80,170);
    cv::Mat1b source(10,12,uchar(254));
    source(3,4)=205;
    source(3,5)=0;
    source(3,6)=211;
    auto mask=unknown_preview::pgmMask(source);
    cv::Mat3b canvas(5,6,colored);
    unknown_preview::restore(canvas,mask,0.0,{2,2,6,5});
    require(canvas(1,2)==gray,"unknown hole was colored");
    require(canvas(1,3)==colored && canvas(1,4)==colored,"wall or furniture was changed");
    require(cv::countNonZero(canvas.reshape(1) != cv::Mat3b(5,6,colored).reshape(1))==3,"known mask changed");

    cv::Mat1b square(10,10,uchar(0));
    square(5,6)=255; // pixel (6,5) rotates to (5,4)
    cv::Mat3b rotated(10,10,colored);
    unknown_preview::restore(rotated,square,90.0,{0,0,10,10});
    require(rotated(4,5)==gray && rotated(5,6)==colored,"unknown mask did not rotate");
    require(rotated(0,0)==gray,"outside acquired frame should remain unknown");

    square(5,6)=0; // expansion provides data at this cell in the next snapshot
    cv::Mat3b expanded(10,10,colored);
    unknown_preview::restore(expanded,square,90.0,{0,0,10,10});
    require(expanded(4,5)==colored,"previously unknown cell cannot be painted after coverage");
    std::cout << "Unknown preview tests passed\n";
}
