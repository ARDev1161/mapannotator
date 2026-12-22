#include "map_geometry.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

static void near(cv::Point2d a, cv::Point2d b)
{
    if (cv::norm(a-b) > 1e-9) throw std::runtime_error("world mismatch");
}

int main()
{
    const MapInfo src{0.07,11.3,-6.4,0.71,80,120};
    const cv::Rect roi(13,7,77,61);
    const cv::Point2d center(src.width*.5,src.height*.5);
    for(double degrees : {0.0,90.0,-90.0,17.0,-32.0}) {
        const auto aligned = map_geometry::alignedCrop(src,degrees,roi);
        if (aligned.width!=roi.width || aligned.height!=roi.height)
            throw std::runtime_error("dimensions mismatch");
        const double a = degrees * CV_PI / 180.0;
        for (cv::Point2d p : std::initializer_list<cv::Point2d>{ {0.0,0.0},{76.0,60.0},{26.25,34.5},{-.5,60.5} }) {
            const double dx = p.x + roi.x - center.x;
            const double dy = p.y + roi.y - center.y;
            const cv::Point2d raw(center.x+std::cos(a)*dx-std::sin(a)*dy,
                                  center.y+std::sin(a)*dx+std::cos(a)*dy);
            near(pixelToWorld(p,aligned),pixelToWorld(raw,src));
            near(worldToPixel(pixelToWorld(raw,src),aligned),p);
        }
    }
    const auto identity=map_geometry::alignedCrop(src,0.0,{0,0,120,80});
    near({src.originX,src.originY},{identity.originX,identity.originY});
    std::cout << "Aligned/cropped map coordinates passed\n";
}
