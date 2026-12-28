#include "../segmentation/zone_runs.hpp"
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <random>

int main() {
    cv::setNumThreads(1);
    std::mt19937 rng(442);
    for (int i = 0; i < 600; ++i) {
        const int rows = 4 + rng()%60, cols = 4 + rng()%60;
        cv::Mat1b backing(rows+2, cols+2, uchar(0));
        cv::Mat1b m = backing(cv::Rect(1,1,cols,rows));
        const int x = rng()%cols, y = rng()%rows;
        const int w = 1+rng()%(cols-x), h = 1+rng()%(rows-y);
        const unsigned density = rng()%101;
        for (int yy=y; yy<y+h; ++yy)
            for (int xx=x; xx<x+w; ++xx)
                m(yy,xx) = rng()%100 < density ? 255 : 0;
        ZoneMask z(17, m);
        CV_Assert(z.size() == m.size());
        CV_Assert(z.area() == cv::countNonZero(m));
        CV_Assert(z.bounds() == cv::boundingRect(m));
        const cv::Moments moments = cv::moments(m, true);
        CV_Assert(z.sumX() == std::llround(moments.m10));
        CV_Assert(z.sumY() == std::llround(moments.m01));
        const cv::Rect full(0,0,cols,rows);
        CV_Assert(cv::norm(z.raster(full), m, cv::NORM_INF) == 0);
        cv::Mat1i painted(m.size(),0);
        z.paint(painted, z.label);
        CV_Assert(cv::norm(cv::Mat1b(painted == 17), m, cv::NORM_INF) == 0);
        for(int yy=0;yy<rows;yy++)
            for(int xx=0;xx<cols;xx++)
                CV_Assert(z.contains({xx,yy}) == (m(yy,xx) != 0));
        if (!z.bounds().empty()) {
            auto crop = z.raster(z.bounds());
            CV_Assert(cv::norm(crop, m(z.bounds()), cv::NORM_INF) == 0);
            // ROS external contours must preserve order, points and offsets for every chain mode.
            for (int method : {cv::CHAIN_APPROX_NONE, cv::CHAIN_APPROX_SIMPLE, cv::CHAIN_APPROX_TC89_L1, cv::CHAIN_APPROX_TC89_KCOS}) {
                std::vector<std::vector<cv::Point>> a,b;
                cv::findContours(m.clone(), a, cv::RETR_EXTERNAL, method);
                cv::findContours(crop, b, cv::RETR_EXTERNAL, method, z.bounds().tl());
                CV_Assert(a == b);
            }
        }
    }
    // Coalescing adjacent runs preserves moments and exact membership.
    ZoneMask z(1,cv::Size(10,10));
    z.append(5,1,3);z.append(5,3,6);z.append(5,8,9);
    CV_Assert(z.runs().size()==2 && z.area()==6 && z.sumX()==23 && z.sumY()==30);
    CV_Assert(z.contains({5,5}) && !z.contains({6,5}));
    std::cout << "RLE raster, moments, lookup, paint and all contour modes exact on 600 randomized masks\n";
}
