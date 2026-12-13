#include "local_gap_wall_probe.hpp"
#include <cassert>
#include <iostream>

int main() {
    for (int res : {10, 20, 40}) {
        int length=std::max(4, (res+4)/5);
        for (cv::Point d : {cv::Point(1,0),{-1,0},{0,1},{0,-1}}) {
            cv::Size size(180,180);
            cv::Point p(70,70);
            cv::Mat1b sk(size,uchar(0)), wall=sk.clone(), support=sk.clone(), prior=sk.clone();
            for (int i=0;i<=length;++i) sk(p-i*d)=wall(p-i*d)=support(p-i*d)=255;
            int n=res;
            wall(p+n*d)=wall(p+(n+1)*d)=support(p+n*d)=support(p+(n+1)*d)=255;
            auto r=local_gap::bridge(sk,wall,support,prior,sk,p,res);
            assert(r.size()==size_t(n-1) && r.front()==p+d && r.back()==p+(n-1)*d);
            auto far=sk.clone(); far(140,140)=255; far(141,140)=255;
            assert(local_gap::bridge(far,wall,support,prior,far,p,res)==r);
            auto rays=sk.clone(); rays(p+2*d)=255;
            assert(local_gap::bridge(sk,wall,support,prior,rays,p,res).empty());
            prior(p+2*d)=255;
            assert(local_gap::bridge(sk,wall,support,prior,sk,p,res).empty());
            prior(p+2*d)=0;
            support(p+n*d)=0;
            assert(local_gap::bridge(sk,wall,support,prior,sk,p,res).empty());
            support(p+n*d)=255; support(p)=0;
            assert(local_gap::bridge(sk,wall,support,prior,sk,p,res).empty());
            support(p)=255; wall(p+(n+1)*d)=0;
            assert(local_gap::bridge(sk,wall,support,prior,sk,p,res).empty());
            wall(p+n*d)=0; wall(p+(n+1)*d)=wall(p+(n+2)*d)=support(p+(n+2)*d)=255;
            assert(local_gap::bridge(sk,wall,support,prior,sk,p,res).empty());
            sk(p-length*d)=0;
            assert(local_gap::bridge(sk,wall,support,prior,sk,p,res).empty());
            wall(p+n*d)=255; sk(p-length*d)=255;
            cv::Point across(-d.y,d.x); sk(p-2*d+across)=255;
            assert(local_gap::bridge(sk,wall,support,prior,sk,p,res).empty());
        }
    }
    std::cout << "local-gap: 120 synthetic checks passed\n";
}
