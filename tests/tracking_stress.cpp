// Standalone repeatability check for the matcher, without OpenCV or ROS.
#include "../tracking/tracker.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>
#include <random>

int main() {
    std::mt19937 rng(17);
    tracking::Tracker tracker;
    std::vector<int> labels(120);
    std::iota(labels.begin(), labels.end(), 1);
    std::map<int,int> truth;
    int correct = 0, count = 0;
    const auto start = std::chrono::steady_clock::now();
    for (int frame = 0; frame <= 100; ++frame) {
        std::shuffle(labels.begin(), labels.end(), rng);
        std::map<int,tracking::Shape> observations;
        for (int i = 0; i < 120; ++i) {
            if (frame && rng()%10 == 0) continue;
            const int x = (i%12)*25, y = (i/12)*25;
            auto& zone = observations[labels[i]];
            const int shift = static_cast<int>(rng()%5)-2;
            for (int dx = 0; dx < 20; ++dx)
                for (int dy = 0; dy < 20; ++dy)
                    if (rng()%10) zone.cells.emplace(x+dx+shift, y+dy);
            for (int k = 0; k < 3; ++k)
                if (rng()%4) zone.peaks.push_back({
                    (x+shift+5+5*k)*tracking::cellSize, (y+10)*tracking::cellSize, 0.9});
        }
        auto ids = tracker.update(observations);
        for (int i = 0; i < 120; ++i) {
            if (!observations.count(labels[i])) continue;
            if (!frame) truth[i] = ids.at(labels[i]);
            else {
                ++count;
                correct += truth.at(i) == ids.at(labels[i]);
            }
        }
    }
    auto elapsed = std::chrono::steady_clock::now()-start;
    std::cout << correct << "/" << count << " in "
              << std::chrono::duration<double>(elapsed).count() << "s\n";
    return correct == count ? 0 : 1;
}
