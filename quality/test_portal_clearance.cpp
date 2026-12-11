#include "portal_clearance.hpp"
#include <stdexcept>

static void require(bool condition, const char *reason) {
    if (!condition) throw std::runtime_error(reason);
}

int main() {
    const MapInfo m{0.05, 3.25, -7.75, 0.67, 60, 80};
    cv::Mat1b raw(m.height, m.width, uchar(254));
    auto point = [&](double x, double y) { return pixelToWorld({x,y}, m); };
    require(PortalClearance(raw,m,0.30).permitsFace(point(25.5,20)),
            "wide and free in rotated map coordinates");
    require(!PortalClearance(raw,m,0.30).permitsFace(point(0.5,20)),
            "off-map space is blocking");
    raw.colRange(32,36).setTo(205);
    require(!PortalClearance(raw,m,0.30).permitsFace(point(33.5,20)),
            "unknown strip blocks even a long inferred face");
    raw(cv::Rect(32,16,4,8)).setTo(255);
    require(!PortalClearance(raw,m,0.30).permitsFace(point(33.5,20)),
            "0.4 m opening does not fit a 0.6 m disk");
    raw(cv::Rect(32,7,4,26)).setTo(255);
    require(PortalClearance(raw,m,0.30).permitsFace(point(33.5,20)),
            "a wide original opening fits the disk");
    const MapInfo cropped = alignedCropMapInfo(m, 13.0, 12, 6, 48, 48);
    const auto wide = worldToPixel(point(33.5,20), cropped);
    const auto wall = worldToPixel(point(33.5,45), cropped);
    PortalClearance gate(raw,m,0.30);
    require(gate.permitsFace(pixelToWorld(wide,cropped)), "alignment/crop preserves passage coordinates");
    require(!gate.permitsFace(pixelToWorld(wall,cropped)), "alignment/crop cannot erase occupancy");
}
