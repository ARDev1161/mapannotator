#pragma once
#include <cmath>
#include <cstddef>
#include <limits>
namespace map_input {
inline bool validResolution(double r) noexcept {
    return std::isfinite(r) && r > 0.0;
}
inline bool validMetadata(double r,double x,double y,double yaw) noexcept {
    return validResolution(r) && std::isfinite(x) && std::isfinite(y) && std::isfinite(yaw);
}
inline bool validRaster(std::size_t w,std::size_t h,std::size_t cells,double r) noexcept {
    constexpr auto maxDim = static_cast<std::size_t>(std::numeric_limits<int>::max());
    return w>0 && h>0 && w<=maxDim && h<=maxDim &&
           w<=std::numeric_limits<std::size_t>::max()/h && cells==w*h && validResolution(r);
}
} // namespace map_input
