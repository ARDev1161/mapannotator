#include "map_input.hpp"
#include <cmath>
#include <cstdlib>
#include <limits>

int main() {
    using namespace map_input;
    const auto inf=std::numeric_limits<double>::infinity();
    const auto nan=std::numeric_limits<double>::quiet_NaN();
    if (!validRaster(100,120,12000,.05) || !validMetadata(.05,0.,-3.,2.)) return 1;
    if (validRaster(0,120,0,.05) || validRaster(100,0,0,.05)) return 2;
    if (validRaster(100,120,11999,.05) || validRaster(100,120,12001,.05)) return 3;
    const auto max=std::numeric_limits<std::size_t>::max();
    if (validRaster(max,2,max,.05) || validRaster(1,max,max,.05)) return 4;
    if (validRaster(100,120,12000,0.) || validRaster(100,120,12000,nan)) return 5;
    if (validMetadata(-.1,0.,0.,0.) || validMetadata(inf,0.,0.,0.)) return 6;
    if (validMetadata(.05,0.,nan,0.) || validMetadata(.05,0.,0.,inf)) return 7;
    return 0;
}
