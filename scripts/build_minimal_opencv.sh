#!/bin/sh
# Build a headless OpenCV installation for PGM input, PNG diagnostics and ROS
# OccupancyGrid processing. Desktop builds keep their normal OpenCV package.
# Usage: sh scripts/build_minimal_opencv.sh /path/to/opencv-4.10.0 /path/to/build /path/to/install
set -eu
if [ "$#" -ne 3 ]; then
    echo "Usage: $0 OPENCV_SOURCE BUILD_DIR INSTALL_PREFIX" >&2
    exit 2
fi
src=$1
build=$2
prefix=$3
cmake -S "$src" -B "$build" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
    -DBUILD_LIST=core,imgproc,imgcodecs,highgui \
    -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF \
    -DBUILD_opencv_apps=OFF -DBUILD_JAVA=OFF -DBUILD_opencv_python3=OFF \
    -DWITH_IPP=OFF -DWITH_OPENCL=OFF -DWITH_ITT=OFF -DWITH_TBB=OFF -DWITH_LAPACK=OFF \
    -DWITH_GDAL=OFF -DWITH_GDCM=OFF -DWITH_JPEG=OFF -DWITH_WEBP=OFF \
    -DWITH_TIFF=OFF -DWITH_OPENEXR=OFF -DWITH_OPENJPEG=OFF -DWITH_JASPER=OFF -DWITH_AVIF=OFF \
    -DWITH_GTK=OFF -DWITH_QT=OFF -DWITH_V4L=OFF -DWITH_OPENGL=OFF \
    -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_PNG=ON
cmake --build "$build" --parallel "${JOBS:-4}"
cmake --install "$build"
