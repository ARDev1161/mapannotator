#!/usr/bin/env bash
# Build only a disposable copy; never edit the source checkout.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="$(realpath -m "${1:?pass a new build directory}")"
case "$out/" in "$root/"*) printf '%s\n' 'Choose an output directory outside source' >&2; exit 2;; esac
mkdir "$out"
git -C "$root" archive HEAD | tar -x -C "$out"
python3 "$here/../instrument.py" "$root/main.cpp" "$out/main.cpp"
python3 "$here/instrument.py" "$root/map_processing.cpp" "$out/map_processing.cpp"
cp "$here/frontier.inc" "$out/frontier.inc"
cmake -S "$out" -B "$out/build" -DMAPANNOTATOR_BUILD_ROS2=OFF -DCMAKE_BUILD_TYPE=Release >&2
cmake --build "$out/build" --parallel 2 >&2
printf '%s\n' "$out/build/mapannotator"
