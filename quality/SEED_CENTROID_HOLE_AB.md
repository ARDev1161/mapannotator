# Room audit: an enclosed peak group's centroid can fall outside free space

Benchmark only. Retains the area-first obstacle filter and pinned R3/local-gap
preprocessing at [560d2d7](https://github.com/ARDev1161/mapannotator/commit/560d2d7688dbecce1c85e4f3e175d18e3a9e1342).
No production source, parameters, endpoints, or passage-graph logic changes.
Only the scorer reads room annotations; neither seed selection nor growth
reads them.

In Office H the actual seed-distance maxima for the ring corridor form an
8-connected group after the existing dilation. Its mean is at (479,478)
in crop coordinates, inside the blocked courtyard. The original code drops
it; the northwest room's seed then claims the entire corridor at Gaussian
iteration 15 in the clean map. The furnished map also has a discarded
blocked centroid (479,479), but its group no longer encloses a hole and the
merge first occurs in fallback. These are variants of one layout, not
independent buildings.

The conservative opt-in probe only moves an invalid centroid enclosed
by its own group's hole (4-connected complement). It uses an existing
strong peak *in that same group*: largest distance value, then nearest to
the old centroid, then row-major. It never replaces a valid centroid or
introduces a duplicate. No other room inference or cleanup changes.

## Reproduce in a disposable benchmark checkout

Follow the exact R3 plus local-gap inputs and build in
[LOCAL_GAP_WALL_AB.md](LOCAL_GAP_WALL_AB.md), including the same OpenCV 4.10
geometry and preserved archived masks. In that checkout only, generate
the optional seed probe and copy its header alongside the generated file:

```sh
c++ -std=c++17 -O2 quality/test_seed_centroid_hole_probe.cpp \
    $(pkg-config --cflags --libs opencv4) -o /tmp/seed-centroid-test
/tmp/seed-centroid-test
python3 quality/instrument_seed_centroid_hole.py segmentation/labelmapping.cpp /tmp/labelmapping-probe.cpp
cp /tmp/labelmapping-probe.cpp segmentation/labelmapping.cpp
cp quality/seed_centroid_hole_probe.hpp segmentation/
cmake --build build-area --parallel
```

Compare the established local-gap-on settings with the same settings plus
`MAP_SEED_REPAIR=hole`. Check exact archived label and rank hashes on the
control arm and unchanged rank hashes on every candidate. `SEED_REPAIR`
rows identify old and replacement crop coordinates. The optional `any` arm
is for diagnosis only: it drops the enclosure requirement and regresses
the furnished Office H and two Lab F inputs; do not use it as a fix.

## Results

110 fixed maps (78 IPA, 32 authored), input, reference and YAML hashes
verified. All 110 ranks match the archived local-gap baseline. 106 label
rasters are byte-identical; four had a relocation. The two Office A
furnished variants change some labels but all measured room metrics and
each matched room IoU are exactly unchanged. The other two are variants of
Office H without furniture: mean IoU 92.96%/92.95% → 98.79%/98.78%; the
northwest room goes from 0 to 98.55%/98.55%, and the corridor from about 75%
to 99%. Missed and merged counts go from one to zero, split and overlap stay
zero. Three already-good room IoUs decline slightly on each improved map
(the largest decline is 0.28 percentage points); the minimum is still
97.0%. The covered-pixel union is unchanged across all four changed maps,
as are unknown/obstacle leakage metrics. Office H with furniture is unchanged.

The C++ fixture checks the closed ring, candidate provenance, tie policy,
open ring, valid centroid, and missing peak. All ten focused independent
package reruns match the full run byte-for-byte on labels and ranks and on
the emitted relocations, including all four changed maps. The entire 110-map
matrix was not repeated. See the
[exact per-map fingerprints](seed_centroid_hole_summary.json).
The narrow benchmark remains opt-in, not an adopted segmentation fix or a
claim that room acceptance passes across the benchmark.
