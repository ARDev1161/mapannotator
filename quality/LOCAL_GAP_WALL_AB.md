# Area-first local wall-gap experiment

Benchmark only. This changes neither the production segmenter nor its
parameters. Furniture is always filtered by component area first; R3
preprocessing and its exact rank image are held fixed. The room-reference
images are read only by the scorer. Doors, route graphs, and ROS are not
evaluated.

The earlier [Lab D fallback audit](LAB_D_FALLBACK_OWNERSHIP.md) isolated a
global Hough selection dependency: a distant occupancy change can make an
unchanged local endpoint lose its candidate. Rather than replay that
map-specific cut, this observer runs a restricted, local continuation of
unserved skeleton endpoints after Hough. Read [the frozen protocol](LOCAL_GAP_PROTOCOL.md).
The destination needs actual wall support; previously isolated room masks and
old ray cells may not be crossed. The method only attempts cardinal tangents
with fixed support, by design, and can still mistake two real walls separated
by a walkable opening for a continuous partition. Benchmarked evidence,
not geometric plausibility alone, is required before adoption.

## Reproduce

Use OpenCV 4.10, yaml-cpp, and the NumPy/OpenCV Python/SciPy versions from the
room test matrix. In a disposable checkout follow
[the R3 build and sealed archive instructions](ROOM_AREA_SUPPORT_PROBE.md)
to obtain the exact `r3-output` and the uncompressed dataset/baselines.
Then run:

```sh
c++ -std=c++17 -O2 quality/test_local_gap_wall_probe.cpp \
    $(pkg-config --cflags --libs opencv4) -o /tmp/local-gap-test
/tmp/local-gap-test
python3 quality/instrument_local_gap_wall.py map_processing.cpp /tmp/local-gap-map.cpp
cp /tmp/local-gap-map.cpp map_processing.cpp
cmake --build build-area --parallel
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python3 quality/run_local_gap_wall_ab.py build-area/mapannotator \
  /path/to/dataset /path/to/baseline /path/to/r3-output /path/to/local-gap-output
python3 quality/summarize_local_gap_wall_ab.py /path/to/local-gap-output --count 110
```

For a focused replay add `--case lab_d_scan_furnitures --case two_rooms`
to the runner and use `--count 2` for the summary. It asserts unchanged
input/YAML/reference hashes, matches the control against its R3 rank and
label digest, and repeats each candidate including its individual proposals.
Never run the instrumentation on a production build.

## Result

OpenCV 4.10, 110 exact inputs (78 IPA, 32 authored), area-first R3 versus
R3 plus the experimental pass. Every control matched archived R3 labels
and rank exactly. All 110 candidate label and rank digests, and the lists
of emitted proposals, matched their second run. No new overlap; no rank
images changed. The C++ unit runner checked 120 assertions at three scales
and four directions, including a paired distant perturbation and rejections
for unsupported endpoints/walls, blocked paths, bends and out-of-range hits.

Lab D furnished was the **only** changed label raster, and it is the
development case (not an independent effectiveness result). Beside a
one-pixel proposal also observed on the two unchanged control variants,
it gained exactly the 19 missing boundary cells identified causally.
Reference #59 IoU .7205 → .7716 recovers the original area-first value;
four reference IoUs rose and none fell. One extra merge and one extra split
were removed; the missed-label count did not move. All four variants
each of Lab F, Freiburg79 and Office G were bit-identical to R3.

| Corpus | Maps improved / identical / worse | Strict pass count |
|---|---:|---:|
| IPA | 1 / 77 / 0 | 4 / 78, unchanged |
| Authored | 0 / 32 / 0 | 17 / 32, unchanged |

Seven total candidate bridges were emitted on IPA cases, none on authored
maps; six did not change final labels. This is a narrowly targeted repair
experiment, not a general segmentation improvement. Office G room #19
remains merged. All acceptance thresholds and labels are unchanged; no
GitHub CI result claimed. See [machine-readable summary](local_gap_wall_metrics.json)
(SHA-256 `3be920ae0e9dc6ebedc3545083c5ff34c711ae30fbf767b2cd1dfff74753a5c5`).
