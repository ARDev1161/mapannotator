# Area-first room support: a benchmark-only probe

Small occupied components are first handled by the same area filter, with
the original 1 m² thresholds, before alignment-restored room scoring.
The optional probe restores only existing occupied pixels from a thin arm
with nearby protected structural continuations. It never fills an imagined
wall or changes a reference. This branch creates **no production or ROS
behavior change**. Doors and graph quality are not evaluated.

Opposed end witnesses by themselves cannot distinguish a real partition
from a thin parallel duplicate. The label used to identify protected
occupied points may cover most of the perimeter. Ignore opposed witnesses
sharing that ID only if there is also an actual close parallel edge of
that ID throughout the arm, and a binary-free gap in each cross-section.
Follow the nearest occupied edge within 0.25 m; adjacent samples may shift
one cell so a change in wall thickness does not split the observed edge.
This does not generalize to arbitrary narrow rooms. All parameters and
inputs were frozen before the full run; Freiburg79 was a development
diagnostic, not independent validation.

## Reproduce

Use a **disposable checkout** at this research commit, with OpenCV 4.10,
yaml-cpp, NumPy, OpenCV Python and SciPy as in the quality matrix. From the
repository root:

```sh
c++ -std=c++17 -O2 quality/test_room_area_support_probe.cpp \
    $(pkg-config --cflags --libs opencv4) -o /tmp/room-area-slice-test
/tmp/room-area-slice-test
python3 quality/instrument_room_area_support.py preparing/mappreprocessing.cpp /tmp/room-area-preparing.cpp
python3 quality/instrument.py main.cpp /tmp/room-area-main.cpp
cp /tmp/room-area-preparing.cpp preparing/mappreprocessing.cpp
cp /tmp/room-area-main.cpp main.cpp
cmake -S . -B build-area -DMAPANNOTATOR_BUILD_ROS2=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-area --parallel
```

The five sealed baselines are from
[area-first CI 49037111626](https://github.com/ARDev1161/mapannotator/actions/runs/49037111626):
`area-ab-ipa-{0,1,2,3}` and `area-ab-synthetic-0`. Extract each in its
own named subdirectory under `/path/to/baseline`. Use the corresponding
32 authored and 78 IPA map/reference pairs from
IPA revision `986c18384ed884dadd3bc857cd0c47c13b7d4716`.
Before replay, the harness checks each sealed source/label/YAML hash and
the baseline's exact rank and label digests. It repeats the opt-in arm and
refuses overlapping or stale output directories. To reproduce a small
sample, add `--case Freiburg79_scan_furnitures --case single_room`.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python3 quality/run_room_area_support_ab.py build-area/mapannotator \
  /path/to/dataset /path/to/baseline /path/to/new-output
```

Strict acceptance is unchanged; the imported IPA corpus includes tiny
labels that are not automatically treated as verified rooms or discarded.
The output still scores them. No field data or deployed behavior is claimed.

### Sealed baseline archives

| Artifact ID | Corpus shard | Outer ZIP SHA-256 |
|---|---|---|
| 16644445460 | IPA 0 | `43d8befe2c954d8b9032566529f58c1bd18e93f25e1fb54a2b8be008ac990e0d` |
| 16643339630 | IPA 1 | `58d2fe338b6bce1010ed664dcec055655507e417548a286f4985dd9ccdf8c6d0` |
| 16643681761 | IPA 2 | `189c44ef1d65cd222316e5a406a8a66b2a84d978ec2abf14d47574932d91f2f3` |
| 16644170913 | IPA 3 | `d05b6bdd02abfdd3e9a163bbbf92f7027dd87c27e73f577ea1dfc4e04e1e43ca` |
| 16642549518 | Authored 0 | `f3c66d4005e969102d8103c62688006b6da704fec3621b7727430c61133b40b4` |

### Known remaining room-level problem

The better map mean does not imply each room improves. On
`lab_d_scan_furnitures`, reference #59 is 15,807 pixels and its IoU drops
from .772 to .721. One exact 107-pixel occupied fragment is restored
(53×3 bounding box in the processed raster). The matched output retains
14,529 of the reference room's pixels instead of 15,681, while a mixed
neighboring zone owns 1,275 pixels that belong to #59. Thus this is an
assignment error on a real-sized labeled region, not the one-pixel
reference issue. Further structural changes have to preserve this
room on the frozen comparison; current procedure is not a production fix.

## Verified full comparison

The C++ CLI used the same bcb4715 product source plus the diagnostic
observer. OpenCV 4.10, all 110 inputs checked against the sealed original
ranks and labels; exact two-repeat rank and label determinism, zero
overlap and zero newly opened occupied cells. The authoring corpus's
32 output masks are identical. The fixed-offset version R2 was also run
on all 110 maps and matched R1 on every rank and label; only the nearest
edge variant R3 fixed the 1-cell wall-edge staircase.

| IPA (78 maps) | Area-first baseline | R1 continuations | R3 nearest edge |
|---|---:|---:|---:|
| Average mIoU | 65.9505% | 66.4265% | 66.4330% |
| Merge excess | 913 | 897 | 895 |
| Split excess | 356 | 343 | 341 |
| Missed labels | 3649 | 3636 | 3636 |
| Strict map passes including equal output count | 4 | 4 | 4 |

Versus the area-first baseline, 17 IPA map means improve and 61 are
identical; on the 62-map held-out subset (excluding Office A/E, Lab F and
Freiburg79 families), 11 improve and 51 are identical. This is **not**
an improvement on every room; see Lab D #59 above.

The only changes relative to R1 are the two Freiburg79 furnished inputs.
They match the original rank and labels exactly when the 21-pixel
near-wall fragment is not restored. Reference #60 returns .636→1.000
and .636→.998 on the two variants respectively. The product's existing
area filter is untouched. The confirmed authored strict pass count is
17/32 in all arms. See [machine-readable comparison](room_area_support_metrics.json),
SHA-256 `d3dd6ac3b3e7cc0f2f1758b08372dde2cc74e89e6cdf09039f81d1493888b889`.
