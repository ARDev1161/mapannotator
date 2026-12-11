# Why a coarse map loses a room before and after seed admission

These are diagnostic source copies, not supported options. Exact parent
`80551fc141d1118ff62f00f327d7411946a77c00`, OpenCV 4.10, IPA
`986c18384ed884dadd3bc857cd0c47c13b7d4716`. Occupancy, preprocessing,
references and strict acceptance remain unchanged. Reference IDs below
are sampled **after** execution by inverse-alignment of the reported
centroids; the algorithm is never given the reference mask.

## Trace: raw peaks → clustered centroids → accepted markers

`PEAK_COUNT` logs 8-connected raw local-maximum islands and the clusters
after the existing 9×9 dilation (two passes). `PEAK_CLUSTER` logs
`id cluster_area raw_peak_pixels contributing_islands centroid_cluster u v`.
`centroid_cluster=0` indicates the averaged point lies outside that
cluster, not necessarily outside known free space. `MARKER_INITIAL`
logs whether the averaged point is free on the corner-modified mask and
on the incoming seed map, respectively. `MARKER_ORIGINAL` logs only
**accepted** seeds as `id u v raw_x raw_y raw_value clearance_m`, with
clearance to occupied/unknown/padded-outside pixels on the original raster.
`u,v` is the aligned, cropped lattice. These diagnostics do not decide
admission and projected nearest pixels do not prove traversability.

| Case | Stock peaks / clusters / accepted | No Harris circles |
|---|---:|---:|
| Unrotated L | 3 / 3 / 3 | 3 / 3 / 3 |
| L +17° | 70 / 4 / 4 | 27 / 2 / 2 |
| L −32° | 63 / 3 / 3 | 30 / 2 / 2 |
| Furnished office 0.10 m/px | 56 / 11 / 9 | 40 / 2 / 1 |
| Furnished office 0.025 m/px | 114 / 22 / 22 | 99 / 22 / 22 |

All admitted markers on the L variants fall in the same annotated room.
In the 0.10 m/px office, stock has four markers in room 1 and five in
room 2. With circles disabled, 40 peak islands still exist (7 and 33 in
the two dilated clusters). Their first centroid is rejected because it
lies on a wall in **both** seed masks; the sole accepted centroid is in
room 2. Thus the reduction to one seed is not a loss of raw peaks: it
involves clustering and average-point rejection. At 0.025 m/px, both
rooms keep their original marker counts (10 and 12) and the same
remaining five output zones despite raw peaks decreasing 114→99.

## Two interventions, not fixes

1. **Metric peak grouping** preserves the physical reach of the existing
   nine-pixel kernel at 0.05 m/px: 0.20 m per pass, rounded to an integer
   radius (and a minimum of one pixel), still two passes. The radius is
   **not** fitted to an office or L angle. With no Harris circles, the
   coarse furnished office has 18 clusters and 16 admitted markers
   (eight in each reference), no misses, but seven output zones for two
   rooms. Restoring room presence is insufficient: smaller pixel grouping
   increases duplicate markers in the same rooms.
2. **Same-cluster invalid-centroid repair** leaves all valid centroids
   alone and replaces an invalid one with the closest eligible *actual*
   local-maximum pixel from its own dilated cluster (deterministic row
   order for ties). In the coarse office without circles this restores
   one marker in each reference room, but the repaired marker's region
   becomes eligible at step 4 when the peer falls outside the thresholded
   foreground. Its dilated mask covers the other seed; fallback skips
   that seed and the result is still one zone, IoU .259. Recovering both
   seeds in free space is necessary here but is not sufficient to separate
   the two rooms. Repair also harms other maps; do not enable globally.

| Authored suite (32, twice) | Mean mIoU | Room-only gates | Misses | Coarse office IoU / zones |
|---|---:|---:|---:|---:|
| Stock | .927067 | 17 | 0 | .80366 / 5 |
| Disable circles | .937405 | 21 | 1 | .25870 / 1 |
| Metric grouping, circles on | .924442 | 17 | 0 | .73284 / 6 |
| Metric grouping, circles off | .952216 | 21 | 0 | .73265 / 7 |
| Repair, circles off | .919914 | 19 | 1 | .25870 / 1 |

The metric+off variant retains the two L improvements (.98846/.98824,
one zone each) but does not meet the office room-count, split and quality
gates. At 0.05 m/px the metric grouping uses the unmodified 9×9
kernel, so it cannot solve no-circles failures at that resolution:
an additional `office_d` IPA control loses .94617→.88049 and adds a
miss (1→2) when circles are switched off. `Freiburg52_scan_furnitures`
is .93981→.93926 with 14→16 outputs and no new miss. These two maps
and the four named IPA controls were repeated in the marker trace and
repair study. Labels and graphs from the observation-only stock build
are **byte-identical** to the original on 16 cases × 2. No full-IPA,
portal-acceptance or deployment claim.

## Replay

Use temporary files, leaving checked-in C++ unchanged. Compile each
generated translation unit in place of its original, adding the source
`segmentation` directory to the compiler include path. Use
`instrument_seed_lineage.py` for the separate `map_processing.cpp` copy
to get `SEEDTRACE`, `FALLBACKTRACE` and `FINALTRACE`.

```sh
python3 quality/instrument_seed_corners.py segmentation/labelmapping.cpp /tmp/markers-toggle.cpp
python3 quality/instrument_seed_peaks.py main.cpp /tmp/markers-toggle.cpp /tmp/main-trace.cpp /tmp/markers-trace.cpp
# Independent alternatives, each from the same traced sources:
python3 quality/instrument_metric_peak_probe.py /tmp/main-trace.cpp /tmp/markers-trace.cpp     /tmp/main-metric.cpp /tmp/markers-metric.cpp
python3 quality/instrument_seed_repair_probe.py /tmp/markers-trace.cpp /tmp/markers-repair.cpp
```

For the metric build set `MAPANNOTATOR_METRIC_PEAK_PROBE=1` and leave
`MAPANNOTATOR_PROBE_PEAK_KERNEL` unset before launch. For the separate
repair build set `MAPANNOTATOR_REPAIR_MARKER_PROBE=1`. In each build,
keep `MAPANNOTATOR_DISABLE_CORNER_PROBE` unset for stock circles or set
it to `1` for the ablation. Use the unmodified quality evaluator,
original labels and two executions per mode. New probes are CLI-only.

The next causal test should instrument which surviving marker loses
its geometric branch *before* a competing reservation covers it, then
test physically supported separation on the original map. Both a real
second marker disappearing and a false second marker persisting occur
in indoor plans; neither preserving every marker nor trusting only
its late centroid is a safe partition rule.
