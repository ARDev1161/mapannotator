# Segmentation quality benchmark and audit

## Review and run

[Reference gallery](reference_gallery.svg) — 12 original authored floor plans.
[Editable geometry](layouts.json) — half-open pixel rectangles, doorway connections,
obstacles, joins and broad class labels. The 20 deterministic variants cover
rotation, resolution and noisy/unknown space. This is proposed ground truth,
not a claim that each partition is the only valid one.

Production sources and configuration are untouched. CI builds the original CLI,
then instruments a temporary source copy to save the actual label raster, graph,
overlap count and preprocessing output. Inverse rotation and crop restoration
put predictions in the original image coordinates. The benchmark tests CLI,
not ROS transport, PDDL execution or robot navigation.

In Actions, download quality-synthetic / quality-ipa, unzip and open
results/index.html (worst IoU first). Each successful case has input/reference/
prediction/error panels, numerical metrics, raw label masks and graph/logs.
Red is a mismatched or missed reference pixel, magenta is prediction outside
reference (including excluded IPA separator pixels).
Edit layouts.json and rerun to change authored reference geometry. To correct
external ground truth, edit the 16-bit grayscale dataset/<case>/truth.png,
preserving integer IDs and dimensions; rerun evaluate.py on that directory
without regenerating it. Record the reviewer and source revision in meta.json.
The PNG overrides are local until explicitly committed.

```sh
python3 quality/datasets.py dataset
python3 -m unittest discover -s quality -p 'test_*.py'
```

CI imports available paired IPA ground truth from
https://github.com/ipa320/ipa_coverage_planning/tree/noetic_dev/ipa_room_segmentation/common/files/test_maps
including furniture/trashbin variants when present. This is a conversion of
published human annotations (black separators), not a fresh independent review.
The actual pair count and upstream commit are logged. 0.05 m/px is provisional;
verify against original metadata. The workflow input ipa_ref can be set to the
recorded SHA for repeatability. Dataset is fetched at runtime, not redistributed.
Reference: Bormann et al., Room Segmentation: Survey, Implementation, and Analysis
(ICRA 2016); ROS wiki ipa_room_segmentation.

## Comparator and additional datasets

The motivating paper is Sharif, Mohan, Suvarna, 2D Floor Plan Segmentation Based
on Down-sampling (2023), https://arxiv.org/abs/2303.13798 .
Implementation: https://github.com/sharif1093/py_floor_plan_segmenter .
It publishes furnished/unfurnished benchmarks, groundtruth and Neato maps
in sandbox/maps; use the same source maps and the same metric implementation
to compare the two methods rather than assuming numerical equivalence.
The current MapAnnotator main code actually uses repeated erosion, Gaussian
blur and centroid isolation followed by wall extension and flood fill;
the README's downsample flag is absent from the inspected header.
Python comparison is NOT implemented yet. Neato maps without independent truth
should be smoke-only until annotated. Additional candidate sources (not imported):
https://github.com/SMARTlab-IU/SeLRoS and
https://github.com/goldleaf3i/declutter-reconstruct .
Check licensing, map orientation, semantics, physical resolution and references
before adding each source. Do not treat algorithm outputs as truth.

## Metrics

Hungarian matching makes IDs irrelevant. Unmatched truth rooms score zero in
mean IoU. PQ penalizes unmatched predictions too. Coverage, obstacle/unknown
leakage, split/merge excess (5% of reference area), boundary F1 at 0.1 m tolerance,
graph edge precision/recall, overlapping masks, disconnected labels, runtime
and exact repeatability are measured. IPA graph/boundary scores are deliberately
not reported because separators remove adjacency. No semantic accuracy, doorway
width or world-coordinate validation yet. Exact determinism may flag equivalent
partitions with permuted IDs.

By default execution/metric errors fail CI; provisional low-quality warnings
are reported without hiding the baseline. Strict mode fails on warnings.
Do not approve permanent thresholds before reviewing baseline results.
A per-map baseline regression gate is a follow-up.

## Code audit (main df99339bdf48bbe2b44a4e5f82a76d6c028ff6ef)

| Priority | Location | Finding / proposed change |
|---|---|---|
| P0 | main.cpp, ros2_node.cpp, preparing/mappreprocessing.cpp | Alignment angle is in degrees but added directly to theta used by cos/sin in radians. Rotation is about image center; adjusting yaw and crop only omits translation. Store full affine transform and invert it for world coordinates, test known landmarks. |
| P0 | map_processing.cpp:336-380 | Graph area assumes 0.05 m/pixel regardless of resolution; perimeter is 10, doorway width 1.4, contours are a 1m square around centroid. Calculate all from masks and physical geometry. |
| P0 | map_processing.cpp:686-830 | Wall erasure, centroid-component cleanup and filling unassigned space only happen inside if (!todo.empty()). Run invariant enforcement on every path. Verify disjointness and wall safety. |
| P0 | map_processing.cpp:353-378 | Edges based on 8-connectivity permit diagonal-only contact; measure actual traversable portal with robot radius, build nodes first then edges. |
| P1 | main.cpp and ros2_node.cpp:238-242 | CLI segments rank directly; ROS erodes rank and supplies clearance to LabelMapping. Use shared configurable pipeline to make offline scores representative. |
| P1 | map_processing.cpp:645-683 | Geometric centroid can lie outside concave zones or on an obstacle. Snap to reachable interior with clearance, preferably distance-transform maximum near centroid. |
| P1 | config/rules.yaml and segmentation/zoneclassifier.cpp | First matching priority can shadow narrower rules; NarrowConnectorRule references CorridorRule, verify symbol registration; classes like kitchen or sanitation cannot be reliably inferred solely from geometry. Use broad classes/confidence and unknown, add richer semantics separately. |
| P1 | map_processing.cpp:710-750 | Fixed pixel kernel, cumulative erosion and sigma increments depend on resolution. Parameterize lengths in metres; run resolution metamorphic tests. |
| P1 | map_processing.cpp:43-210 | Wall extension uses fixed pixel thresholds and infinite line intersections; can create spurious partitions across doors/open halls. Constrain length, direction confidence, and topology. |
| P2 | scripts/batch_segment.py | Always returns 0 even with failed maps; no timeout or isolation by default; only reports runtime and artifacts. |
| P2 | README.md, map_processing.hpp | Documented downsample switch not present in current inspected header. Treat Python as comparator, not an equivalent implementation. |

No production changes in this PR. Fix geometry/graph invariants and coordinate
transforms before tuning segmentation parameters. Measure baseline before each fix.
