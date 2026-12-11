# Does square erosion cause the rotated L-room split?

This is a replay probe, not a product setting. The previous wall-witness
study ruled out repairing the output by merging labels. This probe instead
changes the geometry that can create an isolated seed component in the
first place. A repeated 3×3 square erodes by Chebyshev distance; its physical
reach along a diagonal is greater than along a raster axis.

The probe uses the **same aligned and preprocessed foreground**, not a second
transform of original occupancy. It isolates the erosion metric rather than
changing alignment, seeds, Gaussian blur, core extraction or fallback.
In `l2-cut`, a precise Euclidean distance map replaces the repeated square
erosion only. Active pixels have distance from background greater than the
current iteration radius. `l2-both` also restores isolated masks with the
Euclidean radius instead of rectangular dilation. The radius is the existing
iteration count, not fitted to the test cases. The default is `stock`.
External padding is not added to the distance transform, matching the stock
erosion convention that off-image cells do not erode foreground at that edge.
This is not a test of metric clearance for a moving robot.

## Replay

Base `f6fa3ee524629f80396cf030931e1c08f9b341a7` (#23), identical
product code to #19 for this path. IPA pinned to
`986c18384ed884dadd3bc857cd0c47c13b7d4716`; the existing importer quarantines
the one incompatible pair. The experiment uses the 32 existing authored
scenarios and 78 usable IPA maps. Do not regenerate reference labels from the
candidate or tune against individual IPA examples.

In an isolated source copy, instrument CLI and segmentation source before
the standard OpenCV 4.10 build, then run the unchanged evaluator:

```sh
python3 quality/instrument.py main.cpp main.probe.cpp
mv main.probe.cpp main.cpp
python3 quality/instrument_erosion_ab.py map_processing.cpp map_processing.probe.cpp
mv map_processing.probe.cpp map_processing.cpp
cmake -S . -B build -DMAPANNOTATOR_BUILD_ROS2=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
python3 quality/datasets.py data/replay --ipa /path/to/pinned/ipa_coverage_planning \
    --revision 986c18384ed884dadd3bc857cd0c47c13b7d4716
for mode in stock l2-cut l2-both; do
  OPENCV_FOR_THREADS_NUM=2 OPENBLAS_NUM_THREADS=1 MAPANNOTATOR_EROSION_PROBE="$mode" \
    python3 quality/evaluate.py --binary build/mapannotator \
    --dataset data/replay --out "results/$mode"
done
```

The original-coordinate labels and room metrics are compared with the same
reference, independent of the candidate source instrumentation.

## Controls

| Case | Stock mIoU | L2 cut only | L2 cut and restore |
|---|---:|---:|---:|
| L room +17° | .54222 | .51638 | .54050 |
| L room −32° | .65155 | .69341 | .66691 |
| L room unrotated | 1.00000 | 1.00000 | 1.00000 |
| Lab A furnished | .54888 | .65230 | .59260 |
| NLB furnished | .75269 | .71866 | .71727 |
| Lab C scan | .08068 | .07500 | .07558 |
| Office I furnished | .88959 | .90326 | .84405 |

Both rotated L maps still have two predicted zones in all three modes.
Normal two-room and wide-door controls stay at two rooms and .99996 mIoU.
For Lab C reference room 86, IoU drops from .521 to zero in both probes.
The NLB late room 55 drops from .805 to .502/.494 despite the higher
geometric isotropy; different restoration alone also changes the Office I
result materially. This rules out substituting these metric variants as
a fix. It does not rule out alignment or downstream mechanisms, nor does
a mean improvement offset a lost reference room.

## Authored suite, 32 maps

All 32 cases generated repeatable predictions on two executions in each
mode. These are paired same-reference comparisons; the room-only score
does not establish physical passage acceptance.

| Mode | Mean room IoU | Room-only count/quality gates | mIoU up / down / unchanged vs stock |
|---|---:|---:|---:|
| stock | .927067 | 17/32 | — |
| l2-cut | .901817 | 21/32 | 7 / 15 / 10 |
| l2-both | .903814 | 21/32 | 6 / 16 / 10 |

The gain in number of passing maps masks substantial new failures:
the furnished-office-plus-noise map loses .385/.318 mIoU, and the
unmodified furnished office loses .232/.259. The two L splits remain.
The four named IPA controls above were also repeated with identical
labels. This report makes no full-IPA or strict passage acceptance claim.

Next inspect label extraction rather than selecting a different radius:
log which pending centroids leave the eroded foreground at the iteration
that another label becomes eligible, and trace the correspondence of
the still-active component back to the previous iteration. Separate an
actual component split from a component becoming single-seeded because
a competing centroid was covered. This is a diagnosable event distinct
from either corner geometry or an output seam.

## Follow-up: tracked seed ancestry

In a separate diagnostic build of the same stock CLI, instrument
`map_processing.cpp` with `quality/instrument_seed_lineage.py` **instead**
of the erosion A/B generator. It logs whether each still-pending seed in
the selected seed's immediately prior four-connected component stayed in
the same component, reached a separate component, or moved outside the
eroded foreground. The word `gone` means its original coordinate is
outside that foreground, not that its physical room vanished.

| Case | Iteration | Accepted seed / pixels | Previous peer now gone |
|---|---:|---:|---:|
| L room +17° | 33 | 3 / 3531 | 2 |
| L room −32° | 31 | 3 / 5059 | 2 |
| Lab A furnished, genuine reference 10 | 31 | 23 / 10288 | 28 |
| NLB furnished, genuine reference 55 | 49 | 71 / 2163 | 83 |

For both L rooms the traced prediction PNG is byte-identical to stock.
The four listed events agree across repeats. The algorithm admits both
the false lobes and genuine late rooms as the competing seed disappears
from their previous component. Reject a blanket “wait if a peer was
lost” rule. Rather than relying on a pixel coordinate surviving an
erosion, the next useful diagnostic is overlap of the **actual** child
components with their parent, including children that no longer have a
seed. Count surviving free-space branches, not just surviving markers.

## Follow-up: actual overlapping components

The same diagnostic now labels consecutive thresholded foreground masks
with the production extractor's four-connectivity. For each extraction
whose seed was in foreground at the previous step, it emits a
`COMPTRACE` line with the prior component area, current selected component
ID and all current components with any pixel overlap with that parent.
No minimum area, seed, or relative-overlap cutoff is used. Each child is
logged as `id:parent_overlap:full_area:pending_seeds:all_old_overlap`.
The last field prevents interpreting regained pixels and pixels inherited
from another parent as a simple split. IDs are for that iteration only.

| Case | Iteration / seed | Prior area (px) | Overlapping children | Chosen area (px) |
|---|---:|---:|---:|---:|
| False L room +17° | 33 / 3 | 4295 | 1 | 3531 |
| False L room −32° | 31 / 3 | 6950 | 1 | 5059 |
| Genuine Lab A furnished room 10 | 31 / 23 | 10827 | 1 | 10288 |
| Genuine NLB furnished room 55 | 49 / 71 | 2428 | 1 | 2163 |

In all four events the single surviving child is entirely within the
parent, contains one pending seed, and has no overlap with a different
parent. There isn't even a seedless overlapping child in these pairs.
The disappearing peer, rather than a new geometric fork **at this
iteration**, makes the survivor eligible. This does not exclude earlier
forks, or a remaining branch which vanished entirely. A same-step split
requirement would suppress two genuine extraction events too; effect on
the final output would still depend on the fallback. This is not a
general room-deletion or merge rule.

As a positive diagnostic check, NLB furnished iteration 6 / seed 51
actually has five descendants (350768, 6134, 6185, 6383 and 8354 px).
This is a split of the *eroded raster*, not an independent conclusion
about the five rooms. This control rules out an instrument that always
reports one child.

## Where the extra zone actually comes from

`DILATECOVER` records when a dilated zone covers another pending seed.
`FALLBACKTRACE` separates blocked occupancy from a source wall or an
artificially extended wall. `FLOODTRACE` and `FINALTRACE` report mask
area just after fallback flooding and after cleanup respectively.

| Case | Peer absent at extraction | Fate of peer | Separate seed in residual fallback |
|---|---:|---|---|
| L +17° | 2 | Covered by dilated seed 3; no final zone 2 | Seed 1 floods 15829 px; final 15861 px |
| L −32° | 2 | Blocked after seed 1 filled residual; no final zone 2 | Seed 1 floods 11950 px; final 11974 px |
| Lab A furnished room 10 | 28 | Covered by dilated seed 23; no final zone 28 | Extracted zone 23 survives |
| NLB furnished room 55 | 83 | Covered by dilated seed 71; no final zone 83 | Extracted zone 71 survives |

Both L residual floods occur after temporary foreground vanishes. The
second output is from a *different pending seed*, not recovery of the
peer that vanished at admission. Coverage by dilation is observed in one
of the false L cases but also in both genuine controls. Do not merge just
because a peer is lost or covered. On the two L maps, seed 1's flood can
take only the remaining occupancy after seed 3's mask has been reserved;
it is not independent confirmation of a physical boundary.

With OpenCV 4.10, the traced and stock builds had byte-identical
`prediction.png` and `quality_graph.tsv` on two executions of each of
ten cases: both rotated L maps, nominal L, disconnected rooms, two
rooms, wide door, and the four named IPA controls. Trace lines are
repeatable modulo line order. As a seedless check, Lab C iteration 16 /
seed 11 includes a 2129-pixel child with zero pending seeds. The full
authored and IPA corpora were not replayed for this trace extension.

## Controlled ablation: Harris corner suppression before seed selection

As a separate diagnostic, replace the seed-stage translation unit with
`python3 quality/instrument_seed_corners.py segmentation/labelmapping.cpp labelmapping.probe.cpp`
and compile with that file in **place of** `segmentation/labelmapping.cpp`
(with the original `segmentation` include directory). Set
`MAPANNOTATOR_DISABLE_CORNER_PROBE=1` for the candidate and leave it unset
for the control. The switch bypasses only the call that paints small
circles around Harris corners before the seed distance transform. It does
not change the occupancy mask used for partition/room output, aligner,
dilation, fallback, references, or any deployed option.
On the ten replay cases, the switch-off build is byte-identical to stock
for label rasters and graphs on both runs.

| Case | Stock mIoU / zones | No circles mIoU / zones |
|---|---:|---:|
| L +17° | .54222 / 2 | .98846 / 1 |
| L −32° | .65155 / 2 | .98824 / 1 |
| Furnished office at half raster scale (2 reference rooms) | .80366 / 5 | .25870 / 1 |
| Lab A furnished | .54888 / 34 | .54187 / 46 |
| NLB furnished | .75269 / 54 | .72636 / 50 |
| Lab C | .08068 / 19 | .07695 / 17 |
| Office I furnished | .88959 / 32 | .90239 / 31 |

Across the 32 authored maps, mean mIoU rises .927067 → .937405 and
room-only gates 17 → 21, but the half-scale office merges its two actual
rooms and adds a miss (0 → 1). Lab A adds two misses, NLB and Lab C each
add one. The tests are repeated on the same cases, not held-out evidence
of a deployable change. The score is not strict portal acceptance.

The recovery paths differ: +17° now falls back to one flood from seed 1;
−32° extracts one early area (iteration 8), then seed 1 is blocked.
Both finish with only one zone. Turning off the corner circles is
therefore a causal intervention on these two examples, **not a general
fix**. Next compare the precursor peak clusters and seed admission at
matched room interiors across raster scales (especially the failing
furnished office), then test a scale/geometry-aware criterion without
tuning it to L-room angles. No defaults are changed here.
