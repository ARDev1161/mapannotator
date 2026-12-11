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
