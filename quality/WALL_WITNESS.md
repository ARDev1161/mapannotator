# Local opening witness on original occupancy

This is an evaluator-only probe, not a segmentation option. It does not
change room labels, public API, defaults, navigation graphs, or references.
It follows the failed screen in [SEAM_GEOMETRY.md](SEAM_GEOMETRY.md).

## What the signal means

For each predicted pair flagged by the previous screen (plus all direct
seams touching named control rooms), search their original known-free
four-face seam. Starting at each face midpoint, cast opposing rays at
15-degree steps. A candidate is at most 1.40 m wide; its first blocked
cell on **both** sides must be occupied, not unknown or outside the map.
At least 75% of each 0.30 m run beyond the endpoint must also be occupied.
On transects 0.40 m on both sides, there must be at least 0.15 m (and two
pixels) more free width. Near the cut center these same two sides must
lie in the two predicted labels. This defines a local geometry feature,
not a structural-wall classifier: aligned furniture may look identical.
IPA scaling uses the importer's unverified 0.05 m/pixel assumption.

For the candidate with greatest bilateral widening (then shortest width),
remove the cut on a copy and test the same two side samples using
4-connected original known free space. `single_cut_separates` proves only
that those samples disconnect in that grid. `alternate_route` deliberately
does not distinguish a second door, a circuit through other rooms, or
an invalid cut. `disconnected_before_cut` does not attribute an existing
disconnect to this cut. `no_local_witness` means the fixed sampling scheme
found no qualifying candidate, not that the rooms are the same. Raw-space
shape, not a door annotation, is the only input to the witness.

The optional *analysis reported in the JSON* asks what would happen if the
previous merge screen were applied only when our witness is absent. This
occurs on a temporary label copy after the CLI run. The evidence JSON does
not affect decisions in MapAnnotator. Even a perfect local topological
signal cannot distinguish two annotations that assign different semantics
to the same occupancy and predicted rooms (see the controlled unit test).

## Replay

Build the exact instrumented `e27fbcdf7cf25dfcc3a47629d65d3fc9c9f560ff` CLI
and import pinned IPA as documented in
[ROTATED_ROOM_DIAGNOSTICS.md](ROTATED_ROOM_DIAGNOSTICS.md). Evaluate unchanged
maps with `quality/evaluate.py`, then run:

```sh
python3 -m unittest discover -s quality -p 'test_*.py'
python3 quality/wall_witness.py <dataset-root> <results-root> <case> [<case> ...]
```

Use case paths relative to the dataset root. The CLI writes one JSON row
per case, including the fired cut coordinates, widths, topology, and
reference-relative room changes for the hypothetical merge. It fails if
a listed case has no prediction. Do not treat this report as portal or
robot acceptance.

Cases used: all 32 existing synthetic layouts; four named late room
controls (Lab A furnished, Lab A furnished/trashbins, NLB furnished, NLB
furnished/trashbins); the exact 14 prior IPA cases selected in
[SEAM_GEOMETRY.md](SEAM_GEOMETRY.md); and all 15 valid maps from four
previously untested IPA filename families, `lab_b_scan`, `lab_intel`,
`office_d`, and `office_i`. Family grouping avoids calling a differently
furnished variant of a prior map a new independent floor plan; within a
family, variants are correlated. Geometry candidate constants were fixed
before replaying those floor-plan families.

## Result: reject the absence-based gate

Rebuilt the pinned instrumented CLI using OpenCV 4.10, then ran the
unchanged quality evaluator twice per map. All 65 maps produced valid
outputs; this is **execution success, not a quality pass**. Python quality
suite: 22 tests, including six focused witness tests.

| Replay group | Maps | mIoU up / down / unchanged under hypothetical merges |
| --- | ---: | ---: |
| Original synthetic | 32 | 3 / 1 / 28 |
| Late room controls | 4 | 0 / 2 / 2 |
| Prior IPA holdouts, now regression vetoes | 14 | 3 / 4 / 7 |
| Fresh IPA family holdouts | 15 | 2 / 2 / 11 |

All 34 previously flagged map/pair instances had no witness, so adding
this gate did not veto **any** of the previous screen's merges.
The rotated L rooms made the same synthetic gains as before:
+17° .542217→.988456 and −32° .651553→.988236. But the same absence
on `lab_c_scan` lets predicted labels 13/23 merge: reference room 86
falls from .520925 to zero and missed rooms increase 134→135.
All targeted seams touching genuine late Lab A #10 or NLB #55 also have
no witness, even though the previous screen does not merge those rooms.
The two other, unrelated room-quality regressions on the Lab A maps remain.

Most importantly, the fresh family holdouts expose a much larger
regression. In `office_i_furnitures`, mIoU falls .889588→.752416,
missed rooms rise 1→5, and reference rooms 16/18/19 fall from about
.86 IoU to zero. The correlated trashbin variant behaves almost
identically; this is one floor plan and two map variants, not two
independent failures. Six absent-witness candidates are merged in each:
(8,21), (8,34), (8,37), (8,39), (8,40), (51,52).

A positive cross-check on the actual synthetic `narrow_door` prediction
(`audit_pair(raw, pred, (1, 2), 0.05)`) reports a 0.425 m candidate and
`single_cut_separates`; the wider `two_rooms` and `wide_door`
controls do not meet the narrow-witness rule. The controlled two-opening
unit test reports `alternate_route`, not “no door”. These checks show the
signal can fire, but that its absence is not a valid basis for merging.
Do not promote it to production, broaden its range based on these holdouts,
or infer physical portals from this report.
