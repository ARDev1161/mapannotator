# Why an initially valid seed disappears

This is a diagnostic-only follow-up to [seed-cluster A/B](SEED_PEAK_AB.md).
The product algorithm and every reference mask are unchanged. The build base
is `3261e52b7391490b99ccfe8c2a8cf99c2dec3ecc`; the product sources are
unchanged since #19. Tests use the actual C++17 CLI with OpenCV 4.10.
IPA revision `986c18384ed884dadd3bc857cd0c47c13b7d4716`; no resizing of
unmatched reference rasters. IPA resolution is the dataset's assumption,
not measured ground truth for real robot clearance.

## Evidence at the decisive iteration

The trace distinguishes the mask immediately after erosion from the
thresholded Gaussian mask and checks if dilation reserves the vanished
peer's position. Counts are observations, not independent maps or room labels.

| Case | Iteration and peer | Post-erosion | After blur |
|---|---|---|---|
| +17° single L | 33 / 2 | survives | gone |
| −32° single L | 31 / 2 | survives | gone |
| Lab A furnished, genuine room 10 | 31 / 28 | survives | gone |
| NLB furnished, genuine room 55 | 49 / 83 | gone | gone |
| Coarse furnished office, Harris off + same-cluster repair | 4 / 2 | gone | gone |

In the coarse office right after repair, seed 1 back-projects to raw pixel
(45,10), estimated clearance 0.10 m; seed 2 to (81,66), 0.40 m.
At iteration 4 seed 1's restored mask reserves seed 2. The two original
positions share a free component; seed 1 is not on the 0.30 m clearance
mask, so there is no valid pair of distinct clearance components. A missing
clearance label is unknown, not proof of another room.
Across 32 authored baseline cases, 114 first-loss events have support
after erosion and lose it in Gaussian thresholding; 53 lack erosion support.
This is a stage-local observation, not a semantic rule.

## Fixed diagnostic changes, none suitable as a default

- **Distinct original components guard.** Only defer a reservation when both
  projected anchors have positive, distinct components on original known
  free space or on its fixed 0.30 m cell-center distance screen. This is
  coarse evidence, not a portal/footprint certification. All 13 primary
  cases are byte-identical with and without this guard; on five more IPA
  maps it changes only furnished Office F: .960→.943, 27→28 labels for
  27 reference rooms. It does not recover the coarse office or rotated L.
- **Pre-blur connected peer veto.** Require that the selected seed and lost
  peer still share the same eroded component, and that the candidate's
  dilation would reserve the peer. The +17° L improves .542→.988 (2→1
  labels); the −32° L does not change because the eventual spurious
  fallback label is not caught by the same reservation event. Office
  Corridor goes from six to eight labels for six rooms; held-out furnished
  Office F drops .960→.942 and gains two extra labels. Lab A room 10 still
  exists but drops .978→.965. Across 32 authored maps, mean mIoU increases
  .927067→.943097 while room-only gates regress 17→15. Do not ship.
- **Zero border at iteration erosion only.** Force occupied padding outside
  the cropped mask. On 32 authored cases mean mIoU .927067→.856508,
  room-only gates 17→15. The repaired coarse office remains .259/one
  output; this is not sufficient.
- **Explicit one-cell wall padding around the seed distance transform only.**
  This fixes furnished office at nominal resolution (.617→.996, 7→2)
  and with noise (.783→.996, 5→2), but collapses the coarse map to one
  zone (.804→.259, one real room missed). The rotated rooms remain split.
  Across 32 authored maps .927067→.933846, room-only gates 17→19; reject
  the change as a default. On furnished NLB the individual room 55 improves
  .805→.985 but map-wide mIoU .753→.725, with one additional miss.

Do not trade fine-grid success for loss of coarse rooms. Padding changes
where peaks appear; selective original-geometry support and when anchors
are admitted need separate tests. Same connected component at a fixed
clearance cannot distinguish two rooms with a wide passage from one
articulated room. The next comparison should use independently authored
wide-door vs inside-corner fixtures, and measure local bottlenecks and
side support without a global room width assumption.

## Replay

First produce the ordinary temporary instrumented CLI:
`python quality/instrument.py main.cpp /tmp/cli.cpp`. For the marker
experiments generate the no-Harris switch with `instrument_seed_corners.py`,
then the temporary peak-trace sources with `instrument_seed_peaks.py`, then
append the same-cluster repair switch via `instrument_seed_repair_probe.py`.
Generate the support copies:

```sh
python quality/instrument_seed_support.py /tmp/cli.cpp map_processing.cpp \
    /tmp/cli-support.cpp /tmp/seg-support.cpp \
    --seed-source /tmp/markers-repair.cpp --seed-out /tmp/markers-support.cpp
```

Compile these in place of the CLI, segmenter and marker translation units;
keep all other sources and compiler settings unchanged. For the stock
comparator use the ordinarily instrumented CLI with unmodified marker and
segmenter sources. Defaults of the generated probe are observation only.
One flag at a time enables the distinct component guard
(`MAPANNOTATOR_SUPPORT_GUARD=1`), pre-blur veto
(`MAPANNOTATOR_SUPPORT_BLUR_VETO=1`), zero erosion border
(`MAPANNOTATOR_SUPPORT_ZERO_BORDER=1`), or seed transform padding
(`MAPANNOTATOR_SUPPORT_PAD_SEED_DISTANCE=1`). The coarse repair control
uses `MAPANNOTATOR_DISABLE_CORNER_PROBE=1 MAPANNOTATOR_REPAIR_MARKER_PROBE=1`.

Run `quality/evaluate.py --binary ... --dataset ... --out ... --repeat 2`
and `python quality/check_seed_support.py BEFORE AFTER`. Checked
observational masks and emitted graph TSV bytes match the ordinary CLI
for all 32 authored plus 10 IPA cases, and both repetitions agree on
trace records. Room-only metrics do not certify the passage graph.
