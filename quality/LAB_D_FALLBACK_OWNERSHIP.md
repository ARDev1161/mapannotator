# Lab D: nonlocal failure in the fallback wall extension
This is a reproduction and a causal diagnostic only, on top of
`test/room-area-wall-support-v3` at `5d3f25440864772f0a5de2515060c6e456c866b1`.
The on-disk CLI and segmenter behavior, door handling, area-first preprocessing and
reference annotations remain unchanged. Run the published area-first observer
on the sealed Lab D corpus with OpenCV 4.10.

## What changed
On `lab_d_scan_furnitures`, baseline and R3 produced the same seed coordinate
(476, 158); its transient label changed from 13 to 11. Both put 14,436 px of
reference room #59 in the same Gaussian-extracted room anchored at (515, 248).
With no fallback rays applied, the connected component at (476, 158) contains
1,275 unclaimed reference #59 px in both arms. Baseline rays cut off all 1,275;
R3 rays cut off none. Exchanging only the sealed ray mask flips 0 ↔ 1,275
in all eight combinations of initial occupancy, rays and earlier flood
reservations. The mistaken ownership is already present after flood-fill;
final clipping, geodesic growth and singleton handling do not remove it.

The missing vertical ray is emitted from (397, 381) in baseline, because Hough
found (397, 374)–(397, 381). The endpoint and local skeleton still exist in R3,
but no Hough segment was returned within 8 px of the endpoint. The nearest
changed rank pixel is about 343 px away. The nonlocal Hough result, not a
physical change around the gap, explains the lost ray in this run.

Adding only the missing 19 cells at x=397, y=382…400 to the **temporary**
R3 fallback restores #59 IoU from .7205058 to .7715888 (equal to baseline),
while processed rank stays byte-identical, map mIoU changes .0796304→.0816123
under the unchanged IPA scoring and label overlaps stay zero. This is a
coordinate-specific replay proving causality, not a general algorithm.
Plain Lab D and the trashbins variant do not lose #59 in R3: the matched
region contains 48 more reference pixels in each. Same measurement conventions
as the prior area-first report, including small reference labels.

## Reproduce the observation
Create a disposable copy of the exact source above and generate the opt-in
area-first source and CLI using [the R3 instructions](ROOM_AREA_SUPPORT_PROBE.md).
Before building the disposable observer, run:

```sh
python3 quality/instrument_lab_d_owner_trace.py \
  map_processing.cpp /tmp/map_processing_lab_d.cpp
cp /tmp/map_processing_lab_d.cpp map_processing.cpp
```

Run the resulting CLI on the same frozen furnished Lab D fixture with the
R3 observer disabled, then with `MAP_AREA_GEOMETRY_R0=1`, using **separate**
temporary output directories. Compare the emitted `TRACE target endpoint`,
`TRACE localhough`, `TRACE raypixel` and the 16-bit owner-stage images.
A third run with `MAP_AREA_GEOMETRY_R0=1 MAP_ROOM_DIAGNOSTIC_REPLAY_CUT=1`
replays the guarded 19-cell cut. This coordinate-specific flag is present
only in the generated diagnostic copy. No truth enters C++; use reference
labels only when scoring the outputs after all runs. See [exact scores](lab_d_cut_replay.json).

## Next isolated experiment
Compare deterministic local evidence for short terminal wall directions plus
a wall-hit guard, independently of whole-map Hough sampling. First try paired
fixtures with an unrelated far-away perturbation, then real held-out lab maps,
then the original 110-map assessment. Do not hardcode the cut or assume every
nearby wall end is a true room boundary.
