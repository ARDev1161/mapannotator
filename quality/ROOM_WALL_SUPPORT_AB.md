# Support for inferred boundaries in the room fallback

This is an isolated C++ experiment and an explicitly opt-in CLI candidate
in a draft branch. It does not change the deployed default or room references. It changes only which original-obstacle
endpoints are allowed to grow fallback wall rays. It does not change measured
walls, seeds, room labels, growth cleanup, or scoring. Start from exact #33
(parent code byte-identical to #19). Use the same published #19 archive
hashes and version as in `ROOM_CORPUS_AB.md`. Report original-grid room
masks; there is no new passage evaluation.

## Candidate arms

- **Anchored:** leave the old behavior for an original occupied component
  connected to the raster border, otherwise do not originate rays.
- **Paired:** additionally allow a detached endpoint to extend only toward
  an opposing, supported endpoint within 1.50 m, within 15° and 1.5 cells
  transversely. Never exceed the observed endpoint or original reach.
- **Slender:** also preserve the original ray behavior for detached
  components with a principal-axis length estimate ≥1 m and principal
  variance ratio ≥16 (equivalent to a 4:1 aspect). No raster-axis preference.
- **Assembly (exploratory):** after inspecting which real rooms the above
  arms remove, also preserve a detached component with both principal
  length estimates ≥4 m and ≥2 m, respectively. This retains large banks
  of partitions without treating small compact objects as walls. Results
  on maps used to diagnose this failure are not held-out improvement.

The rule about paired geometry only tests occupied fragments; no annotation
or recognized room identity is an input. Intentional furniture built into a
wall can still launch a ray, and a detached wall too small for any witness
can be missed. No claim of semantic separation from geometry alone.

## Results

All three initial arms, twice on each of the 32 authored maps: changed four
maps, every repeat bit-identical. Room-only gates **17/32 → 19/32**, mean
map IoU **.92707 → .95214**, split excess **17 → 9**, no new lost or
merged authored room. The furnished office yields 7→2 zones, IoU
.61725→.99995, and the enlarged 2× copy yields 5→2, .70225→.99997
(contrary to a universal cap that merged it). Noisy office improves
.78270→.91842 but still has a split. The coarse 0.5× copy worsens
.8037→.7899 with unchanged count; the rotated L rooms are not fixed.

The fixed 12-map IPA control for anchored/paired loses nine additional
reference labels: five in Lab A nominal and four in Lab A furnished.
The five nominal losses are labels 14, 16, 17, 24, 27, with 1872–2016
pixels and baseline IoU .970–.986. These are not the one-pixel reference
artifacts from #33. They occupy cells along two banks of interior
partitions, visibly detached from the exterior wall. Whole-component
slenderness also cannot recognize a branching multi-wall bank. No default
should change from these results.

Across all 78 IPA rasters (one run per candidate), slender increases
misses 3649→3671. The exploratory assembly arm restores all four tested
Lab A variants to byte-identical baseline predictions, retaining the
authored-office improvements. Two Office E variants still lose the same
room, reference label 4 (8037/8036 pixels, IoU .631→0 on both). This is a
substantial real reference region, not an importer speck. The two variants
are correlated copies, not two independent buildings. The assembly arm is
byte-identical to the original output on 72/78 maps, with unchanged room
metric on 76/78, mean map IoU .659505→.658965, and misses 3649→3651;
the count of maps meeting numerical room criteria remains 4 of 78.
No deterministic-repeat claim is made for the full IPA treatment. Do not promote the
profile to a default. Next inspect the original Office E room boundary and
compare a fresh holdout before any integration.

## Try the opt-in CLI candidate

Add to the CLI's config YAML (not a ROS parameter in this draft):

```yaml
segmentation:
  supported_fallback_rays: true
```

Run `mapannotator map.pgm profile.yaml`. Omitting the option or setting it
to false keeps the existing behavior. All 32 CLI-profile masks match the
separate assembly-instrumented masks byte-for-byte; each was repeated.
Run the instrumented CLI smoke, `quality/check_supported_fallback_rays.py`,
to confirm two repeats of off/on, identical absent/explicit-off masks, and
no losses in the focused visibly over-split synthetic office.

## Reproduce

Run `quality/test_room_wall_support.cpp` against OpenCV, and the Python
suite. For the four ablations, use the unmodified #19 source (or exact #33)
and the support header from this draft. Instrument that isolated CLI
using `quality/instrument.py`; run
`quality/instrument_room_wall_support.py INPUT_CLI map_processing.cpp
OUTDIR anchored|paired|slender|assembly`. Build each generated CLI/core
with the same unchanged library objects. Then run:
```sh
python3 quality/room_wall_support_ab.py ROOT/dataset ROOT/results /path/to/candidate OUTPUT --repeats 2
```
For the fixed real-map controls of the first two arms add `--ipa-holdout
--repeats 1`. An unmeasured deterministic repeat cannot pass the room gate.
