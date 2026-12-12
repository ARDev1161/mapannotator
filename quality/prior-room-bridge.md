# Detached room boundaries that meet an already isolated zone

This only changes explicit `segmentation.supported_fallback_rays: true`.
No original occupancy, seed, reference PNG or label ID is edited. ROS and
the omitted/false CLI setting retain the legacy behavior.

## Measured mechanism

At the pinned IPA revision `986c18384ed884dadd3bc857cd0c47c13b7d4716`,
room 4 at Office E loses its label in the original opt-in. It is taken by
earlier fallback seed 16, leaving seed 19 unavailable, not missed by
centroid detection. In the aligned/cropped diagnostic frame, both affected
Office E variants share component 13 (598 pixels; principal extents about
2.59 m × 3.03 m at the assumed evaluation scale). The component is too
compact for the slenderness rule and too short for the 4 m assembly rule.
Its Hough segment (178,281)→(199,222) has adequate local straight support.
Ray 17 starts at (200,221) and in legacy draws eight cells. It meets the
edge occupied by an already isolated region; it does not need to shoot
unbounded through free space. Keeping just this dropped ray in a temporary
instrumented build restored the pre-opt-in room IoU in both affected
variants; only two pixels differ from the legacy raster. Its prediction
is byte-identical to the implemented candidate. This counterfactual
changes neither input maps nor reference labels.

The candidate tests existing Hough evidence (line length ≥2 m), an actual
free-space crossing, and the same rounded raster steps along at most
0.5 m from the ray origin (and within the existing cap). The probe has to
reach occupied **already segmented free space**, not another obstacle.
It then caps the ray at that boundary. A Hough line alone cannot rescue a
ray. Earlier isolated masks can themselves be wrong, so this is scoped
evidence rather than a universal room-boundary rule.

## Reproduce

Use the archived, separately pinned reference data from quality run
48717853088, artifacts 16488986458 (32 authored) and 16489782120 (78 IPA).
IPA resolution is assumed by the existing import and not newly calibrated.
Build the quality CLI per `.github/workflows/segmentation-quality.yml`
using `quality/instrument.py` in an isolated source checkout, not a modified
algorithm. Run the existing source revision `1f7f800041efad4788ee84ced7f463561da4bb44`
and this revision against each archive:

```sh
python3 quality/room_wall_support_ab.py DATASET RESULTS INSTRUMENTED_CLI OUT --supported-fallback
python3 quality/check_prior_room_bridge.py INSTRUMENTED_CLI IPA_DATASET IPA_RESULTS
```

The second command is also the focused CI regression. Do not interpret
skipping it on a different upstream IPA revision as passing the Office E
regression. The four Office E versions are correlated, not independent
buildings. No room labels, including small IPA components, were removed.

## Validation on OpenCV 4.10

| Input set | Legacy | Original opt-in | Opt-in with bounded bridge |
| --- | ---: | ---: | ---: |
| 32 authored, exact repeated passes | 17/32 | 19/32 | 19/32 |
| 32 authored, mean IoU across maps | 0.927066 | 0.952141 | 0.952141 |
| 78 IPA, numerical gate before full repeatability | 4/78 | 4/78 | 4/78 |
| 78 IPA, mean IoU across maps | 0.659505 | 0.658965 | 0.659505 |
| 78 IPA, missed / split excess / merge excess | 3649 / 356 / 913 | 3651 / 356 / 915 | 3649 / 356 / 913 |

All 110 legacy outputs with the new binary matched the archived legacy
PNGs as pixel arrays. All 32 authored opt-in outputs are unchanged
compared with the previous opt-in and repeat exactly. IPA opt-in changed
three rasters out of 78, all Office E variants; only the two affected
variants changed room metrics. Room 4 in those two variants recovered
from an unmatched 0 to 0.630508 and 0.630586; this is still below the
0.75 individual-room acceptance bar. The other two Office E variants
retained their scores and all four repeated exactly. The remaining IPA
cases were not repeated. No claim of room-level quality completion.
