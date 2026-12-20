# Room segmentation quality bench

A test-only port of the independent fixtures, labels and evaluator from
[PR #15](https://github.com/ARDev1161/mapannotator/pull/15). No CLI, ROS,
segmentation, tuning, defaults or graph code is changed. The stock CLI builds
first; the evaluator instruments a separate build to read the masks that the
CLI actually produced. Label images are returned to original input coordinates.
Ground truth never enters the CLI. This does not test ROS/runtime behavior.

## Corpus and results

- 32 synthetic maps/variants from editable `layouts.json` (see `reference_gallery.svg`).
- 78 aligned input/reference pairs from upstream IPA, pinned at
  `986c18384ed884dadd3bc857cd0c47c13b7d4716`. The importer records its
  provenance and excludes the one borrowed reference with incompatible size
  without resizing it. Published separator labels are imperfect; 0.05 m/pixel is
  provisional. The external dataset is not stored in this repository.
- Open the CI artifact's `results/index.html` for per-map input, reference,
  prediction and errors; `summary.csv` and `room_gate.json` contain metrics.
  Predicted zone count is not the number of correctly matched rooms.

## Gates

The room acceptance criteria are all per map: mean room IoU ≥0.90, minimum
individual room IoU ≥0.75, coverage ≥0.98, exact zone count, zero missed
rooms, splits, merges and overlapping pixels, and identical repeated masks.
Unmatched rooms have IoU zero; a match below 0.50 is counted as missed.
A split/merge contribution covers at least 5% of the reference room.
The floor topology, not mean IoU alone, determines acceptance. Graph metrics
are included in the historical evaluator for reference, not as a room gate.

The defaults report strict quality failures and fail on incomplete execution,
non-repeatable masks or changed masks in test-only ports. Strict room quality
can be selected explicitly for acceptance; existing main is not yet at that
bar. For test-only changes GitHub compares the exact labels against a separate
instrumented build of the pinned main, using identical inputs and the same
runner. Development changes to product files are reported without requiring
byte-identical masks to main. This permits future backed improvements rather
than silently treating a different mask as either a fix or a regression.

Reference: Bormann et al., Room Segmentation: Survey, Implementation, and Analysis
(ICRA 2016). Upstream: https://github.com/ipa320/ipa_coverage_planning

### Reliability of IPA reference labels

The original component import can split specks in the *reference* into labels:
`lab_ipa` has 279 components, 243 of which are only 1–4 pixels. That is not
279 rooms. All 19 variants of the five audited references are held out of
quality scoring pending a validated room annotation. They remain in the
110-map execution/parity corpus and are shown as raw diagnostics. The remaining
IPA references are still provisional; do not optimize or claim room correctness
from them alone. The hold applies only to reference metrics, not to the input
map, segmentation, or the recorded prediction.

## Narrow port from main

CI compares native outputs against the pinned main commit for all 78 IPA
and 32 synthetic maps. The independent comparison checks original-coordinate
labels, aligned labels and preprocessing on both runs. The only expected mask
change is the `single_room` synthetic fixture: one fully observed, walled
rectangle, with no stock seed, must recover exactly its reference room.
`port-comparison.csv` records each unchanged, recovered or regressed map.
Input validation, crop-frame coordinates and room recovery are separate commits.
The broader PR's crop, seed selection, Gaussian growth, merge and graph rules
are not included. The mask gate does not measure every aspect of ROS/PDDL.
