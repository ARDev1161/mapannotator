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

### Connected large-map stress benchmark (Linux)

Generate the same repeated Office G occupancy grid used for memory profiling
from the pinned IPA map (or its `dataset/ipa/office_g/input.pgm` copy):

```sh
python3 quality/mosaic_benchmark.py generate dataset/ipa/office_g/input.pgm mosaic10
python3 quality/mosaic_benchmark.py run build/mapannotator mosaic10 bench-current
```

The default 10-by-10 fixture is 21,140 by 23,780 pixels at 0.05 m/pixel.
The tile entrances are connected by a common corridor network. The PGM is
streamed to disk, and `fixture.json` records its SHA-256 and dimensions.
The benchmark disables both diagnostic outputs and alignment (the normal ROS
default), uses one CPU, and records total CPU time, maximum RSS and the
PDDL SHA-256. Use `--alignment` to explicitly exercise the optional Hough
alignment stage. For comparison, run both builds on the same host against
the same fixture, without overlapping benchmark runs; `--repeats 1` on
generation creates a smaller smoke fixture. The process is limited to
5 GiB address space and 240 CPU seconds by default (configurable).


### Structural type accuracy
The authored synthetic fixtures have independently specified major types
in their metadata. Use `python3 quality/zone_type_metrics.py --dataset
dataset/synthetic --results results --out results/zone_types.json` after
the instrumented quality run. Unique matches must have IoU > 0.5. Report
matched accuracy, unmatched references and end-to-end accuracy separately.
The IPA room-instance references are not function-labelled; they remain
segmentation regression tests, not kitchen/bedroom classification evidence.
Specific geometry classes, ambiguous rooms, rotated frames and rule
dependencies are additionally checked by `test_geometric_zone_types`.
