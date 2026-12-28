# Geometric zone classification: initial evaluation

Baseline: `9fa853fc39548bef2f8664d31b198b560cf32fd4`.
Classification happens after RLE segmentation and measured graph construction.
No new raster, model, or dependency is required.

## Structural classes

- A doorway zone needs two different neighbours, two physical openings and
  separated opening centres; an isolated room is not a doorway.
- A corridor needs a narrow elongated shape and distribution of observed
  openings. A long dead-end passage with a nearly full-width entry is possible.
- A narrow connector is a smaller transverse width, not just a small doorway.
- A hall distributes access to multiple substantial adjacent spaces; tiny
  fragments alone are insufficient. A large wide space can be OpenSpace.
- Other nonempty zones remain Room by default. Specific room uses and
  transitional facilities require external evidence and remain available for
  manual annotation. The type registry and numeric IDs are unchanged.

The rules are configurable in `config/rules.yaml`. Rule names referenced
inside expressions are evaluated as predicates before use, regardless of
their selection priority; cyclic dependencies are invalid.

## Evaluation (local x86-64, single frozen segmentation)

The 32 pre-existing authored synthetic fixtures have 110 major-type reference
instances. An IoU > 0.5 permits a unique segmentation-to-reference match.
109 were matched in both versions, one unmatched. The synthetic corpus was
used to develop the rules, so the result is a regression check, not a
held-out estimate of performance in previously unseen buildings.

| Reference major type | Main correct | Candidate correct | Matched |
|---|---:|---:|---:|
| Room | 89 | 94 | 94 |
| Passage | 14 | 14 | 14 |
| OpenSpace | 0 | 1 | 1 |
| Total | 103 | 109 | 109 |

Matched accuracy: 94.50% → 100%. Including the unmatched reference:
103/110 → 109/110. No previously correct matched reference regressed.
The first candidate incorrectly called six furnished-room fragments
halls and missed one terminal corridor; requiring substantial adjacent
spaces and a broad single entry for the terminal case corrected these.

All 150 segmentation inputs (32 synthetic, 78 IPA, 40 paper benchmark maps)
had identical original/aligned label images, preprocessing, numeric zone IDs,
centroid and area values, and individual measured graph edges. Of 3465
zones, 2882 changed type (predominantly removing unsupported fine-grained
functional guesses). Existing manual type values and stable identifiers remain
supported. The PDDL class predicates and legacy non-tracking name prefixes
intentionally change with the assigned type.

The graph fixture tests exercise 11 independently described layouts in two
world orientations, as well as forward-referenced rules, repeated evaluation,
and cycle rejection. These verify specific structural cases but not the
accuracy of inferred kitchen/office/bedroom labels. Real-world semantic
ground truth and sensor/object fusion remain future work. IPA references
specify room instances, not room uses; do not treat their type distribution
as objective semantic accuracy.

## Cost on ordinary maps
Paired native Release executions on the same x86-64 CPU, alternating base
and candidate on 150 maps (600 processes, one at a time). Both versions used
the same inputs, library builds and diagnostics settings.

| Diagnostics | Metric | Main | Candidate |
|---|---|---:|---:|
| off | total CPU seconds | 12.097 | 12.079 |
| off | median CPU ms | 62.93 | 61.41 |
| off | maximum RSS MiB | 47.93 | 48.00 |
| on | total CPU seconds | 15.657 | 15.406 |
| on | median CPU ms | 86.26 | 87.48 |
| on | maximum RSS MiB | 80.50 | 80.66 |

These small CPU differences are not evidence of a universal speedup; the
classifier adds no measurable material overhead in this run.
