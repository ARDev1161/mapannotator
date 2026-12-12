# Room segmentation: audit of wall continuity at actual label seams

Diagnostics only, on top of #36 (`d67fb49e0a387552e62703230647261bc180edce`). The observer CLI was rebuilt with Debian OpenCV 4.10 and replayed on all 110 cases; all original-grid arrays matched the pinned archived default labels. Same synthetic/IPA ZIP IDs, SHA-256 and IPA revision as [the extraction audit](LATE_ROOM_SADDLE_AUDIT.md). No product, requirements, reference, door, or graph changes.

## Hypothesis and measurement

Does the actual output interface (rather than a path joining proposed markers) point into longitudinal occupied-wall support? Index all original-grid four-neighbor edge midpoints between nonzero distinct predicted labels. Fit one principal axis per pair, abstaining below three edges, a 0.15 m projected span, or a 3:1 principal standard deviation ratio. At each end, follow the fitted seam axis outward in a strip of nominal half-width 0.10 m, rounded out to pixels. Search for the first occupied station within 0.20 m. If found, count the fraction of occupied stations along the following roughly 0.25 m including the hit. An occupied station has at least one strip sample <=64; >=254 indicates measured free. An all-unknown station in the scored strip (including out-of-image) makes that endpoint unmeasured. This is an occupancy fraction, not proof of a single connected wall. Flag a candidate only if both endpoints can be measured and both scores are below .75. These constants define one screen, not a threshold sweep.

Hypothesis tested separately for all edges, edges eligible under #36's late criterion, and those additionally selected by both #36 marker grids. Compare the 85%-of-entire-label purity against references **after** measuring features, preserving the unknown class. Each A/B joins all flagged pairs transitively by a deterministic label remap and scores the complete ground truth, including small IPA labels. Single-pixel labels are not assumed to be physically valid rooms; none were removed. Grouped variants are correlated, not independent replications.

## Edge results

Each reference class below is **eligible / measurable / flagged**.

| Corpus / screen | Same reference | Distinct references | Unknown |
|---|---:|---:|---:|
| Authored / all | 32 / 23 / 2 | 81 / 77 / 1 | 14 / 5 / 1 |
| IPA / all | 143 / 19 / 9 | 1305 / 693 / 217 | 1184 / 506 / 159 |
| Authored / late (also two-grid) | 6 / 2 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| IPA / late | 21 / 6 / 4 | 74 / 37 / 11 | 84 / 19 / 4 |
| IPA / late + both grids | 18 / 6 / 4 | 15 / 1 / 0 | 20 / 3 / 2 |

Both rotated L candidates abstain: their measured seams have 698 and 310 edge steps and principal ratios 1.73 and 2.21 respectively. The two-grid combination avoids all 15 known negatives on this corpus, but **only one** of those seams is measurable. All four high-purity positives are variants of Office B reference #6; two unknown positives are variants of Lab A #10 with a mixed label. Neither is independent evidence that it can fix the L cases or safely generalize. The late-only screen still mistakes actual Lab A room #10 versus room #1 (labels 1 and 23) for a merge candidate, with endpoint support .33/.33. It also breaks both passing furnished Office F variants.

## Room-only counterfactual A/B

No branches alter or regenerate masks from the core; B is strictly an offline counterfactual remap of A. The nonzero support mask is invariant and overlap is zero in this single-label representation. The two pinned archive repeats agree on all 110 maps; applying the same remaps with reversed pair order reproduced every B label array from the second archive repeat.

| Corpus / arm | Strict gate | Mean map mIoU | Misses | Split excess | Merge excess | Changed maps |
|---|---:|---:|---:|---:|---:|---:|
| Authored baseline | 17/32 | .927066 | 0 | 17 | 0 | 0 |
| Authored all | 17/32 | .919722 | 1 | 17 | 1 | 3 |
| Authored late, or late + both | 17/32 | .927066 | 0 | 17 | 0 | 0 |
| IPA baseline | 4/78 | .659505 | 3649 | 356 | 913 | 0 |
| IPA all | 0/78 | .529178 | 3960 | 333 | 1222 | 70 |
| IPA late | 2/78 | .654714 | 3662 | 352 | 926 | 13 |
| IPA late + both | 4/78 | .659715 | 3649 | 352 | 913 | 6 |

The unchanged authored pass count conceals a real regression: rotated Office Corridor –32° mIoU .98053 → .74543 and one new missed room. The combined two-grid result moves no strict gate, leaves both original targets unresolved and has very sparse independent coverage. **Do not implement a merge rule from this screen.**

## Next causal target, not another seam threshold

Office G's imported reference region #19 has 71,935–76,407 pixels across all four variants and is fully covered, but every pixel is assigned to one output label that also contains >207,000 pixels of distinct reference #2. #19's matched IoU is zero in all four cases (best individual overlap before one-to-one assignment is only .202–.262). Thus the problem is a stable large merge, not loss of free-space coverage, an isolated pixel label, or an already-existing seam. In the observer trace, 4 (without furniture) or 6 (with furniture) markers project into #19, all reach singleton restoration, and none appear in the final label list. Use this room as a fixed diagnostic control: capture the incumbent owner before fallback, area available immediately after singleton restoration and nearest-zone attachment, and identity of the subsequent reassignment winner. Branch on the earliest loss: if the incumbent already occupies the room, test a controlled competing marker *before* reservation without changing global thresholds; if a legitimate region survives attachment, instrument the rejection instead. Keep both genuine late rooms (Lab A and NLB) and both rotated L splits as controls. This is a next measurement, not a claimed fix.

## Reproduction

Build and run the observer according to [#36](LATE_ROOM_SADDLE_AUDIT.md), with no targeted label withholding. Then:

```sh
python3 quality/seam.py ARCHIVES /tmp/room-seams.json --trace TRACE
python3 quality/seam_ab.py ARCHIVES /tmp/room-seams.json /tmp/room-seam-ab.json --trace TRACE
PYTHONPATH=quality python3 -m unittest discover -s quality -p 'test_*.py'
```

Feature JSON SHA-256 (two identical independent passes):
`54578b09a2fa5abd400cc37c3ab71b1f56068017acd68cffe09863675c9c9dd1`.
A/B JSON SHA-256:
`7e3fe4d87bdf0279a90114324def898bce772e5d6a148c2db27dedb42dd98d10`.
