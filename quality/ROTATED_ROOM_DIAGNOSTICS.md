# Rotated rooms: late isolation diagnostic

Base: `e27fbcdf7cf25dfcc3a47629d65d3fc9c9f560ff` (#19), CLI with OpenCV 4.10. This is an evidence-only note. It does not change the algorithm, configuration defaults, transform, evaluation thresholds, or reference labels.

## What causes the false split

The authored L shape is one room. Unrotated, three seeds survive initialization but none isolate before the iteration-42 stall; fallback returns one room (IoU 1.0). At +17°, four seeds survive. Seed 3 becomes isolated after 33 erosions (3,531 pixels before dilation) and the remaining iterated free space disappears at zero-based iteration 36. At −32°, three seeds survive and seed 3 isolates after 31 erosions (5,059 pixels). In both rotated cases the algorithm treats a lobe in the same room as a separate room.

| Map | Default 50 iterations: mIoU / zones | Diagnostic limit 30: mIoU / zones |
| --- | ---: | ---: |
| L, +17° | 0.54222 / 2 | 0.98846 / 1 |
| L, −32° | 0.65155 / 2 | 0.98824 / 1 |
| L, unrotated | 1.00000 / 1 | 1.00000 / 1 |

The cap leaves the inputs, angle, initial seeds, threshold, and remaining fallback untouched. It is a causal intervention, **not a default to ship**. The −32° restored raster still contains one disconnected predicted label under the evaluator's four-neighbor diagnostic. The 32 original synthetic cases improved from 0.927067 to 0.955783 mean mIoU; strict room-only gate (including exact zone count) 17/32 → 20/32. The 18 new-angle controls (−26°, +11°, +23° across apartment, furnished office, L, office corridor, T junction, warehouse columns) averaged 0.933602 → 0.937460, with the same 6/18 strict room-only passes. Neither suite had a case regress in mIoU, minimum room IoU, coverage, or adjacency proxy. The latter is not physical portal acceptance.

## Independent negative control: genuine rooms need later iterations

IPA revision `986c18384ed884dadd3bc857cd0c47c13b7d4716`; importer found 78 pairs and quarantined the known shape-mismatched borrowed `lab_b_scan_furnitures_trashbins` reference. These are instances of failures, not a claim that the full IPA suite passes or that its separator annotations measure physical portals.

| IPA case | Mean room IoU, 50 → 30 | Reference room IoU, 50 → 30 |
| --- | ---: | ---: |
| lab_a_scan_furnitures | 0.548884 → 0.525468 | #10: 0.97762 → 0 |
| lab_a_scan_furnitures_trashbins | 0.545150 → 0.521900 | #10: 0.970 → 0 |
| NLB_furnitures | 0.752693 → 0.739316 | #55: 0.805 → 0 |
| NLB_furnitures_trashbins | 0.746426 → 0.733168 | #55: 0.798 → 0 |

Stock trace matched `lab_a_scan_furnitures` reference #10 to seed 23, isolated at iteration 31 (10,288 px before dilation), and `NLB_furnitures` reference #55 to seed 71, isolated at iteration 49 (2,163 px). A false L split and a genuine IPA split therefore can both happen at iteration 31.

In a rectangular control with a 2.4 m opening at 0.025 m/px and +17° rotation, stock isolated both genuine rooms at iteration 36; fallback preserved them under the cap in that particular geometry. Thus that control alone would have missed the IPA regression. A global pixel iteration cap is neither a semantic room criterion nor scale independent.

## Two independent confounders

* The production Gaussian input is `CV_8U` with values `{0,1}`. The blur quantizes before `threshold`, so all allowed thresholds `[0,1)` have equivalent output for fixed sigma and input. On the +17° L, .01/.25/.5/.75/.99 produced identical PNG and graph hashes. Converting a temporary blur input to `CV_32F`, thresholding, and quantizing the binary output back to `CV_8U` makes the setting operative, but at the stock .5 it still isolated the same seed at the same iteration and reduced the L's +17° score from 0.54222 to 0.53812. Across the original 32 cases mean room IoU changed 0.927067 → 0.926969 and strict room-only gate stayed 17/32. Do not conflate that config bug with the rotation failure.
* OpenCV 5.1 Hough replay with the checked-in parameters found four equal maxima for every one of the eight existing rotated variants: `{-19,-18,-17,-16}` for +17° and `{30,31,32,33}` for −32°. The production linear scan updates only for `>`, so it can take the first edge of the plateau rather than its center. This explains the observed alignment estimate, not whether a late split is valid. Do not substitute a global angle correction for room evidence.

## Reproduce the iteration A/B

From the pinned base checkout, with CMake, OpenCV and yaml-cpp development headers and Python NumPy/SciPy/OpenCV installed:

```sh
work=$(mktemp -d)
git archive e27fbcdf7cf25dfcc3a47629d65d3fc9c9f560ff | tar -x -C "$work" -f -
python3 quality/instrument.py main.cpp "$work/main.cpp"
cmake -S "$work" -B "$work/build" -DMAPANNOTATOR_BUILD_ROS2=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/build" -j2
python3 quality/datasets.py "$work/stock"

# Generated config has map metadata only. Add the diagnostic setting to its copy.
cp -a "$work/stock" "$work/cap"
find "$work/cap" -name input.yaml -exec sh -c 'for f do printf "segmentation:\n  max_iter: 30\n" >> "$f"; done' sh {} +
for mode in stock cap; do
  python3 quality/evaluate.py --binary "$work/build/mapannotator" \
    --dataset "$work/$mode" --out "$work/result-$mode"
done
```

For IPA, clone the public `ipa320/ipa_coverage_planning` repository, check out the recorded revision, and add `--ipa <checkout> --revision 986c18384ed884dadd3bc857cd0c47c13b7d4716` at dataset generation. Both runs produce per-case `metrics.json`, original-coordinate masks, graph TSV and stderr. To record the isolation event, log `iter + 1`, each extracted `z.label`, and `cv::countNonZero(z.mask)` immediately before dilation in `segmentByGaussianThreshold` in the temporary build only.

Next: distinguish a lobe disconnected only by aggressive shrinking from a genuinely separate room using evidence at the original-scale junction, then require both the rotated L and the IPA reference-room retention controls before selecting a change.
