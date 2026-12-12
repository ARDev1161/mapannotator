# Room segmentation: corpus baseline and wall-extension ablation

Measure actual labeled room masks in original occupancy coordinates; this
study does not score or change passages. Base CLI is
`e27fbcdf7cf25dfcc3a47629d65d3fc9c9f560ff` (run 48717853088).
The source IPA reference revision inside the artifact is
`986c18384ed884dadd3bc857cd0c47c13b7d4716`. Verify artifact ZIPs:

| Artifact | SHA-256 |
|---|---|
| Synthetic 16488986458 | `638ce3b839c061a8b82d3c3c0d81d1f7279d0c524c869ad93283e7d5756d6d50` |
| IPA 16489782120 | `c7173c3ed03ba0899b787716115e5acd321c56a61cd2b3c4c0131ba95ede9956` |

## Baseline: do not confuse raster components with verified rooms

| Corpus | Strict room-only map gates | Mean map mIoU | Missed labels | Split / merge excess |
|---|---:|---:|---:|---:|
| Authored | 17/32 | .9271 | 0 | 17 / 0 |
| IPA (as imported) | 4/78 | .6595 | 3649 | 356 / 913 |

The IPA importer creates one label per connected white component of an
external separator raster and masks out non-white acquisition pixels. Counting
all its labels as rooms is not warranted: **2265 missed labels occupy exactly
one pixel each**, and another 1077 missed labels have 2–100 pixels. Lab IPA
nominal has 279 imported labels, 199 occupying one pixel; Freiburg101 nominal
has 181 labels, 92 occupying one pixel. At the assumed 0.05 m/pixel a one-pixel
label covers 0.0025 m². These labels are not independently validated room
instances. Do not call all 3649 algorithm failures, or automatically discard
any label solely by area. There are still **307 misses among 2193 labels over
100 pixels**, as well as evident authored-room segmentation failures. Every
reference pixel and label was retained, and no gate was relaxed. The area
strata are a separate diagnostic, not a claim that bigger labels are all real
rooms or that the dataset passed.

## Single isolated C++ fallback experiment

Keep the exact seeds, morphology, ranking, cleanup, and scoring. In a
temporary C++ build cap each existing synthetic wall extension at 1.25 m
(fixed before running comparisons). This is a diagnostic, not a proposed
default or a source change.

All 32 authored maps replayed twice in both arms with identical repeats.
Bounded extension removes major over-segmentation on the nominal furnished
office (seven output zones → two, IoU .6172 → .99995) and helps its noise
variant (.7827 → .9184). But the same change merges real rooms on the large
scale furnished office (.7022 → .2565), office corridor (.9930 → .7528)
and wide-aperture two-room layout (1.000 → .250). Misses 0→3, splits 17→9,
merges 0→3, equal-count strict maps 17/32→16/32, mean map mIoU .9271→.8979.
The rotated L cases did not materially improve. In a single paired C++ pass
on each of the 78 IPA maps, means .6595→.6478, misses 3649→3684 (307→342
for labels over 100 pixels), splits 356→373 and merges 913→964. Both arms
satisfy the numerical room/count criteria on the same count of four maps;
repeatability was not measured for the IPA cap arm. The locally rebuilt
baseline predictions are byte-identical to the CI PNGs on all 110 maps.
**Do not deploy the cap.**
This shows synthetic fallback geometry drives one recurring failure, but
maximum length alone cannot separate harmful unsupported rays from useful
boundaries. Next check a constrained continuation supported by two observed
wall fragments; compare exactly the paired scaled maps before any candidate
can change defaults. Independently review ambiguous IPA labels instead of
tuning the algorithm to single pixels.

## Reproduction

Extract the verified artifacts separately and run, for each root:
```sh
python3 quality/room_corpus.py ROOT/dataset ROOT/results/summary.json
```

For the C++ comparison, compile two isolated instrumented CLI copies at the
exact base. First run `quality/instrument.py` (see existing quality workflow).
For the cap arm pass the instrumented CLI source and original
`map_processing.cpp` to `quality/instrument_room_wall_cap.py`; compile
`cli_cap.cpp` and `core_cap.cpp` in place of the corresponding files, with
the same remaining objects. Then run:
```sh
python3 quality/room_wall_cap_ab.py ROOT/dataset results /path/to/baseline /path/to/capped --repeats 2
```
