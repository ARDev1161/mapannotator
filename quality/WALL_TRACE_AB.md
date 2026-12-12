# Opening witness on thin occupied walls (offline experiment)

The existing witness checks thickness by requiring known occupancy in 80% of
samples across three parallel rows. The candidate checks whether the known
occupied cell at each measured shoulder belongs to a continuous 8-connected
stroke extending 0.50 m (half-cell roundoff) in a narrow band. It does not bridge
unknown or free cells. Raster diagonal contact counts for the occupied stroke;
the original free-side checks and 4-connected cut test stay unchanged.
The default witness, production C++, reference labels, and navigation are
unchanged. This is not a robot-footprint or segmentation acceptance test.

```sh
python3 -m unittest discover -s quality -p 'test_*.py'
python3 quality/wall_trace_ab.py fixtures
python3 quality/wall_trace_ab.py ipa --maps /path/to/exact/ipa/rasters
```

The fixture A/B has 72 existing opening controls and 24 existing thin-wall
cases. Three added tests include independent thin rasters at −37°, +13° and
+47°, and closed/unknown/interrupted-wall negatives. The IPA audit reuses the
nine manually marked positives and four aisle negatives, for comparability.
Their source blob IDs are checked and the raster geometry/palette is unchanged;
unreviewed proposals are counted separately, never treated as known negatives.

## Analytic evidence

- Walls 5–10 cm thick, 12 cases: blind detections 0/12 → 12/12;
  known-pose confirmations 0/12 → 12/12. At 20 cm the blind counts
  are 4/6 → 6/6; at 36 cm both are 6/6.
- Ordinary wide, offset and two-door fixtures: preserved all 36 matched
  openings, but unexplained extra candidates grew 0 → 8; six are repeated
  hypotheses near an opening, and two are apparent gaps only 0.05 m and
  0.167 m wide. The minimum distance between selected wall tips does not
  enforce a minimum measured aperture after recentering.
- No candidates in the closed, elbow or unknown-shoulder control groups in
  either arm. Furniture proposals increased 9 → 11; all remained unresolved.
  Identical raster geometries still cannot encode different room semantics.

Do not promote the candidate as a door detector. Compare measured aperture
against the requested footprint and deduplicate hypotheses using the same
measured wall shoulders, not a bigger nearest-neighbor radius that can merge
two real nearby doors. Evaluate on independently marked scan maps before any
production integration.

## Pinned IPA evidence

| Occupancy policy | Blind positives: old → trace | Unreviewed proposals: old → trace | Flagged annotated negatives |
|---|---:|---:|---:|
| Exact black occupied / near-white free | 0/9 → 2/9 | 0 → 5 | 0/4 in both |
| Fixed C++ anchors ≤190 occupied / ≥230 free | 4/9 → 6/9 | 13 → 19 | 0/4 in both |

Both added matches are on Lab C; Office I retains its four matches under
the fixed anchors. Freiburg still has no blind candidates, despite one of its
three annotated gaps passing when its pose is supplied. The supplied-pose
result shows that tip-based proposal generation is an additional bottleneck
on Freiburg; it is not a blind detection. The whole-map joint cut remains
unresolved on Lab C and Office I, so these are **not** graph or room passes.

40 quality unit tests passed locally. The default IPA arm serializes byte-for-byte
as the original #29 audit (`c3569c546eacd63767e3eef4df84c3d7a0538a454668bc87a4a48b6fba9be76e`).
The fixture comparison was repeated byte-for-byte
(`f7481291df949c193eb1e35bd9012698e44b1858c50d40439177454e76ddbe2f`).
The IPA A/B output digest is
`fd76d1800067a12cfefa3bfa15b0f992553b62bf53b4e0f5a6856bf4a0b74526`.
