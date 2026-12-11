# First blind openings audit on IPA raster landmarks

Pinned upstream release: ipa320/ipa_coverage_planning
`986c18384ed884dadd3bc857cd0c47c13b7d4716`. The three inputs and editable,
pixel-coordinate landmark labels are in `ipa_door_landmarks.json`. The labels
were made by inspecting the original rasters and visible wall gaps before
running any image through the proposer. They were not derived from room
ground truth or predicted segmentation. Scan names are upstream names.
This is a small **partial** set: the manifest does not label every opening in
the three maps, and physical widths were never measured. The assumed 0.05 m/px
is borrowed from the existing importer, not independently verified.

The proposed center/bearing uses only occupancy; scoring matches a landmark
once within 0.22 m and 15°. Negative controls are four clear open-aisle
positions, not an estimate of whole-map specificity. Unassigned candidates
are deliberately not treated as false positives. The supplied-pose observation
is a diagnostic run **after** proposals and cannot improve the matching.

Use two frozen palette interpretations without interpolation:

- Certain: occupied is exactly 0; free is 254–255; all other values unknown.
- Anchors: occupied ≤190; free ≥230; between stays unknown. These are the
  existing C++ preprocessor's hard anchors, **not** its distance-transform
  filling and not a recommendation to treat unlabeled grayscale as physical
  occupancy in arbitrary maps.

| Input | Visible openings annotated | Certain hits | Anchor hits | Anchor candidates not matched |
| --- | ---: | ---: | ---: | ---: |
| Freiburg52 scan | 3 | 0 | 0 | 0 |
| Lab C scan, trashbin variant | 2 | 0 | 0 | 0 |
| Office I furnished | 4 | 0 | 4 | 13 unreviewed |
| Total | 9 | 0 | 4 | 13 unreviewed |

No negative landmark was flagged in either encoding. This check does **not**
turn those successes into door precision or footprint acceptance. Office I
whole-map cut was unresolved; two matched landmarks individually separate,
and two leave another path. It is wrong to demand all openings on a map
jointly separate the same two rooms.

Failure persists even when supplying the landmark pose directly: in Freiburg
two doors have no two known shoulders even at the hard anchors; for the third
existing support fractions were 0/0 despite the measured ray reaching occupied
cells. Lab C known-occupied shoulder fractions were .333/.556 and .593/.704
(both below .80); both real examples look like narrow, rasterized wall strokes.
Simply improving candidate positions is insufficient on these scans. Next,
evaluate continuous wall traces under thin/aliased rasters and small gaps on
independent synthetic fixtures, followed by a new real-map holdout; do not
lower global thresholds to force agreement on the same three maps. Existing
segmentation and default behavior are unchanged.

With NumPy 2.5.5, SciPy 1.18.1, scikit-image 0.26.0, Pillow 13.0.0 and the three
exact upstream PNGs from
`ipa_room_segmentation/common/files/test_maps` in a local directory:

```sh
python3 quality/ipa_blind_door_audit.py /path/to/test_maps > ipa-audit.json
python3 -m unittest discover -s quality -p 'test_ipa_blind_door_audit.py'
```

## Independent thickness control

`python3 quality/ipa_blind_door_audit.py --thin-controls`: fixed 1.90 m opening,
two resolutions (2.5 / 5 cm per pixel), three previously unused rotations
(−27°, +11°, +39°), same raw-only proposer and no changed thresholds:

| Physical wall width | Supported with true pose | Blind matches |
| --- | ---: | ---: |
| 5 cm | 0/6 | 0/6 |
| 10 cm | 0/6 | 0/6 |
| 20 cm | 6/6 | 4/6 |
| 36 cm | 6/6 | 6/6 |

The wall support rule alone explains the failure on ideal thin walls.
In the 20 cm cases, candidate localization is a second bottleneck.
The earlier 36/36 experiment used 36 cm thick internal walls, not this test.

Two runs of the IPA audit produced identical reports, SHA-256
`c3569c546eacd63767e3eef4df84c3d7a0538a454668bc87a4a48b6fba9be76e`.
