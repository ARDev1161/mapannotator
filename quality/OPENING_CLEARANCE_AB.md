# Local disk clearance after opening detection

This is an offline diagnostic. It neither changes room segmentation nor
edits the product graph, the blind opening producer, or the earlier references.
A geometric candidate and a certified disk crossing are different observations.

Use the original normalized raster. Unknown, occupied and map exterior are
blocked. Euclidean distance to blocked cell centers, less half a cell diagonal,
lower-bounds clearance from the blocked squares; an additional half a grid
step covers the whole segment between face neighbors. Check for a four-connected
path between windows +/−0.35–0.60 m normal to the candidate, with the tube's
tangential half-width limited to half the measured gap plus one pixel. The
tube prevents a nearby alternate opening from rescuing a narrow proposal.
This conservative test may fail to certify a real passage; it proves a local
crossing in the raster, not reachability from a robot pose or the whole map's
graph. The disk radius 0.30 m is a diagnostic profile, not a BeerBot measurement.

## Results

- Old analytic positive fixtures: geometry finds all 36 marked openings and
  eight extra candidates. Clearance preserves all 36 and rejects two of the
  eight (0.050 and 0.167 m digital gaps), leaving six. The 11 furniture
  proposals still fit the disk; safe local motion alone is not evidence of
  a room boundary. The synthetic cluttered near-pair controls retain both
  openings on three different bearings with blind nominations.
- Prior three pinned IPA scans, hard anchors (occupied ≤190, free ≥230):
  local clearance preserves all six already matched visible gaps, with the
  other three still not found. Exact palette preserves both prior matches.
  Unreviewed proposals cannot be counted as true or false doors.
- New door-diagnostic holdout: seven visible openings on Lab A's upper
  corridor marked before predicting, including three pairs about 1.1 m apart.
  The partial reference and the source Git blob are in
  `lab_a_opening_holdout.json`; 0.05 m/pixel remains an assumption. Hard anchors
  produce two unassigned candidates and no matches (exact palette produces
  none); none of the three intact-wall controls is flagged. When manually
  localized, all seven documented sites certify a disk crossing with
  either palette. At three supplied west-side centers hard anchors show a
  short 0.15 m shoulder against 0.55 m on the opposite side, so the previous
  bilateral 0.50 m length rule rejects them even with known pose.
  Thus a missing blind proposal is not evidence of a blocked passage.

Next: detect and distinguish a short jamb attached to a perpendicular room
divider, a furniture edge and an alias of the same two shoulders. Keep
physical clearance separate, and validate the new detector on independent
scans; do not lower the wall-length threshold globally or merge close
openings by distance alone.

## Reproduce

Use the exact IPA inputs from the manifests at upstream
`986c18384ed884dadd3bc857cd0c47c13b7d4716`; the script checks their Git blob
hashes. Dependencies match the quality tests (NumPy, SciPy, scikit-image,
Pillow, OpenCV for the wider suite).

```sh
python3 -m unittest discover -s quality -p 'test_*.py'
python3 quality/opening_clearance_ab.py fixtures > fixtures.json
python3 quality/opening_clearance_ab.py ipa --maps /path/to/pinned/rasters > ipa.json
python3 quality/opening_clearance_ab.py lab-a-holdout --maps /path/to/pinned/rasters > lab-a.json
```
