# Short Jambs at Room Dividers

A door can end at a perpendicular partition, not a long continuation of the
corridor wall. The existing straight-trace witness sees that short edge but
rejects it. This isolated diagnostic keeps the fixed proposal search, matching,
palette, disk checker, and old observer unchanged. It extends one witness,
not the segmentation algorithm or production map graph.

The opt-in observer requires one usual 0.50 m straight shoulder and one
other short shoulder with at least 0.10 m of observed straight reach and a
seed-connected perpendicular trace of 0.50 m. All traces use original
occupied cells only (8-connected so diagonal strokes can count) and the
same narrow band and half-cell tolerance as #30. The extension also requires
that the individual cut disconnect the two known-free sides in the original
four-connected grid. A freestanding T-shaped piece of furniture can have
enough wall-shaped evidence, but its bypass prevents this new witness from
being used. This is conservative and incomplete: a short-jamb door between
rooms with a second route will not get the new witness, and genuine barriers
made of clutter or unknown cells can look similar to room walls.

## Measured

- New analytic controls: two adjacent true doors lead to different rooms
  separated by a perpendicular wall. Three bearings and two resolutions,
  **0/12 → 12/12** correctly located with no extra proposals in those six layouts.
  Closed, unknown and freestanding-furniture controls did not gain any
  short-return admissions. One existing rule proposal on one piece of
  freestanding furniture remains.
- The same 72 fixtures and 24 thin-wall controls from the prior audit give
  byte-identical reports with both observers (including the pre-existing
  false candidates; nothing claims they are erased).
- Lab A upper corridor (partial labels fixed in #31): with existing hard
  occupancy anchors, **0/7 → 6/7** blind matches, all six locally traversable
  for the experimental 0.30 m radius disk. All three close pairs remain
  distinct. Three intact-wall controls remain unflagged. The eastern
  opening is still missed; its supplied pose falls on an unsupported
  shoulder in the original classification. Exact black/white remains 0/7.
  Across the whole scan, unreviewed predictions rise from 2 to 21; they
  are not proof of either correct doors or false positives. Geometric
  detection and room segmentation acceptance remain separate.
- Independent comparison against the other three pinned IPA rasters:
  confirmed matches stay 6/9 with hard anchors and 2/9 with exact black/white;
  none of the four negative controls is flagged. Lab C gains nine unreviewed
  candidates in both palettes, 5→14 unreviewed there. Freiburg and Office I
  counts are unchanged. This is an explicit reason not to adopt the extension
  as a default. Lab A repeats byte-identically in both arms.

Next: freeze new crowding and multi-opening holdouts, annotate more of the
new proposals, and distinguish aliases of the same two shoulders from
legitimate close pairs before any integration. For the still-missed east
opening, investigate unknown shoulder evidence separately; do not turn
unknown cells into obstacles or free space just to recover it.

## Reproduce

Use the exact upstream IPA rasters and manifests already pinned in
`ipa_door_landmarks.json` and `lab_a_opening_holdout.json`.

```sh
python3 -m unittest discover -s quality -p 'test_*.py'
for arm in straight return; do
  python3 quality/jamb_ab.py fixtures "$arm"
  python3 quality/jamb_ab.py lab-a "$arm" --maps /path/to/pinned/rasters
  python3 quality/jamb_ab.py ipa "$arm" --maps /path/to/pinned/rasters
done
```
