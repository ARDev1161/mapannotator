# Wide doors versus inside corners

Diagnostic fixtures, not a new production algorithm. Their aim is to keep
useful positive evidence of a local opening separate from evidence of two
semantic rooms. Their geometry is authored in metres, rendered directly at
2.5, 5 and 10 cm/cell under −32°, 0°, +17°. No rotation of raster labels,
predicted labels, or reference labels enters the witness. The candidate
location and orientation are supplied: this is not a blind detector test.
Occupancy uses known free, occupied and unknown separately.

## Exact inputs and outputs

The cross-section samples both known occupied shoulders, requires support
along each shoulder at three normal offsets, and an open area on both
sides. It then cuts the opening on a copy and checks 4-connectivity
between the same side points. Results for nine correlated renderings per
fixture family:

| Fixture family | Wall-backed opening | Cut disconnects | Other result |
| --- | ---: | ---: | --- |
| 1.9 m structural opening | 9/9 | 9/9 | measured 1.867–2.067 m |
| Offset 1.5 m structural opening | 9/9 | 9/9 | measured 1.467–1.567 m |
| L-shaped inside corner | 0/9 | — | no bilateral known shoulders |
| Unknown replaces one shoulder | 0/9 | — | no bilateral known shoulders |
| Furniture shoulders in a single room | 9/9 | 0/9 | path around the furniture |
| Two real doors into the same other room | 9/9 | 0/9 | path through the other door |
| Closed wall | 0/9 | — | center occupied |
| Same occupancy as 1.9 m door, one semantic room | 9/9 | 9/9 | same bytes and witness, different reference |

Two doors and furniture are not the same physical structure, but this
signal reports them identically. A positive single cut does not prove
separate room names; absent evidence does not authorize merging. Even with
a perfect grid, the same occupancy can legitimately be annotated as one
connected space or as two zones. Labels for such examples should be
reviewed, not automatically eliminated.

## Candidate sensitivity

For each of the two door families and the L elbow, perturb the supplied
candidate along the true normal before running the witness. The
neighborhood variant searches a fixed 5×5 grid of angular offsets
(0, ±5°, ±10°) and normal displacements (0, ±.05, ±.10 m) around the
*provided* candidate. It scores original-grid connectivity, not truth.
Offset/rotation are perturbed jointly, not separate effects.

| Candidate error | Single sample, doors found | Local search, doors found | Local search, elbows flagged |
| --- | ---: | ---: | ---: |
| 0°, 0 cm | 18/18 | 18/18 | 0/9 |
| +5°, +5 cm | 0/18 | 18/18 | 0/9 |
| +12°, +10 cm | 0/18 | 18/18 | 0/9 |
| +25°, +20 cm | 0/18 | 0/18 | 0/9 |

This seeds a holdout, not a production threshold. Local search should
next be measured around independently generated candidate seams from
real maps, including repeatable furniture and multiple openings. An
indeterminate case must not silently become a closed passage.

## Reproduction

```sh
python3 -m unittest discover -s quality -p 'test_*.py'
python3 quality/opening_fixture_probe.py > openings.json
python3 quality/opening_fixture_probe.py --pose-sensitivity > offsets.json
python3 quality/opening_fixture_probe.py --export /tmp/opening-fixtures
```

The two reports regenerate deterministically. Export is 63 editable
input/reference pairs; the nine unknown-shoulder sensing controls have
no purported complete room reference and are excluded from room scoring.
Output does not certify a robot footprint or graph: no portal acceptance
is claimed from this experiment.

## Stock CLI room regression

Ran the quality-instrumented, otherwise unchanged C++ CLI at
`746503fa18c5134fac5d347d420cfbf31bbefe36`, OpenCV 4.10, twice on all
63 exports. Both prediction PNG and graph TSV matched byte-for-byte
between repeats for each case. Cases are nine variants per family, not
63 independently collected maps. Gates are the room-only acceptance
criteria, not a passage-graph pass.

| Authored family | mIoU range | Room-only gates | Total missed rooms |
| --- | ---: | ---: | ---: |
| 1.9 m door | .267–1.000 | 5/9 | 1 |
| Offset 1.5 m door | .698–1.000 | 6/9 | 0 |
| L elbow | .759–1.000 | 5/9 | 0 |
| Furniture shoulders | .970–.992 | 8/9 | 0 |
| Two doors | .245–.995 | 6/9 | 6 |
| Closed wall | .738–1.000 | 6/9 | 1 |
| Same occupancy, one semantic room (ambiguity control) | .486–.954 | 0/9 | 1 |

Three two-door variants are collapsed to one label (+17° at 2.5 and
10 cm, −32° at 10 cm); the six room misses use the fixed overlap
criterion (both refs unmatched in each). The offset door at +17°/5 cm is
split into five labels instead of two, while the L elbow is incorrectly
split into two at both rotated 5 cm variants. The 1.9 m door and its
one-room semantic control produce exactly the same prediction rasters in
all nine pairs, as they must. Structural variants pass 36/54 room-only
gates; the ambiguous same-occupancy cases are separate.

Do not disable a physical connection just because a room boundary is
debatable. Next, run the local witness only around candidates derived from
predictions and occupancy, without supplying the known center; separately
verify the physical graph at both authored doors. No algorithm or
reference was changed in the baseline.
