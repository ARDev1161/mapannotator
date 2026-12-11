# Occupancy-only wall-tip pairing (quality experiment)

Base: #27 / aeb1fc3; no production changes. Sensor input is only original
occupancy and map resolution. Skeletonize known occupied cells, pair endpoints
within 0.35–2.65 m, and sample a fixed ±15°/±0.10 m normal neighborhood.
Require the two sustained occupied shoulders and free side samples already
defined by the #27 witness. Recenter on the midpoint of the measured gap before
deduplicating (0.24 m). Without recentering, each two-door map produced a third,
duplicate proposal near the same physical opening. For multiple candidates,
cut them together and verify that their local probes all connect the same
two separated components, within the same originally connected component.
Unknown is not an occupied shoulder or free walking space.

| Authored family (nine cases each) | Matched openings | Unmatched proposals | Joint cut `separates` |
| --- | ---: | ---: | ---: |
| Wide doorway | 9/9 | 0 | 9/9 |
| Offset doorway | 9/9 | 0 | 9/9 |
| Two doors | 18/18 | 0 | 9/9 |
| Elbow | 0 | 0 | 0/9 |
| Closed wall | 0 | 0 | 0/9 |
| Unknown shoulder | not scored | 0 | 0/9 |
| Furniture | not a doorway | 9 | 0/9 |
| Byte-identical but semantically different annotation | ambiguous | 9 | 9/9 |

Evaluator matches within 0.22 m and 15° using analytic truth only after all
proposals. The 18 two-door openings do not individually disconnect. The
combined cut finds both sides in each fixture; furniture cuts leave the
detour open. The ambiguous control is byte-identical to the wide-door
occupancy, so it **must** produce the same result despite a different room
annotation. Do not convert that geometric result to a room split automatically.

`scikit-image==0.26.0`, NumPy 2.5.5, SciPy 1.18.1 under Python 3.12:

```sh
cd quality
python3 -m unittest -v test_blind_opening_probe
python3 blind_opening_probe.py > result.json
python3 blind_opening_probe.py > repeat.json
cmp result.json repeat.json
```

Four tests and deterministic 72-case matrix; result SHA-256
`46ba2f58fd375f078dc747774d4e3cb8cde59a0a54b77d86bafb8ac743797dbc`.
This is an experiment on the authored #27 geometries, not independent real-map
accuracy, production segmentation, or footprint-based passage acceptance.
The three fixture variants that previously merged are covered geometrically,
not repaired in the actual segmenter. Next test with independent, hand-annotated
doors on real maps, including broken wall returns, clutter and more than one
unrelated room pair; compare against exact #19 room and portal outputs.
