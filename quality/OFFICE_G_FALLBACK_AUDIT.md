# Office G: a fallback component consumes two labeled rooms

This quality-only case study uses the original IPA inputs and reference
labels in #19 artifact 16489782120 (ZIP SHA-256
`c7173c3ed03ba0899b787716115e5acd321c56a61cd2b3c4c0131ba95ede9956`,
upstream `986c18384ed884dadd3bc857cd0c47c13b7d4716`). The instrumented
OpenCV 4.10 CLI reproduced all four archived Office G output label arrays
and two read-only controls (Office B and Office E). No reference masks,
deployed algorithm, graph or default settings change.

## Trace and intervention

Room 2 has 208,532 reference pixels; room 19 has 71,935–76,407. Both share
the largest 4-connected component in the raw known-free mask (value ≥254),
the preprocessed rank mask and the unoccupied fallback mask. The selected
component covers almost all of both reference regions even before any
fallback seed claims it. Thus this is not loss of a pre-existing
disconnection during preprocess, nor a Gaussian extraction claiming room 19.

| Variant | First claimant of shared fallback component | Room 19 pixels captured by that flood | Room 19 seeds | Seed pixels each after geodesic growth | Room 19 seeds retained after singleton cleanup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Empty | 2 | 76,405 / 76,407 | 4 | 1 | 0 |
| Trashbins | 2 | 76,402 / 76,404 | 4 | 1 | 0 |
| Furnished | 3 | 71,919 / 71,938 | 6 | 1 | 0 |
| Furnished and trashbins | 3 | 71,916 / 71,935 | 6 | 1 | 0 |

Later seed attempts see occupied pixels. The restored one-cell masks have
nowhere to grow and are reassigned to the established zone. This leaves
100% of room 19 in the same label as almost all of room 2. Moving a single
room-19 seed to the front of the temporary fallback processing (25 empty,
33 furnished) changes the owner to that seed, but both regions still go
to it. The counterfactual can change a few other pixels; overall map mIoU
moves by less than 0.000055. Matched IoU for room 19 stays 0, and missed-room
and merge counts are identical for all four paired variants. Those
variant-specific numeric IDs are forensic inputs, not a candidate rule.

Do not fix this by reordering seed IDs or disabling singleton cleanup.
A sensible next investigation is whether the raw geometry supplies a
defensible split within the residual component (e.g. a persistent
clearance bottleneck or opening evidenced jointly by its neighboring
wall geometry). Measure a blind rule against genuine rooms and apparent
splits across held-out maps. Both regions already being connected does not
itself imply that nothing in the source raster distinguishes them.

## Replay

```sh
python3 quality/instrument.py main.cpp /tmp/office-cli-base.cpp
python3 quality/instrument_office_g_fallback.py /tmp/office-cli-base.cpp map_processing.cpp /tmp/office-cli.cpp /tmp/office-core.cpp
# Build standard C++17 CLI (OpenCV 4.10), replacing only main.cpp and map_processing.cpp.
bash quality/run_office_g_fallback_audit.sh /path/to/cli /path/to/extracted-artifact-16489782120 /tmp/office-runs
```

For this check `report.json` had SHA-256
`2bc2340cfdcfe5869016f3d78dd650a0bd9266c00dc0e7f8f99b5059259f382d`.
The report validates that the projected last intermediate mask agrees
pixel-for-pixel with the real CLI output and uses the standard full-map
room metric without excluding labels.
