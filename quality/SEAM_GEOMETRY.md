# Original-map seam geometry: a rejected merge probe

Paired reference: instrumented MapAnnotator CLI at #19
`e27fbcdf7cf25dfcc3a47629d65d3fc9c9f560ff`, OpenCV 4.10, stock iteration
budget. IPA pinned to `986c18384ed884dadd3bc857cd0c47c13b7d4716`. Reference masks
and production code are unmodified. This probe only post-processes the saved
original-coordinate label image in memory and never generates navigation edges.

`seam_geometry.py` measures connected four-face boundaries between predicted
labels in **known-free original pixels**, not a denoised raster. Unknown and
occupied cells do not contribute. Relative waist is the seam's 90th-percentile
obstacle clearance divided by the smaller region's 90th-percentile clearance.
Seam length is normalized by the square root of the smaller region area; crude
tortuosity divides the grid-face count by the principal-axis span. None of
these values encodes semantic ground truth.

| Control | Seam / interior clearance | Normalized length | Tortuosity |
| --- | ---: | ---: | ---: |
| L +17°, false split | .424 | 5.54 | 3.38 |
| L −32°, false split | .842 | 2.83 | 2.29 |
| Lab A furnished room 10, longest known-free seam | .447 | .36 | 1.40 |
| Lab A furnished/trashbin room 10, longest seam | .426 | .37 | 1.40 |
| NLB furnished room 55, longest seam | 1.059 | 2.18 | 1.52 |

A narrow waist alone is not a separator: the +17° false split and the Lab A
room's long seam overlap, and the NLB room has a broad boundary. The frozen
illustrative merge screen (tortuosity >2, normalized length >2.5; chosen on
the controls) fixes both L splits, .542→.988 and .652→.988, and does not merge
either of the two traced true rooms with its neighbor. **It still does not
generalize.** It damages different rooms on the very same Lab A maps. In the
32 original synthetic cases it changes four maps (three mIoU increases, one
small decrease); on 14 held-out IPA cases it changes seven (three increases,
four decreases). In held-out `lab_c_scan`, reference room 86 goes IoU
.521→0 and the missed-room count rises 134→135. Never merge using this rule.

## Replay

Build the instrumented #19 CLI and generate datasets as in
[ROTATED_ROOM_DIAGNOSTICS.md](ROTATED_ROOM_DIAGNOSTICS.md). Run
`quality/evaluate.py` separately on `dataset/synthetic` and on the selected
`dataset/ipa` cases, then give the matching roots to:

```sh
python3 quality/seam_merge_probe.py <dataset-root> <results-root>
python3 quality/seam_geometry.py <dataset-root> <results-root> <case> [--reference-room ID]
python3 -m unittest discover -s quality -p test_seam_geometry.py
```

Held-out selection: sorted valid IPA directory names, omit those starting with
`NLB` or `lab_a_scan`, then take every `max(1, count // 12)`-th item starting
with the first. The result contains 14 cases. No retuning on those cases.
These are room-label comparisons, not independent physical-door truth.

Next test: project the proposed separation back to the original obstacle
geometry and look for a local cut between two sustained opposing walls,
instead of accepting or rejecting entire room pairs from a seam aggregate.
Use the failed held-out rooms as veto controls, and reserve a new held-out
map subset for the next rule.
