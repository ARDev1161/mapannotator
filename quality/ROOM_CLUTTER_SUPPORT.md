# Test whether potential room cuts survive removing compact clutter

The previous unconditional geometry-only split restored bare Office G, but
split room interiors around furniture. This offline variant asks whether
candidate clearance cores are still separate if small, fully enclosed
nonfree components are treated as traversable **only in the support test**.

A component must span no more than 2 m, lie completely inside the grid,
have a complete raw known-free eight-neighbor ring with one positive
baseline label, and not contain pixels assigned to a different label.
The boundary check uses the same original raster and baseline labeling, not
annotated rooms. If two eroded cores become connected after that
counterfactual, they seed the same watershed region. The actual final
watershed still uses the original field, covers exactly the original
predicted region and never makes furniture traversable. This is a compact
island screen, not a semantic furniture classifier. It can miss connected
clutter and treat small structural fixtures as clutter.

## Pinned corpus

Two repeated 32 synthetic + 78 IPA runs produced byte-identical reports
including label hashes. No source, labels or defaults changed. Same ZIPs
and thresholds as [the parent study](ROOM_CLEARANCE_WITNESS.md).

| IPA, 78 maps | Archived baseline | Unconditional split | Compact-island screen |
|---|---:|---:|---:|
| Mean IoU | .659505 | .655097 | .674276 |
| Missed rooms | 3649 | 3620 | 3609 |
| Merge excess | 913 | 862 | 869 |
| Split excess | 356 | 573 | 391 |
| Numeric room-gate passes | 4 | 4 | 6 |

All 32 synthetic label arrays remained unchanged. The screen improves mIoU
on 26 IPA maps and regresses six vs baseline, with the worst mean-IoU drop
0.00245 (Office I). For furnished Office G (with/without trashbins), room 19
IoU rises from 0 to .94823/.94827; the unconditional result was about .477.
Both furnished Office G variants return to 4 split excess instead of 39.
The two furnished versions of Office F and Office H retain their exact
baseline labels. This is promising but **not** a strict acceptance pass:
391 split excess remains above baseline and the corpus still has substantial
misses. Do not enable by default.

An independent upper-information comparator used the same-grid paired
bare source (not reference labels) only to group cores. All 38 furnished
IPA inputs had corresponding bare variants on the same declared grid and
shape. On these 38, baseline mean IoU .655737, unconditional .626540,
and paired comparator .667201; split excess 203/396/224. This is a
diagnostic comparator requiring additional measurements, not a dependency
or proof of behavior on a fresh SLAM map.

## Replay

Requires optional scikit-image as for the prior study. Both archives were
checked by full ZIP SHA-256 and CRC. Run:

```sh
python3 quality/room_clutter_support.py /path/to/synthetic-archive /path/to/IPA-archive clutter.json
python3 quality/room_clutter_support.py /path/to/synthetic-archive /path/to/IPA-archive paired.json --paired-oracle
```

Repeated report SHA-256: compact screen
`ec50d1d87cd9a48fb599f9546f0275e5e766c4478369a9b45f5ac1094776c55b`,
paired comparator
`76358ee941c248f05c9bbd63a53756c7104f25f2dcd65974caddc26e773b93a7`.
