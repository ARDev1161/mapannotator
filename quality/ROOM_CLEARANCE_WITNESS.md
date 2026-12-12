# Office G: an observed constriction, but a generic split oversegments furniture

The original raster at 0.05 m/px has a candidate separating feature even
though both reference rooms lie in the same known-free component. In all
four Office G variants, the widest four-connected route between both
reference-selected clearance cores has radius 12 px (effective diameter
1.20 m), 0.3254 of the smaller core clearance. The same result holds when
restricted to the original shared prediction label. The metric uses
distance to blocked pixels, not a calibrated measurement of a doorway.
Using reference rooms to select anchors makes this part forensic only.

For context, well-matched distinct pairs in Office B, furnished Office B,
Office E, and furnished Lab A give effective diameters 1.00, 1.00, 0.949
and 0.90 m. The two spatial halves of the larger well-matched room in
each case give ratios 0.996–1.000. These are comparison cases, not an
acceptance claim or proof that a single threshold generalizes.

## Geometry-only split trial

No reference enters the proposed mask generation. Each predicted zone
provides its existing foreground; the original known-free raster provides
the distance field. Use a fixed 0.75 m radius and retain clearance cores
of at least 2 m²; general physical thresholds frozen before the blind
score, not fitted to Office G's IoU. Run four-connected watershed
inside the existing zone only. Use integer squared grid distances so equal
height cells stay tied under numeric rounding. Leave coverage unchanged, including
unseeded connected fragments. Reference masks enter only evaluation.

| Case | Ref 2 baseline → trial | Ref 19 baseline → trial |
|---|---:|---:|
| Office G | .7172 → .9790 | .0000 → .9839 |
| Office G, trashbins | .7172 → .9790 | .0000 → .9839 |
| Office G, furnished | .5889 → .9604 | .0000 → .4766 |
| Office G, furnished and trashbins | .5889 → .9604 | .0000 → .4765 |

All 32 synthetic predictions stayed unchanged. Across 78 IPA maps, 49
changed; 27 improved mIoU and 18 worsened (tolerance 1e-8).
Mean mIoU .659505 → .655097, missed rooms 3649 → 3620, merges
913 → 862, false split excess **356 → 573**. The numeric room gate
still passes 4/78, but both furnished variants of Office F drop out
while the two unfurnished Office G variants enter. Furnished Office H
gains 22 false splits on each variant; furnished Office G gains 35.
This rejects the unconditioned split. Compare persistent geometry and
furniture-induced clearance islands on held-out families before proposing
a product change. No reference, mask, product defaults, door or graph
behavior changed.

## Replay

Use archives 16488986458 and 16489782120, checked against the original
hashes in [the prior audit](LATE_ROOM_SADDLE_AUDIT.md). Python dependencies:
OpenCV, SciPy, NumPy; the watershed replay additionally uses scikit-image.
Local evidence used OpenCV Python 5.1.0 and scikit-image 0.26.0.

```sh
python3 quality/room_clearance_witness.py /path/to/ipa-archive clearance.json
python3 quality/room_clearance_witness.py /path/to/ipa-archive replay.json --synthetic-archive /path/to/synthetic-archive
```

Both JSON reports repeated byte-for-byte; the replay includes SHA-256 of
each predicted label array. JSON SHA-256: geometry
`83d4e0c39fdaf4a10d8f8379b36fe4a4f061b9de60b17cba365f1f6325c70f63`;
replay `bc0d526087f6d2102edc3b23a7841ff0148a8a6e56ec6d557f4b1acfb11c596b`.
