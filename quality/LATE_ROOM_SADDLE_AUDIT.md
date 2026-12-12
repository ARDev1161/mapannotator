# Late room separation: causal trace and saddle audit

This is a diagnostic follow-up to #35, not a change to segmentation or
references. All 110 default label arrays reproduced those archived for #19;
the opt-in #35 implementation is not altered. The two input archives are
`16488986458` (SHA-256
`638ce3b839c061a8b82d3c3c0d81d1f7279d0c524c869ad93283e7d5756d6d50`)
and `16489782120` (SHA-256
`c7173c3ed03ba0899b787716115e5acd321c56a61cd2b3c4c0131ba95ede9956`).
IPA commit: `986c18384ed884dadd3bc857cd0c47c13b7d4716`.

## Targeted intervention

Both rotated L splits originate at Gaussian **extraction**, not at singleton
restoration: label 3 is acquired at iteration 33 (+17°) or 31 (−32°), its
dilated mask is reserved, and fallback label 1 then gets only the remaining
part. The temporary CLI's intervention withholds only the specified ID
from Gaussian extraction, without disabling fallback or changing any
original seed, iteration, threshold, or preceding extraction. The selected
IDs are forensic controls only; this is not blind inference.

| Map | Withheld label | Reference room | Best individual IoU before → after |
|---|---:|---:|---:|
| L +17° | 3 | 1 | .542217 → .988456 |
| L −32° | 3 | 1 | .651553 → .988236 |
| Lab A furnished | 23 | 10 | .976927 → .190744 |
| NLB furnished | 71 | 55 | .804695 → .117013 |

Withholding lets fallback label 1 take the complete preprocessed L shape
in each case. For the genuine IPA controls it costs one detected reference
room per map; the new best overlap is not a recovered room. Both arms on
all four maps reproduced their label PNGs and graph TSVs byte-for-byte.

## Blind edge audit

Use pairs of distinct output labels sharing an original-grid four-neighbor
edge, with a logged Gaussian extraction at iteration ≥31 for at least one
of them. No reference labels enter the connectivity calculation. The frozen
screen asks whether both original markers remain connected after keeping
the pixels whose distance to blocked space is at least 95% of the smaller
of their two center clearances. Evaluate the preprocessed rank raster and,
separately, the measured raster (known free ≥254; inverse affine and nearest
pixel for marker locations). A blocked or outside projected marker is
unknown, not positive evidence. Reference labels are only used to score
the screen: each output label must have at least 85% of its *entire* area
in a single nonzero reference label. Otherwise the comparison is unknown.
This is a pair audit, not equivalence clustering or a room acceptance run.
The four causal cases above were used to motivate the hypothesis; no
independent claim on them.

| Raster requirement | Synthetic same / different / unknown selected | IPA same / different / unknown selected |
|---|---:|---:|
| Preprocessed | 6 / 0 / 0 | 19 / 17 / 22 |
| Original | 6 / 0 / 0 | 18 / 26 / 48 |
| Both | 6 / 0 / 0 | 18 / 15 / 20 |

IPA has 179 eligible edges in this audit, 21 same, 74 different, and 84
unknown by the purity rule. The 15 errors with both checks include labels
12 and 17 in Lab D (reference 34 vs 33) and labels 50 and 51 in furnished
Office F (reference 25 vs 27). Correlated map variants are retained, so
edges are not independent samples. The two-grid test rejects some correct
splits, and cannot be used to merge or reassign labels; differentiating the
local dividing geometry from a path between the markers is a separate
hypothesis. No hidden label-based switch, global iteration cap, or change
to default or opt-in behavior.

Result JSON SHA-256: `f250be97ef83aae07616b9b1592a12dd30c26289c590097f132e6b8e3e0299c1`.

## Replay

```sh
python3 quality/instrument.py main.cpp /tmp/late-cli-base.cpp
python3 quality/instrument_late_room.py /tmp/late-cli-base.cpp map_processing.cpp /tmp/late-cli.cpp /tmp/late-core.cpp
# Build standard C++17 CLI (OpenCV 4.10) with only those two units replaced.
python3 quality/run_late_room_trace.py /path/to/built/cli /path/to/extracted-archives /tmp/late-results
python3 quality/late_room_saddle_audit.py /tmp/late-results /path/to/extracted-archives /tmp/late.json
PYTHONPATH=quality python3 -m unittest discover -s quality -p 'test_*.py'
```

Use ordinary archive layout `archives/<artifact id>/{dataset,results}`.
For controlled interventions only, launch the temporary binary in a clean
directory with `MAPANNOTATOR_HEADLESS=1`, `MAPANNOTATOR_RULES_PATH` pointing
to the repository's `config/rules.yaml`, and
`MAPANNOTATOR_PROBE_WITHHOLD_LABEL` set to the table ID, with the archived
input PGM and YAML as positional arguments. Score the resulting labels
against the unmodified truth, never against the counterfactual output.
