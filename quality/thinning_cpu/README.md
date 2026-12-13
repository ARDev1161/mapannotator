# MapAnnotator: dirty-neighbour Zhang–Suen comparison

Experiment only. The runtime source, ROS node, defaults, area-first furniture
filter and separation algorithm are unchanged. The test build can select
stock OpenCV, dirty-neighbour thinning, or compare both on the *actual
intermediate wall raster* and require the same pixels. Every accepted pair
also matches SHA-256 for the full CLI rank image, original-coordinate
room-label PNG (zone IDs) and observed quality TSV. These are equivalence
tests, not assertions that the baseline rooms or passages are correct.

The algorithm queues a pixel again only when an eight-neighbour is deleted.
Two separate phase queues and a synchronous deletion list preserve
Zhang–Suen's simultaneous updates. Pixel border semantics and binary
0/255 input are the same as the call being compared. It stores one flag byte
per pixel plus sparse index queues, so peak memory still needs checking.
No crop/resampling or early termination cap was used.

## Reproduction

Test parent `bcb4715224bf919aff9aeb2bd2fc5740509876db`, on x86-64 Linux,
OpenCV 4.10, C++17. Use the pinned `dataset/{ipa,synthetic}` inputs from the
78 IPA + 32 authored corpus in [ROOM_CORPUS_AB.md](../ROOM_CORPUS_AB.md).
`outputs.json` binds all input PGM/YAML bytes by SHA-256. Each map runs in a
fresh scratch directory; the original checkout and data are not modified.

```bash
export MAP_THIN_DATASET=/path/to/extracted/dataset
export MAP_THIN_OUTPUTS="$(mktemp -d)"
export MAP_THIN_BINARY="$(bash quality/thinning_cpu/build.sh "$MAP_THIN_OUTPUTS/build-src")"
python3 quality/thinning_cpu/run.py --smoke
python3 quality/thinning_cpu/run.py --all --jobs 3 > "$MAP_THIN_OUTPUTS/compare.jsonl"
python3 quality/thinning_cpu/large.py
python3 quality/thinning_cpu/perf.py > "$MAP_THIN_OUTPUTS/perf.jsonl"
```

The small verifier uses the real CLI dumping paths from `quality/instrument.py`.
Building a disposable CMake copy needs OpenCV (ximgproc included) and
yaml-cpp development packages; generation of the repeated fixture requires
NumPy and Python OpenCV. The experiment used the same source and prebuilt
object set for both backends. `compare` times stock then frontier in one
process to catch differences; those per-stage times are diagnostics only.
`perf.py` instead alternates standalone processes three times. Bash reports
user+system process CPU seconds, distinct from elapsed seconds; timing is
exploratory on a shared x86 host, not on RB3 or an isolated device.

Large inputs are 1/10/20 copies of a 540×500 authored apartment, separated
by 20 unknown cells without resizing (same 0.05 m resolution). Input area
is 270,000 / 2,835,600 / 5,726,800 pixels. This is only a synthetic
large-map load check, not a building survey, traversability test or a map
seam test. Configure worker cadence/CPU policy separately from segmentation.

## Observed results

All **110/110** paired end-to-end outputs are byte-identical. The wall
fallback executed once on 103 maps; both skeletons were identical on
all 103 actual intermediate masks. Seven maps had no wall fallback to
compare. On the small Lab D check, the test failed on the uninstrumented
binary (no intermediate comparison), then passed with the new instrumentation.

| Map | Total CPU seconds stock → frontier | Elapsed seconds stock → frontier |
| --- | ---: | ---: |
| Lab D furnished | 3.911 → 3.143 | 1.575 → 1.064 |
| Office G furnished | 82.399 → 11.995 | 18.671 → 4.694 |
| Authored control 1× | 1.182 → 1.222 | 0.326 → 0.336 |
| Authored 10× | 23.404 → 9.178 | 10.820 → 6.565 |
| Authored 20× | 52.269 → 24.584 | 29.399 → 18.841 |

Every timed pair also produced exact matching bytes. The small authored
control does not show a speedup. At 20× the improvement is substantial
but not sufficient for a 10-second cadence; do not extrapolate to ARM.
The elapsed time includes CLI file I/O, quality dumps and visualization
work, so it is not the maximum ROS callback latency or hardware result.
The actual object-set build ran here; the equivalent CMake recipe is
provided for rerunning on a development machine with OpenCV headers.

## Next decision

For an RB3 decision, use the real laboratory PGM+YAML and device OpenCV
4.5.5; compare all outputs with 1, 2 and default threads and record peak RSS
plus latency under simultaneous SLAM. After thinning, profile the remaining
Gaussian loop, full-map temporary masks and line/endpoint search. Check exact
change deduplication at ingestion before trying tiled/incremental segmentation.
Never treat a graph of passages as a replacement for the occupancy grid.
