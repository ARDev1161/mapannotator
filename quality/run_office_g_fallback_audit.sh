#!/usr/bin/env bash
# Run only the temporary CLI from instrument_office_g_fallback.py.
set -euo pipefail
test "$#" = 3 || { echo "usage: $0 instrumented-cli ipa-archive-dir fresh-output-dir" >&2; exit 2; }
cli=$(realpath "$1")
archive=$(realpath "$2")
out=$(realpath -m "$3")
repo=$(realpath "$(dirname "$0")/..")
mkdir "$out"
export MAPANNOTATOR_RULES_PATH="$repo/config/rules.yaml" MAPANNOTATOR_HEADLESS=1
export QT_QPA_PLATFORM=offscreen OPENCV_FOR_THREADS_NUM=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset MAPANNOTATOR_PROBE_WITHHOLD_LABEL MAPANNOTATOR_PROBE_FIRST_FALLBACK
for pair in office_g:25 office_g_furnitures:33 office_g_trashbins:25 office_g_furnitures_trashbins:33; do
  name=${pair%:*}; marker=${pair#*:}
  case_dir="$archive/dataset/ipa/$name"
  for arm in control first; do
    work="$out/$name/$arm"; mkdir -p "$work"
    (
      cd "$work"
      if [[ $arm == first ]]; then export MAPANNOTATOR_PROBE_FIRST_FALLBACK="$marker"; fi
      timeout 240 "$cli" "$case_dir/input.pgm" "$case_dir/input.yaml" >trace 2>&1
    )
  done
done
python3 "$repo/quality/office_g_fallback_audit.py" "$archive" "$out" >"$out/report.json"
