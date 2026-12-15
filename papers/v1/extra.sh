#!/usr/bin/env bash
# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# The analyses beyond core_eval.py, on the GPU (run.sh), from outputs already on disk: rescoring in the final notation (cached in
# papers/v1/data/scores, git-ignored), breakdowns, decodings, connected speech, scores learned from human labels.
# Needs score_cached.sh first (it fills papers/v1/results and says which seeds are complete).
# Usage: BENCH_DATA=<bench data folder> ./extra.sh [rescore] [main] [eval] [connected] [checks] [learned]   (default: all)
set -euo pipefail
here="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"
steps="${*:-rescore main eval connected checks learned}"; mkdir -p "$here/data/scores"
run() { RESULTS_DIR="$here/results" CACHE_DIR="$here/data/scores" "$here/../../run.sh" "$@"; }
for s in $steps; do case $s in
  rescore) run papers/v1/rescore.py /cache ;;
  eval) run papers/v1/extra_eval.py /cache /results ;;
  connected) todo=""; for r in base koel r11-lpft-l2a-only r12-lpft-human l-asr-s0 app-synth; do [ -f "$here/data/scores/$r.connected.json" ] || todo="$todo $r"; done
    run papers/v1/connected.py /results /cache $todo ;;
  main) # The recognizers of the main experiment, when their outputs are on disk and complete (65 recordings, 3 123 utterances).
    L="$BENCH_DATA/precomputed/logits"; S="$here/data/scores"
    for r in k-{neutral,synth,wide}-cl11-s{0,1,2} k-plain-cl11-s0 k-head-cl11-s0 l-asr-s{1,2} k-plain-cl11-s0-w500 k-plain-b500-cl11-s0 base-w500; do
      at=""; for d in "$r" "sf-$r"; do # sf_score.py writes its own copy of the outputs under sf-<run>
        [ "$(ls "$L/$d/l2a" 2>/dev/null | wc -l)" = 3123 ] && [ "$(ls "$L/$d/saa" 2>/dev/null | wc -l)" -ge 57 ] && { at="$d"; break; }; done
      [ -n "$at" ] || { [ -f "$S/$r.blank.npz" ] || echo "$r: outputs not there"; continue; }
      [ -f "$S/$r.blank.npz" ] || run papers/v1/scoring_checks.py /results /cache only "$at"
      [ -f "$S/$r.decoded.json" ] || run papers/v1/rescore.py /cache decode "$at"
      [ -f "$S/$r.connected.json" ] || [ "$(ls "$L/$at/saa" | grep -c phonon)" != 8 ] || run papers/v1/connected.py /results /cache "$at"
    done ;;
  checks) run papers/v1/scoring_checks.py /results /cache base l-asr-s0 app-synth koel gbphone zipa xeus powsm f1-lpft f1-lpft-s1 f1-lpft-s2 d1-lpft-synth d1-lpft-synth-s1 \
    f1-head w2vbert-probe ;;
  learned) # learned_scoring.py with merged spellings (its MERGED switch: merged posteriors, broad spellings and broad Archive
    # phones), writing to /results: a patched copy, the original is not touched (the copy keeps its GPU-VERIFIED header).
    sed -e 's/^MERGED = False/MERGED = True/' \
        -e 's/(out \/ "saa" \/ f"learned/(Path("\/results") \/ f"learned/' "$here/../../src/eval/learned_scoring.py" > "$here/data/learned_merged.py"
    grep -q '^MERGED = True' "$here/data/learned_merged.py" && grep -q 'Path("/results") / f"learned' "$here/data/learned_merged.py" \
      || { echo "learned: the patch no longer applies to learned_scoring.py"; exit 1; }
    run papers/v1/data/learned_merged.py base ;;
esac; done
