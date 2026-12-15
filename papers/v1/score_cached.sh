#!/usr/bin/env bash
# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# Rescores the recognizers whose per-phone scores are cached (precomputed/core/*.npz), on the GPU (run.sh), and copies the other
# result files the paper reads into papers/v1/results. Nothing is written to the bench data folder.
# Usage: BENCH_DATA=<bench data folder> ./score_cached.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"
P="${BENCH_DATA:?set BENCH_DATA to the bench data folder}/precomputed"
work="$here/.work"; rm -rf "$work"; mkdir -p "$work"/{saa,l2a,asr/runs,core} "$here/results"
cp "$P/saa/speakers.json" "$work/saa/"; cp "$P/l2a/utterances.json" "$work/l2a/"
cp "$P/asr/calibration.json" "$P"/asr/labels.json "$P"/asr/cl*_labels.json "$P"/asr/{neutral,synth,wide,wide25}-cl11_labels.json "$work/asr/"
cp "$P"/core/{base,koel,koel+base,app-base,app-synth,r11-lpft-l2a-only}.npz "$work/core/"
# A seed enters once every arm of its size has it, so that the arms compared always have the same seeds.
for size in cl1 cl3 cl5 cl11 cl21; do for seed in 0 1 2; do
  kinds="neutral synth"; [ "$size" = cl11 ] && kinds="neutral synth wide"
  complete=1; for k in $kinds; do [ -f "$P/core/k-$k-$size-s$seed.npz" ] || complete=0; done
  if [ $complete = 1 ]; then for k in $kinds; do cp "$P/core/k-$k-$size-s$seed.npz" "$work/core/"; done; fi
done; done
for f in k-plain-cl11-s0 k-plain-cl11-s0-w500 k-plain-b500-cl11-s0 base-w500; do [ ! -f "$P/core/$f.npz" ] || cp "$P/core/$f.npz" "$work/core/"; done
[ ! -f "$P/saa/sf.json" ] || cp "$P/saa/sf.json" "$here/results/saa-sf.json"  # segmentation-free scores (sf_score.py)
cp "$P"/core/l-*.npz "$P"/core/dev-{base,k-,l-}*.npz "$work/core/"
for r in "$P"/asr/runs/{k,l}-*; do mkdir -p "$work/asr/runs/$(basename "$r")"; cp "$r/log.jsonl" "$work/asr/runs/$(basename "$r")/"; done
for f in eval-externals eval-r11 eval-r12 posterior-merged posterior-r9 retrieval tts_counterfactual vot learned-r7c; do cp "$P/saa/$f.json" "$here/results/saa-$f.json"; done
cp "$P/l2a/posterior-night.json" "$here/results/l2a-posterior-night.json"
cp "$P/l2a/posterior-ABA-ASI-HJK-BWC-EBVS-HQTV-seeds.json" "$here/results/l2a-heldout-seeds.json"
for t in testB testC; do cp "$P/l2a/posterior-ABA-ASI-HJK-BWC-EBVS-HQTV-$t.json" "$here/results/l2a-heldout-$t.json"; done
for f in "$P"/asr/per_eval-{night,morning}.json; do cp "$f" "$here/results/asr-$(basename "$f")"; done
# Counting (corpus_counts.py) has no array work: one core, no GPU. Everything that computes goes through run.sh on CUDA, with
# the work folder as /out and papers/v1/results as /results.
MSYS_NO_PATHCONV=1 docker run --rm --cpus 1 -e PYTHONPATH=/src:/src/src:/src/src/core -v "$here/../..:/src:ro" -v "$BENCH_DATA:/data:ro" -v "$work:/out" -v "$here/results:/results" british-phone-recognizer python -u /src/papers/v1/corpus_counts.py /data /out /results
gpu() { OUT_DIR="$work" RESULTS_DIR="$here/results" "$here/../../run.sh" "$@"; }
# core_eval.py and dev_eval.py round to 4 decimals; 6 here, so that the paper rounds once.
DECIMALS=6 gpu src/core/core_eval.py | grep -v '^$'; cp "$work/saa/core.json" "$here/results/core.json"
DECIMALS=6 gpu src/eval/dev_eval.py $(cd "$work/core"; ls dev-*.npz | sed 's/^dev-//; s/\.npz$//' | grep -v '^base$' | sed '1i base'); cp "$work/core/dev.json" "$here/results/dev.json"
D=$(cd "$work/core"; ls dev-*.npz | sed 's/^dev-//; s/\.npz$//')
for ref in l-ssl-s0 k-wide-cl11-s0; do DECIMALS=6 gpu src/eval/dev_eval.py $ref $(echo "$D" | grep -vx $ref); cp "$work/core/dev.json" "$here/results/dev-vs-$ref.json"; done
gpu papers/v1/curves.py /results
# Reading training logs (JSON lines) has no array work: one core, no GPU.
MSYS_NO_PATHCONV=1 docker run --rm --cpus 1 -v "$here:/paper:ro" -v "$BENCH_DATA/precomputed/asr/runs:/runs:ro" -v "$here/results:/results" python:3.12-slim python /papers/v1/training_logs.py /runs /results/training_logs.json
date -u +%Y-%m-%dT%H:%MZ > "$here/results/SNAPSHOT"
rm -rf "$work"
