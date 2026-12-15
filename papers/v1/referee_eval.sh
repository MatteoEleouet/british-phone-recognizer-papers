#!/usr/bin/env bash
# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# referee_eval.py: descriptive re-analyses asked by the referee (per-speaker gains, sign test, λ chosen on L2-ARCTIC, two seeds
# pooled, unit subsets, Holm), on the GPU (run.sh); needs the scores cached by second_opinion.sh in papers/v1/data/scores.
# Usage: BENCH_DATA=<bench data folder> ./referee_eval.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"
RESULTS_DIR="$here/results" CACHE_DIR="$here/data/scores" "$here/../../run.sh" papers/v1/referee_eval.py /results /cache
