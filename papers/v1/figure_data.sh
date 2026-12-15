#!/usr/bin/env bash
# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# figure_data.py: what the recognizers do where the new learners err, for three figures, on the GPU (run.sh); needs the outputs on
# the 972 learners in precomputed/logits and the scores cached by second_opinion.sh in papers/v1/data/scores.
# Usage: BENCH_DATA=<bench data folder> ./figure_data.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"
RESULTS_DIR="$here/results" CACHE_DIR="$here/data/scores" "$here/../../run.sh" papers/v1/figure_data.py /results /cache
