#!/usr/bin/env bash
# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# weights.py: AUC of the base averaged with a partner under every weight (exploratory, in hindsight), on the GPU (run.sh); needs the
# scores cached by second_opinion.sh in papers/v1/data/scores.
# Usage: BENCH_DATA=<bench data folder> ./weights.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"
RESULTS_DIR="$here/results" CACHE_DIR="$here/data/scores" "$here/../../run.sh" papers/v1/weights.py /results /cache
