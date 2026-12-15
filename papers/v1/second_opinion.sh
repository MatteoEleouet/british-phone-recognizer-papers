#!/usr/bin/env bash
# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# second_opinion.py: the paper's recognizers alone and averaged with the base, on every test set, on the GPU (run.sh). Their outputs
# must be in precomputed/logits (logits.py, CORPORA=saa-others for the 972 new learners); scores are cached in papers/v1/data/scores.
# Usage: BENCH_DATA=<bench data folder> ./second_opinion.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"
mkdir -p "$here/data/scores"
RESULTS_DIR="$here/results" CACHE_DIR="$here/data/scores" "$here/../../run.sh" papers/v1/second_opinion.py /results /cache
