#!/usr/bin/env bash
# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# timit_labels_eval.py: the readout of §4.57 (TIMIT, dictionary labels against hand labels), on the GPU (run.sh); needs both runs'
# outputs in precomputed/logits (queue_timit_control.sh) and caches their scores in papers/v1/data/scores as second_opinion.sh does.
# Usage: BENCH_DATA=<bench data folder> ./timit_labels_eval.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"
RESULTS_DIR="$here/results" CACHE_DIR="$here/data/scores" "$here/../../run.sh" papers/v1/timit_labels_eval.py /results /cache
