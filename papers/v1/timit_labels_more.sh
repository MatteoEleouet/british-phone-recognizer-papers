#!/usr/bin/env bash
# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# timit_labels_more.py: exploratory additions to the readout of §4.57 (r-coloured vowels left out; weights of the partner), on the GPU
# through run.sh (its lock). Needs the scores cached in papers/v1/data/scores and results/weights.json, timit-labels.json.
# Writes precomputed/saa/timit-labels.json, copied to papers/v1/results.
# Usage: BENCH_DATA=<bench data folder> ./timit_labels_more.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../.."
./run.sh papers/v1/timit_labels_more.py /out/saa /src/papers/v1/data/scores
cp "${BENCH_DATA:?}/precomputed/saa/timit-labels.json" "$here/results/timit-labels.json"
