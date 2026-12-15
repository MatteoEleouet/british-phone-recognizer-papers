#!/usr/bin/env bash
# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# timit_labels_gpu.py: the readout of §4.57 for one seed of the two recipes, on the GPU through run.sh (its lock). The scores cache is
# copied to precomputed/scores-timit (run.sh mounts the repository read only), so that a run read for the first time is cached there,
# then its scores are copied back to papers/v1/data/scores. Seed 0: the GPU check against the CPU readout (results/timit-labels-gpu-s0.json).
# Another seed: results/timit-labels.json gains « seed <n> ».
# Usage: BENCH_DATA=<bench data folder> ./timit_labels_gpu.sh <seed>
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
seed="${1:?seed}"; cache="${BENCH_DATA:?}/precomputed/scores-timit"
mkdir -p "$cache"
cp "$here"/data/scores/base.* "$here"/data/scores/timit-xlsr.three.* "$cache/"
cp "$here"/data/scores/x-xlsr-timit*-s"$seed".three.* "$cache/" 2>/dev/null || true
cd "$here/../.."
./run.sh papers/v1/timit_labels_gpu.py /out/saa /out/scores-timit "$seed"
cp "$cache"/x-xlsr-timit*-s"$seed".three.* "$here/data/scores/"
if [ "$seed" = 0 ]; then cp "$BENCH_DATA/precomputed/saa/timit-labels-gpu-s0.json" "$here/results/"; else cp "$BENCH_DATA/precomputed/saa/timit-labels.json" "$here/results/timit-labels.json"; fi
