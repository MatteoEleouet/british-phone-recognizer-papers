#!/usr/bin/env bash
# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# run.sh without the GPU lock: for a queue whose GPU jobs run one after another while other queues hold the lock with
# CPU-only evaluations (no two GPU jobs may run at once: 24 GB). ./run_free.sh <script.py> [args].
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd -W 2>/dev/null || pwd)"
data="${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
script="$1"; shift
MSYS_NO_PATHCONV=1 docker run --rm --gpus all --shm-size 8g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e PYTHONPATH=/src:/src/src:/src/src/core -e L2A_SPEAKERS -e OUT_TAG -e UNMERGED -e SETS -e ALL -v "$here:/src:ro" -v "$data:/data:ro" -v "$data/precomputed:/out" \
  -v pron-hf-cache:/root/.cache/huggingface british-phone-recognizer python -u "/src/$script" /data /out "$@"
