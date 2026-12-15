#!/usr/bin/env bash
# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# run.sh for the external recognizers: same GPU lock and mounts, image british-phone-recognizer-external
# (external/Dockerfile, built once with `docker build -t british-phone-recognizer-external external`).
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd -W 2>/dev/null || pwd)"
data="${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
script="$1"; shift
lock="$here/.gpu.lock"
until mkdir "$lock" 2>/dev/null; do
  holder="$(cat "$lock/pid" 2>/dev/null || true)"
  if [ -n "$holder" ] && ! kill -0 "$holder" 2>/dev/null; then rm -rf "$lock"; continue; fi
  sleep 10
done
echo $$ > "$lock/pid"
trap 'rm -rf "$lock"' EXIT
MSYS_NO_PATHCONV=1 docker run --rm --gpus all --shm-size 8g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e PYTHONPATH=/src:/src/src:/src/src/core -v "$here:/src:ro" -v "$data:/data:ro" -v "$data/precomputed:/out" \
  -v pron-hf-cache:/root/.cache/huggingface british-phone-recognizer-external python -u "/src/$script" /data /out "$@"
