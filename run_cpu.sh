#!/usr/bin/env bash
# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# CPU runs are refused: computation goes on the GPU through ./run.sh (torch on CUDA; bootstraps through gpu_bootstrap.py).
# A step that truly cannot use the GPU (no array work: file copies, JSON reshaping) needs ALLOW_CPU=1 and gets one core.
# Usage: ALLOW_CPU=1 ./run_cpu.sh <script.py> [args]. Passes L2A_SPEAKERS and OUT_TAG.
set -euo pipefail
if [ "${ALLOW_CPU:-}" != "1" ]; then
  echo "run_cpu.sh: refused. Port the computation to the GPU (torch on CUDA) and run it with ./run.sh." >&2
  exit 2
fi
here="$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd)"
data="${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
script="$1"; shift
if [ ! -f "$here/$script" ]; then
  for sub in src src/core src/eval src/mech src/data_prep src/tools src/acoustics src/f1; do
    [ -f "$here/$sub/$script" ] && { script="$sub/$script"; break; }
  done
fi
MSYS_NO_PATHCONV=1 docker run --rm --cpus 1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e NUMEXPR_NUM_THREADS=1 \
  -e L2A_SPEAKERS -e OUT_TAG -e UNMERGED -e FUSE -e PYTHONPATH=/src:/src/src:/src/src/core -v "$here:/src:ro" -v "$data:/data:ro" -v "$data/precomputed:/out" \
  british-phone-recognizer python -u "/src/$script" /data /out "$@"
