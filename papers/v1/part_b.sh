#!/usr/bin/env bash
# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# When the GPU runs have landed: the main recognizers' outputs (kept on disk by their owner, precomputed/logits/<run>/saa and
# l2a) are scored without blank, decoded and read with connected speech; then the final snapshot (controls, sizes and
# segmentation-free scores included), the other analyses and the PDF. CPU only; nothing outside papers/v1/ is written or
# deleted. Can be started again: what is already scored is skipped, what is not there yet stays \pending.
# Usage: BENCH_DATA=<bench data folder> ./part_b.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
"$here/extra.sh" main; "$here/score_cached.sh"; "$here/extra.sh" eval connected checks; "$here/build.sh"
