#!/usr/bin/env bash
# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# Runs one GPU script in Docker: ./run.sh <script.py> [args]. A submit-and-wait on the GPU queue (gpuq.sh, which holds the
# container, the admission by video memory, the GPU-VERIFIED gate and the watchdog): the job's output is streamed here and
# run.sh exits with its status (3 refused, 4 stopped by the watchdog, 130 cancelled). Stopping run.sh cancels the job.
# BENCH_DATA = the application's pronunciation bench data folder (corpora read only, as /data; its precomputed folder as /out).
# GPU_MEM_GB: the video memory this job may take, in GB (default 18 for finetune.py, 8 otherwise). GPU_VERIFY=1: a supervised
# first run of a script not yet marked GPU-VERIFIED (it goes first). Passed to the container: L2A_SPEAKERS, OUT_TAG, UNMERGED,
# CORPORA, ORT_PROVIDER, DECIMALS, BENCH_AUDIO; OUT_DIR, another folder as /out; RESULTS_DIR and CACHE_DIR, mounted as /results
# and /cache; SYNTH_DIR, the private synthetic bench, read only as /bench (BENCH_AUDIO: its audio folder mounted over /bench/wav).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
script="$1"; shift
opts=(--owner $$ --name "$script")
[ "${GPU_VERIFY:-}" = 1 ] && opts+=(--verify)
id="$("$here/gpuq.sh" submit "${opts[@]}" -- "$script" "$@")" || exit $?
# The follower runs in the background so that a signal reaches the trap at once (bash defers traps behind a foreground child).
"$here/gpuq.sh" wait --follow "$id" & follower=$!
trap 'kill "$follower" 2>/dev/null; "$here/gpuq.sh" cancel "$id" >/dev/null 2>&1; exit 130' INT TERM HUP
wait "$follower"
