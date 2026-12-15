#!/usr/bin/env bash
# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# timit_replay_eval.py: the readout of §4.58 (the app's recipe with TIMIT's hand-labelled speech replayed), on the GPU through run.sh (its
# lock): the AUC of every draw and the written share's draws on CUDA (gpu_bootstrap.py). Needs the three runs' scores in papers/v1/data/scores
# (second_opinion.py's cache; the new run's were cached by its first reading) and the bench report saa/<report>.json written with
# KEEP_ROWS=1 (its name, without .json, is the bench's local prefix and tag). Writes precomputed/saa/timit-replay.json, copied to papers/v1/results.
# Usage: BENCH_DATA=<bench data folder> ./timit_replay_eval.sh <bench report name> [--check]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../.."
./run.sh papers/v1/timit_replay_eval.py /out/saa /src/papers/v1/data/scores "$@"
case " $* " in *" --check "*) ;; *) cp "${BENCH_DATA:?}/precomputed/saa/timit-replay.json" "$here/results/timit-replay.json";; esac
