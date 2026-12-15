#!/usr/bin/env bash
# S8, L1-preserving replay (METHODOLOGY §4): LP-FT + layer-wise decay (the round-1 winner) with 20 % of each epoch's
# audio from French native speech (fr_labels.py). Same settings as r1-lpft-llrd otherwise.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
# Wait for any research GPU container (by command: an image rebuilt mid-run loses its name), then run.sh's lock.
while docker ps --no-trunc --format '{{.Command}}' | grep -qE '/src/(finetune|logits|wise|analyse|per_eval|saa_|fr_)'; do sleep 15; done
./run.sh finetune.py --name r1-lpft-llrd-fr20 --init r1-head --llrd 0.85 --replay-fr 0.2 --no-augment --lr 5e-6 --epochs 8 --keep-epochs 2>&1 | grep -E '"best_val_per"|stopped|Traceback'
./run.sh logits.py r1-lpft-llrd-fr20 2>&1 | grep -E "logits written|Traceback"
echo "s8 done"
