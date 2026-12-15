#!/usr/bin/env bash
# Precision control (after queue_round1_end.sh): r1-full-fp32 used 100 s batches (fp32 memory), twice the steps of the
# 200 s bf16 runs; the same run in bf16 with 100 s batches separates precision from batch size.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
while docker ps --no-trunc --format '{{.Command}}' | grep -qE '/src/(finetune|logits|wise|analyse|per_eval|saa_|fr_)'; do sleep 20; done
./run.sh finetune.py --name r1-full-bf16-b100 --batch-seconds 100 --no-augment --lr 5e-6 --epochs 5 --keep-epochs 2>&1 | grep -E '"best_val_per"|stopped|Traceback'
./run.sh logits.py r1-full-bf16-b100 2>&1 | grep -E "logits written|Traceback"
echo "precision done"
