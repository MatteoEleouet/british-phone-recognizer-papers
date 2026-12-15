#!/usr/bin/env bash
# Round 1 again in fp32 (after queue_precision.sh): r1-full-fp32 reached 7.2 % without collapsing where every bf16
# full fine-tuning collapsed; the finalists are re-run in fp32 with the same 100 s batches.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
while docker ps --no-trunc --format '{{.Command}}' | grep -qE '/src/(finetune|logits|wise|analyse|per_eval|saa_|fr_)'; do sleep 20; done
run() {
  local name="$1"; shift
  ./run.sh finetune.py --name "$name" --fp32 --batch-seconds 100 "$@" 2>&1 | grep -E '"best_val_per"|stopped|Traceback'
  ./run.sh logits.py "$name" 2>&1 | grep -E "logits written|Traceback"
}
run f1-head --unfreeze head --no-augment --lr 1e-4 --epochs 3
run f1-lpft --init f1-head --no-augment --lr 5e-6 --epochs 8 --keep-epochs
run f1-lpft-llrd --init f1-head --llrd 0.85 --no-augment --lr 5e-6 --epochs 8 --keep-epochs
run f1-full-8ep --no-augment --lr 5e-6 --epochs 8 --keep-epochs
echo "fp32 grid done"
