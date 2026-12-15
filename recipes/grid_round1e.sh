#!/usr/bin/env bash
# Round 1 controls (after grid_round1d.sh), asked for by an external review: does the full fine-tuning collapse also
# happen in fp32 (bf16 control)? Does training only the top 8 blocks after the linear probe do as well as LP-FT with
# layer-wise decay (H4)?
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
while docker ps --filter ancestor=pron-hf-base --format '{{.ID}}' | grep -q .; do sleep 15; done
run() {
  local name="$1"; shift
  ./run.sh finetune.py --name "$name" "$@" 2>&1 | grep -E '"best_val_per"|stopped|Traceback'
  ./run.sh logits.py "$name" 2>&1 | grep -E "logits written|Traceback"
}
run r1-full-fp32 --fp32 --batch-seconds 100 --no-augment --lr 5e-6 --epochs 5 --keep-epochs
run r1-lpft-top8 --init r1-head --train-top 8 --no-augment --lr 5e-6 --epochs 8
echo "grid e done"
