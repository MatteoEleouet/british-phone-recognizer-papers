#!/usr/bin/env bash
# Round 1, third part (after grid_round1b.sh): layer-wise learning-rate decay was the first full fine-tuning to stay
# stable for five epochs and still improving (r1-llrd); combine it with LP-FT, and run it longer.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
while docker ps --filter ancestor=pron-hf-base --format '{{.ID}}' | grep -q .; do sleep 15; done
run() {
  local name="$1"; shift
  ./run.sh finetune.py --name "$name" "$@" 2>&1 | grep -E '"best_val_per"|stopped|Traceback'
  ./run.sh logits.py "$name" 2>&1 | grep -E "logits written|Traceback"
}
run r1-lpft-llrd --init r1-head --llrd 0.85 --no-augment --lr 5e-6 --epochs 8 --keep-epochs   # LP-FT + S3
run r1-llrd-10ep --llrd 0.85 --no-augment --lr 5e-6 --epochs 10 --keep-epochs                # S3, longer
./run.sh logits.py base 2>&1 | grep -E "logits written|Traceback"                              # base on asr-val too
echo "grid c done"
