#!/usr/bin/env bash
# Round 1, seeds (METHODOLOGY §4: finalists re-run with 3 seeds): the linear probe and LP-FT + layer-wise decay with
# seeds 1 and 2 (seed 0 is r1-head / r1-lpft-llrd), and LP-FT alone with seeds 1 and 2 (seed 0 is r1-lpft).
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
while docker ps --filter ancestor=pron-hf-base --format '{{.ID}}' | grep -q .; do sleep 15; done
run() {
  local name="$1"; shift
  ./run.sh finetune.py --name "$name" "$@" 2>&1 | grep -E '"best_val_per"|stopped|Traceback'
  ./run.sh logits.py "$name" 2>&1 | grep -E "logits written|Traceback"
}
for seed in 1 2; do
  run "r1-head-s$seed" --unfreeze head --no-augment --lr 1e-4 --epochs 3 --seed "$seed"
  run "r1-lpft-llrd-s$seed" --init "r1-head-s$seed" --llrd 0.85 --no-augment --lr 5e-6 --epochs 8 --seed "$seed"
  run "r1-lpft-s$seed" --init "r1-head-s$seed" --no-augment --lr 5e-6 --epochs 5 --seed "$seed"
done
echo "grid d done"
