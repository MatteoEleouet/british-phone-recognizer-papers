#!/usr/bin/env bash
# Round 1, second part (after grid_round1.sh): S3 (layer-wise learning-rate decay), which the first grid missed, and
# CR-CTC (Yao et al. 2025), alone and on LP-FT. Same settings otherwise. BENCH_DATA = the bench data folder.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
while docker ps --filter ancestor=pron-hf-base --format '{{.ID}}' | grep -q .; do sleep 15; done
COMMON="--lr 5e-6 --epochs 5 --keep-epochs"
run() {
  local name="$1"; shift
  ./run.sh finetune.py --name "$name" "$@" 2>&1 | grep -E '"best_val_per"|stopped|Traceback'
  ./run.sh logits.py "$name" 2>&1 | grep -E "logits written|Traceback"
}
run r1-llrd --llrd 0.85 --no-augment $COMMON                                       # S3
run r1-crctc --crctc 0.2 --batch-seconds 120 $COMMON                               # CR-CTC with time masking
run r1-lpft-crctc --init r1-head --crctc 0.2 --batch-seconds 120 $COMMON           # LP-FT + CR-CTC
echo "grid b done"
