#!/usr/bin/env bash
# Round 2, fp32: L1-preserving replay from a probe trained with French too, French only (fr) against French and six
# other MLS languages (ml, the PRiSM hypothesis), at 20 % and 40 %, on LP-FT + LLRD and on LP-FT; then SpecAugment and
# CR-CTC now that bf16 no longer breaks them, and an fp16 + gradient-scaler control (is it bf16 alone?).
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
run() {
  local name="$1"; shift
  ./run.sh finetune.py --name "$name" "$@" 2>&1 | grep -E '"best_val_per"|stopped|Traceback'
  ./run.sh logits.py "$name" 2>&1 | grep -E "logits written|Traceback"
}
[ -f "$BENCH_DATA/precomputed/asr/ml_labels.json" ] || ./run.sh fr_labels.py 300 ml 2>&1 | grep -E "kept of|^ml |Traceback"
F="--fp32 --batch-seconds 100 --no-augment --lr 5e-6 --epochs 8 --keep-epochs --init f1-head-fr20"
run f1-head-fr20 --fp32 --batch-seconds 100 --unfreeze head --replay-fr 0.2 --no-augment --lr 1e-4 --epochs 3
run f1-lpft-llrd-fr20 $F --llrd 0.85 --replay-fr 0.2
run f1-lpft-llrd-ml20 $F --llrd 0.85 --replay-fr 0.2 --replay-set ml
run f1-lpft-fr20 $F --replay-fr 0.2
run f1-lpft-ml20 $F --replay-fr 0.2 --replay-set ml
run f1-lpft-llrd-fr40 $F --llrd 0.85 --replay-fr 0.4
run f1-lpft-llrd-ml40 $F --llrd 0.85 --replay-fr 0.4 --replay-set ml
run f1-full-aug --fp32 --batch-seconds 100 --lr 5e-6 --epochs 8 --keep-epochs
run f1-crctc --fp32 --batch-seconds 60 --crctc 0.2 --lr 5e-6 --epochs 8 --keep-epochs
run r1-full-fp16 --fp16 --batch-seconds 100 --no-augment --lr 5e-6 --epochs 5
echo "fp32 b done"
