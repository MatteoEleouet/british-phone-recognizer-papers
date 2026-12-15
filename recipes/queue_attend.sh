#!/usr/bin/env bash
# One training run from the mechanism (METHODOLOGY.md §4.49): the control k-plain-cl11-s0's recipe with layers 9 to 16
# limited to three frames each side in training and validation, then its outputs read with the same limit; for the
# comparison, the free control read with the limit at inference only, and free (its outputs are deleted after scoring).
# Usage: BENCH_DATA=<bench data folder> ./queue_attend.sh
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
A="$BENCH_DATA/precomputed/asr"
[ -d "$A/runs/k-head-cl11-s0/ckpt-best" ] && [ -f "$A/cl11_labels.json" ] && [ -f "$A/audio-cl11-train.npz" ] \
  || { echo "missing k-head-cl11-s0 or the set cl11 under $A"; exit 1; }
r=k-plain-a3m-cl11-s0
# queue_round_k_final.sh's control, plus the limit.
grep -qs '"best_val_per"' "$A/runs/$r/log.jsonl" || ./run.sh finetune.py --name "$r" --fp32 --batch-seconds 100 --no-augment --no-export \
  --lr 5e-6 --steps 2720 --seed 0 --init k-head-cl11-s0 --native-set cl11 --attend 3-9-16 2>&1 | grep -E '"best_val_per"|stopped|Traceback|Error'
[ -d "$A/runs/$r/ckpt-best" ] || { echo "$r: no checkpoint"; exit 1; }
CORPORA=saa,l2a,saa-others ./run.sh logits.py "$r@a3-9-16" 2>&1 | grep -E "logits written|warning|Traceback|Error"
CORPORA=saa,l2a,saa-others ./run.sh logits.py k-plain-cl11-s0@a3-9-16 2>&1 | grep -E "logits written|warning|Traceback|Error"
for c in saa l2a saa-others; do
  [ -d "$BENCH_DATA/precomputed/logits/k-plain-cl11-s0/$c" ] && continue
  CORPORA=saa,l2a,saa-others ./run.sh logits.py k-plain-cl11-s0 2>&1 | grep -E "logits written|warning|Traceback|Error"
  break
done
echo "attention limited in training done"
