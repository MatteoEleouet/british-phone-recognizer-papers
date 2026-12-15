#!/usr/bin/env bash
# Same audio, other labels (METHODOLOGY.md §4.57): XLS-R on TIMIT TRAIN with dictionary labels, then with TIMIT's hand labels
# (timit_labels.py first), the recipe of the earlier controls; each run's outputs on the test corpora, its vocabulary beside them.
# Usage: BENCH_DATA=<bench data folder> ./queue_timit_control.sh [seed]   (seed 1: §4.59)
set -uo pipefail
cd "$(dirname "$0")"
seed="${1:-0}"
for r in x-xlsr-timitdict-s$seed x-xlsr-timithand-s$seed; do
  set_name="${r#x-xlsr-}"; set_name="${set_name%-s$seed}"
  ./run.sh finetune.py --name $r --encoder facebook/wav2vec2-xls-r-300m --unfreeze all --lr 3e-5 --steps 10000 --batch-seconds 100 --eval-every 500 \
    --fp32 --no-export --native-set "$set_name" --seed "$seed" 2>&1 | grep -E '"per"|val_per|stopped|Traceback|Error' | tail -40
  CORPORA=saa,l2a,saa-others ./run.sh logits.py $r 2>&1 | grep -E "logits written|Traceback|Error"
  cp "$BENCH_DATA/precomputed/asr/${set_name}_vocab.json" "$BENCH_DATA/precomputed/logits/$r/vocab.json" && echo "$r: vocabulary placed"
done
