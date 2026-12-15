#!/usr/bin/env bash
# The control matched to the TIMIT recognizer (METHODOLOGY.md §4.41): XLS-R on American read speech with dictionary labels
# (us_labels.py first), its outputs on the test corpora, its vocabulary beside them.
# Usage: BENCH_DATA=<bench data folder> ./queue_us_control.sh
set -uo pipefail
cd "$(dirname "$0")"
r=x-xlsr-us3-s0
./run.sh finetune.py --name $r --encoder facebook/wav2vec2-xls-r-300m --unfreeze all --lr 3e-5 --steps 10000 --batch-seconds 100 --eval-every 500 \
  --fp32 --no-export --native-set us3 --seed 0 2>&1 | grep -E '"per"|val_per|stopped|Traceback|Error' | tail -40
CORPORA=saa,l2a,saa-others ./run.sh logits.py $r 2>&1 | grep -E "logits written|Traceback|Error"
cp "$BENCH_DATA/precomputed/asr/us3_vocab.json" "$BENCH_DATA/precomputed/logits/$r/vocab.json" && echo "vocabulary placed"
