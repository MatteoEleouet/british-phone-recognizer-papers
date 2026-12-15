#!/usr/bin/env bash
# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# The control of SECOND_OPINION_PLAN.md: the TIMIT recognizer's encoder and recipe, on native speech with dictionary labels.
# Usage: BENCH_DATA=<bench data folder> ./second_encoder.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
r=x-xlsr-cl3-s0
./run.sh finetune.py --name $r --encoder facebook/wav2vec2-xls-r-300m --unfreeze all --lr 3e-5 --steps 10000 --batch-seconds 100 --eval-every 500 \
  --fp32 --no-export --native-set cl3 --seed 0 2>&1 | grep -E '"per"|val_per|stopped|Traceback|Error' | tail -40
CORPORA=saa,l2a,saa-others ./run.sh logits.py $r 2>&1 | grep -E "logits written|Traceback|Error"
