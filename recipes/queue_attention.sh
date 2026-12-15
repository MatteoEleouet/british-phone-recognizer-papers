#!/usr/bin/env bash
# Attention limited to a window (METHODOLOGY.md §4.43): outputs of the base and of two fine-tuned recognizers on the test corpora.
# Usage: BENCH_DATA=<bench data folder> ./queue_attention.sh
set -uo pipefail
cd "$(dirname "$0")"
# Check first: a window wider than any utterance must give the stored outputs.
CORPORA=saa ./run.sh logits.py base@a100000-1-24 2>&1 | grep -E "logits written|Traceback|Error"
for run in base k-neutral-cl11-s0 k-synth-cl11-s0; do
  for k in 12 3; do
    for layers in 17-24 9-16 1-8 1-24; do
      CORPORA=saa,l2a,saa-others ./run.sh logits.py "$run@a$k-$layers" 2>&1 | grep -E "logits written|Traceback|Error"
    done
  done
done
echo "attention windows done"
