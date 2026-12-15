#!/usr/bin/env bash
# Hand-labelled speech in the app's recipe (METHODOLOGY.md §4.58): k-synth-cl11-s0's recipe (queue_round_k_final.sh, arm) unchanged, plus
# TIMIT TRAIN with its hand labels (timit_labels.py's set timithand) for a quarter of each epoch's audio. One run, then its outputs on
# the corpora the other k-* runs were read on, SynthAnglish (local script, the set is not in the repository) and the readout.
# GPU jobs through run.sh (its lock), the readout's bootstrap included (paper/timit_replay_eval.sh, gpu_bootstrap.py).
# Usage: BENCH_DATA=<bench data folder> ./queue_timit_replay.sh
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
R=k-synthtimit-cl11-s0
done_() { grep -qs '"best_val_per"' "$BENCH_DATA/precomputed/asr/runs/$1/log.jsonl"; }
done_ $R || ./run.sh finetune.py --name $R --fp32 --batch-seconds 100 --no-augment --no-export --lr 5e-6 --steps 2720 --seed 0 --init k-head-cl11-s0 \
  --native-set cl11 --replay-fr 0.5 --replay-set synth-cl11 --extra-set timithand --extra-share 0.25 2>&1 | grep -E '"split"|"epoch"|"best_val_per"|stopped|Traceback|Error'
done_ $R || { echo "$R: training did not finish"; exit 1; }
./run.sh logits.py $R 2>&1 | grep -E "logits written|Traceback|Error"
KEEP_ROWS=1 ./synthanglish.sh timit-replay base k-synth-cl11-s0 $R
./paper/timit_replay_eval.sh timit-replay 2>&1 | tail -150
echo "§4.58 read"
