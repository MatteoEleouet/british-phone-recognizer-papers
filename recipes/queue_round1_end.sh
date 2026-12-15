#!/usr/bin/env bash
# The end of round 1 as one sequential queue (one shell, so one GPU job at a time by construction): after S8, the two
# controls asked for by the external review, then every finalist's outputs on the Speech Accent Archive speakers and
# their evaluation (fidelity, over-normalisation). BENCH_DATA = the bench data folder.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
while docker ps --no-trunc --format '{{.Command}}' | grep -qE '/src/(finetune|logits|wise|analyse|per_eval|saa_|fr_)'; do sleep 20; done
run() {
  local name="$1"; shift
  ./run.sh finetune.py --name "$name" "$@" 2>&1 | grep -E '"best_val_per"|stopped|Traceback'
  ./run.sh logits.py "$name" 2>&1 | grep -E "logits written|Traceback"
}
run r1-full-fp32 --fp32 --batch-seconds 100 --no-augment --lr 5e-6 --epochs 5 --keep-epochs   # bf16 control
run r1-lpft-top8 --init r1-head --train-top 8 --no-augment --lr 5e-6 --epochs 8                # H4 control
for m in base r1-head r1-lpft r1-lpft-llrd r1-full r1-llrd r1-lpft-llrd-fr20; do
  ./run.sh logits.py "$m" 2>&1 | grep -E "logits written|Traceback"
done
./run.sh logits.py gbphone /data/gbphone/GBPhone/checkpoint-2300 2>&1 | grep -E "logits written|Traceback"
./run.sh saa_eval.py base r1-head r1-lpft r1-lpft-llrd r1-lpft-llrd-fr20 r1-full r1-llrd gbphone 2>&1 | grep -vi warn | tail -60
echo "queue done"
