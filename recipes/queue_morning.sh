#!/usr/bin/env bash
# Rounds 3b and 6 (METHODOLOGY.md §4.3 deviation, §4.6). Their GPU jobs run now, one after another, without the GPU
# lock (run_free.sh): the night queues hold it with CPU-only evaluations. Their evaluations (CPU, run_cpu.sh) wait for
# the final queue (AFTER / AFTER_MARK), whose broad-phone outputs they must not race.
#   3b: layer-weighted probes again, uniform mixing weights with their own learning rate (OUT_TAG -lw2).
#   6:  two more seeds of f1-lpft and r5-lpft-l2a, head stage included (OUT_TAG -seeds).
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
run() {
  local name="$1"; shift
  if ! grep -qs '"best_val_per"' "$BENCH_DATA/precomputed/asr/runs/$name/log.jsonl"; then
    ./run_free.sh finetune.py --name "$name" "$@" 2>&1 | grep -E '"best_val_per"|stopped|Traceback'
  fi
  ./run_free.sh logits.py "$name" 2>&1 | grep -E "logits written|Traceback"
}
LW="--fp32 --batch-seconds 100 --unfreeze head --no-augment --lr 1e-4 --epochs 5 --layer-weights --layer-init uniform --mix-lr-scale 100"
run f1-lw2-head $LW
run f1-lw2-head-l2a $LW --replay-fr 0.3 --replay-set l2a
F="--fp32 --batch-seconds 100 --no-augment --lr 5e-6 --epochs 8"
H="--fp32 --batch-seconds 100 --unfreeze head --no-augment --lr 1e-4 --epochs 3"
for s in 1 2; do
  run "f1-head-s$s" $H --seed "$s"
  run "f1-lpft-s$s" $F --init "f1-head-s$s" --seed "$s"
  run "r5-head-l2a-s$s" $H --replay-fr 0.3 --replay-set l2a --seed "$s"
  run "r5-lpft-l2a-s$s" $F --init "r5-head-l2a-s$s" --replay-fr 0.3 --replay-set l2a --seed "$s"
done
echo "training done"
if [ -n "${AFTER:-}" ]; then until grep -qE "${AFTER_MARK:?}" "$AFTER" 2>/dev/null; do sleep 30; done; fi
HELD=ABA,ASI,HJK,BWC,EBVS,HQTV
M="base f1-head f1-lw-head f1-lw2-head f1-lw2-head-l2a"
OUT_TAG=-lw2 ./run_cpu.sh saa_posterior.py $M 2>&1 | grep -E "Traceback"
OUT_TAG=-lw2 L2A_SPEAKERS=$HELD ./run_cpu.sh l2a_posterior.py $M 2>&1 | grep -E "recognizers|Traceback"
S="f1-lpft-s1 f1-lpft-s2 r5-lpft-l2a-s1 r5-lpft-l2a-s2 f1-lpft"
./run_cpu.sh group_broad.py $S 2>&1 | grep -E "Traceback"
M="base f1-lpft f1-lpft-s1 f1-lpft-s2 r5-lpft-l2a r5-lpft-l2a-s1 r5-lpft-l2a-s2"
B=$(for m in $M; do printf '%s-broad ' "$m"; done)
OUT_TAG=-seeds ./run_cpu.sh saa_posterior.py $M $B 2>&1 | grep -E "Traceback"
OUT_TAG=-seeds L2A_SPEAKERS=$HELD ./run_cpu.sh l2a_posterior.py $M $B 2>&1 | grep -E "recognizers|Traceback"
cp "$BENCH_DATA/precomputed/asr/per_eval.json" "$BENCH_DATA/precomputed/asr/per_eval-night.json"
./run_cpu.sh per_eval.py base f1-lpft f1-lpft-s1 f1-lpft-s2 r5-lpft-l2a r5-lpft-l2a-s1 r5-lpft-l2a-s2 f1-lw2-head f1-lw2-head-l2a 2>&1 | grep -E "PER|rror"
mv "$BENCH_DATA/precomputed/asr/per_eval.json" "$BENCH_DATA/precomputed/asr/per_eval-morning.json"
cp "$BENCH_DATA/precomputed/asr/per_eval-night.json" "$BENCH_DATA/precomputed/asr/per_eval.json"
echo "morning queue done"
