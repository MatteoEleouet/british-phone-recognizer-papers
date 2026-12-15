#!/usr/bin/env bash
# Round 11 (METHODOLOGY.md §4.11): L2-ARCTIC's human-perceived phones alone, no G2P-labelled natives.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
run() {
  local name="$1"; shift
  if ! grep -qs '"best_val_per"' "$BENCH_DATA/precomputed/asr/runs/$name/log.jsonl"; then
    ./run.sh finetune.py --name "$name" "$@" 2>&1 | grep -E '"best_val_per"|stopped|Traceback'
  fi
  ./run.sh logits.py "$name" 2>&1 | grep -E "logits written|Traceback"
}
C="--fp32 --batch-seconds 100 --no-augment --no-native --replay-fr 0.5 --replay-set l2a"
run r11-head-l2a-only $C --unfreeze head --lr 1e-4 --epochs 10
run r11-lpft-l2a-only $C --lr 5e-6 --epochs 8 --init r11-head-l2a-only
./run_cpu.sh group_broad.py r11-head-l2a-only r11-lpft-l2a-only 2>&1 | grep -E "broad|Traceback"
M="base base-broad r11-head-l2a-only r11-lpft-l2a-only r11-head-l2a-only-broad r11-lpft-l2a-only-broad r5-lpft-l2a koel"
OUT_TAG=-r11 ./run_cpu.sh saa_posterior.py $M 2>&1 | grep -E "Traceback"
OUT_TAG=-r11 L2A_SPEAKERS=ABA,ASI,HJK,BWC,EBVS,HQTV ./run_cpu.sh l2a_posterior.py base r11-head-l2a-only r11-lpft-l2a-only r5-lpft-l2a 2>&1 | grep -E "recognizers|Traceback"
S="$BENCH_DATA/precomputed/saa"
cp "$S/eval.json" "$S/eval-night.json"
./run_cpu.sh saa_eval.py base r11-head-l2a-only r11-lpft-l2a-only r5-lpft-l2a 2>&1 | grep -E "^(england|french) |Traceback" | cut -c1-200
mv "$S/eval.json" "$S/eval-r11.json"
cp "$S/eval-night.json" "$S/eval.json"
echo "round 11 done"
