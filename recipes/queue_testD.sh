#!/usr/bin/env bash
# Test D (METHODOLOGY.md §4.16): f1-lpft's recipe with half of each epoch from the synthetic learner errors.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
n=d1-lpft-synth
if ! grep -qs '"best_val_per"' "$BENCH_DATA/precomputed/asr/runs/$n/log.jsonl"; then
  ./run.sh finetune.py --name "$n" --fp32 --batch-seconds 100 --no-augment --lr 5e-6 --epochs 8 --init f1-head \
    --replay-fr 0.5 --replay-set synth 2>&1 | grep -E '"best_val_per"|stopped|Traceback'
fi
./run.sh logits.py "$n" 2>&1 | grep -E "logits written|Traceback"
./run_cpu.sh group_broad.py "$n" 2>&1 | grep -E "broad|Traceback"
M="base f1-lpft $n base-broad $n-broad r11-lpft-l2a-only r5-lpft-l2a koel+base-broad"
S="$BENCH_DATA/precomputed/saa"
cp "$S/eval.json" "$S/eval-night.json"
./run_cpu.sh saa_eval.py base f1-lpft "$n" 2>&1 | grep -E "Traceback"
mv "$S/eval.json" "$S/eval-testD.json"; cp "$S/eval-night.json" "$S/eval.json"
OUT_TAG=-testD ./run_cpu.sh saa_posterior.py $M 2>&1 | grep -E "Traceback"
OUT_TAG=-testD ./run_cpu.sh saa_compare.py "$n,f1-lpft" "$n,base" "$n-broad,base-broad" 2>&1 | grep -E "^(reliable|contrast)|Traceback" | cut -c1-200
OUT_TAG=-testD L2A_SPEAKERS=ABA,ASI,HJK,BWC,EBVS,HQTV ./run_cpu.sh l2a_posterior.py base f1-lpft "$n" 2>&1 | grep -E "recognizers|Traceback"
OUT_TAG=-testD ./run_cpu.sh live_variants.py base f1-lpft "$n" 2>&1 | grep -E " C0 |Traceback" | cut -c1-160
echo "test D done"
