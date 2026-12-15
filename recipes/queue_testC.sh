#!/usr/bin/env bash
# Test C (METHODOLOGY.md §4.15): f1-lpft's recipe with the encoder bounded to 0.5 s or 1 s blocks.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
F="--fp32 --batch-seconds 100 --no-augment --lr 5e-6 --epochs 8 --init f1-head"
for ms in 500 1000; do
  n="c1-lpft-b$ms"
  if ! grep -qs '"best_val_per"' "$BENCH_DATA/precomputed/asr/runs/$n/log.jsonl"; then
    ./run.sh finetune.py --name "$n" $F --chunk-ms "$ms" 2>&1 | grep -E '"best_val_per"|stopped|Traceback'
  fi
  CORPORA=saa,l2a,live ./run.sh windowed_logits.py "$n" "$ms" 2>&1 | grep -E "files|Traceback"
done
M="base f1-lpft base-w500 f1-lpft-w500 c1-lpft-b500-w500 base-w1000 f1-lpft-w1000 c1-lpft-b1000-w1000"
S="$BENCH_DATA/precomputed/saa"
cp "$S/eval.json" "$S/eval-night.json"
./run_cpu.sh saa_eval.py $M 2>&1 | grep -E "Traceback"
mv "$S/eval.json" "$S/eval-testC.json"; cp "$S/eval-night.json" "$S/eval.json"
OUT_TAG=-testC ./run_cpu.sh saa_posterior.py $M 2>&1 | grep -E "Traceback"
OUT_TAG=-testC L2A_SPEAKERS=ABA,ASI,HJK,BWC,EBVS,HQTV ./run_cpu.sh l2a_posterior.py base f1-lpft c1-lpft-b500-w500 c1-lpft-b1000-w1000 2>&1 | grep -E "recognizers|Traceback"
OUT_TAG=-testC ./run_cpu.sh live_variants.py base f1-lpft c1-lpft-b500-w500 c1-lpft-b1000-w1000 2>&1 | grep -E " C0 |Traceback" | cut -c1-160
echo "test C done"
