#!/usr/bin/env bash
# Test A (METHODOLOGY.md §4.13): windowed-context outputs of the base and f1-lpft, then over-normalisation and detection.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
for m in base f1-lpft; do ./run.sh windowed_logits.py "$m" 300 500 1000 2000 2>&1 | grep -E "files|Traceback"; done
M="base f1-lpft"; for w in 300 500 1000 2000; do M="$M base-w$w f1-lpft-w$w"; done
S="$BENCH_DATA/precomputed/saa"
cp "$S/eval.json" "$S/eval-night.json"
./run_cpu.sh saa_eval.py $M 2>&1 | grep -E "^(england|french) |Traceback" | cut -c1-160
mv "$S/eval.json" "$S/eval-testA.json"; cp "$S/eval-night.json" "$S/eval.json"
OUT_TAG=-testA ./run_cpu.sh saa_posterior.py $M 2>&1 | grep -E "Traceback"
echo "test A done"
