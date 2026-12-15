#!/usr/bin/env bash
# Test B (METHODOLOGY.md §4.14): frozen w2v-BERT 2.0 with a CTC probe on the British natives' G2P labels.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
./run.sh ssl_probe.py w2vbert-probe 6 2>&1 | grep -E '"epoch"|best_val|logits_written|Traceback|Error' | cut -c1-200
./run_cpu.sh group_broad.py w2vbert-probe 2>&1 | grep -E "broad|Traceback"
M="base base-broad f1-head w2vbert-probe w2vbert-probe-broad koel koel+base-broad"
OUT_TAG=-testB ./run_cpu.sh saa_posterior.py $M 2>&1 | grep -E "Traceback"
OUT_TAG=-testB L2A_SPEAKERS=ABA,ASI,HJK,BWC,EBVS,HQTV ./run_cpu.sh l2a_posterior.py base f1-head w2vbert-probe 2>&1 | grep -E "recognizers|Traceback"
S="$BENCH_DATA/precomputed/saa"
cp "$S/eval.json" "$S/eval-night.json"
./run_cpu.sh saa_eval.py base f1-head w2vbert-probe 2>&1 | grep -E "Traceback"
mv "$S/eval.json" "$S/eval-testB.json"; cp "$S/eval-night.json" "$S/eval.json"
OUT_TAG=-testB ./run_cpu.sh live_variants.py base f1-head w2vbert-probe 2>&1 | grep -E " C0 |Traceback" | cut -c1-160
echo "test B done"
