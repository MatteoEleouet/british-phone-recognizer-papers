#!/usr/bin/env bash
# METHODOLOGY.md §4.37: heads on the frozen base encoder taught to give the first TIMIT recognizer's opinion, then read
# on the six learners recipes are chosen on (new sentences).
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
P="$BENCH_DATA/precomputed"
./run_free.sh second_head.py h2x timit-xlsr vitouphy/wav2vec2-xls-r-300m-timit-phoneme 2>&1 | grep -E "training utterances|epoch|layer weights|written|Traceback|Error|error"
for h in linear mix tf; do ./run_cpu.sh core_eval.py "h2x-$h" 2>&1 | grep -E "scored|missing|Traceback"; done
./run_cpu.sh arms_eval.py base base+timit-xlsr timit-xlsr h2x-linear base+h2x-linear h2x-mix base+h2x-mix h2x-tf base+h2x-tf --choose ZHAA,TXHC,TNI,YKWK,NJS,TLV 2>&1 | grep -E "development|Traceback|Error"
cp "$P/saa/arms.json" "$P/saa/head2.json"
echo "second heads scored"
