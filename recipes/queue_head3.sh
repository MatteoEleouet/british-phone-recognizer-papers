#!/usr/bin/env bash
# METHODOLOGY.md §4.37, a closer copy of the teacher: twice the native speech, 8 passes.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
P="$BENCH_DATA/precomputed"
until grep -q "h2n scored" queue_head2n.log; do sleep 5; done
SETS=cl21-train,l2a12-train ./run_free.sh second_head.py h3 timit-xlsr vitouphy/wav2vec2-xls-r-300m-timit-phoneme 8 2>&1 | grep --line-buffered -E "training utterances|epoch|written|Traceback|Error|error"
./run_cpu.sh core_eval.py h3-tf 2>&1 | grep -E "scored|missing|Traceback"
./run_cpu.sh head_fidelity.py timit-xlsr h3-tf h2n-tf 2>&1 | grep -E "KL|weights"
./run_cpu.sh arms_eval.py base base+timit-xlsr base+h2x-tf h3-tf base+h3-tf --choose ZHAA,TXHC,TNI,YKWK,NJS,TLV 2>&1 | grep -E "development|Traceback|Error"
cp "$P/saa/arms.json" "$P/saa/head3.json"
echo "h3 scored"
