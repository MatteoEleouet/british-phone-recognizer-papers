#!/usr/bin/env bash
# METHODOLOGY.md §4.37, whose speech the head must hear: the same heads taught on natives alone.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
P="$BENCH_DATA/precomputed"
# The first heads again with utterances in batches (the script read them one at a time before): the same result is expected.
./run_free.sh second_head.py h2b timit-xlsr vitouphy/wav2vec2-xls-r-300m-timit-phoneme 2>&1 | grep --line-buffered -E "training utterances|epoch|step|layer weights|written|Traceback|Error|error"
./run_cpu.sh core_eval.py h2b-tf 2>&1 | grep -E "scored|missing|Traceback"
SETS=cl11-train ./run_free.sh second_head.py h2n timit-xlsr vitouphy/wav2vec2-xls-r-300m-timit-phoneme 2>&1 | grep -E "training utterances|epoch|layer weights|written|Traceback|Error|error"
./run_cpu.sh core_eval.py h2n-tf 2>&1 | grep -E "scored|missing|Traceback"
./run_cpu.sh arms_eval.py base base+h2x-tf base+h2b-tf h2b-tf h2n-tf base+h2n-tf h2x-tf base+timit-xlsr --choose ZHAA,TXHC,TNI,YKWK,NJS,TLV 2>&1 | grep -E "development|Traceback|Error"
cp "$P/saa/arms.json" "$P/saa/head2n.json"
echo "h2n scored"
