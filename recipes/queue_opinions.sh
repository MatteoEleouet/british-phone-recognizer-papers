#!/usr/bin/env bash
# METHODOLOGY.md §4.35, more opinions: recognizers trained on TIMIT's hand labels (a second large one, to see whether the first
# replicates, and a small one, for an app), added to the base.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
P="$BENCH_DATA/precomputed"
one() { # name, hub id
  [ -f "$P/core/$1.npz" ] || ./run_free.sh logits.py "$1" "hf:$2" 2>&1 | grep -E "logits written|Traceback|Error"
  ./run_cpu.sh core_eval.py "$1" 2>&1 | grep -E "scored|missing|Traceback"
}
one timit-xlsr vitouphy/wav2vec2-xls-r-300m-timit-phoneme
one timit-xlsr2 jimregan/wav2vec2-xls-r-300m-phoneme-timit
one timit-base oosawy/wav2vec2-base-timit-phoneme
./run_cpu.sh arms_eval.py base base+timit-xlsr timit-xlsr2 base+timit-xlsr2 timit-base base+timit-base base+timit-xlsr+timit-xlsr2 base+timit-xlsr+timit-base 2>&1 | grep -E "development|Traceback|Error"
echo "opinions scored"
