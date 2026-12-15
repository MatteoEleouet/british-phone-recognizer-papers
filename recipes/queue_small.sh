#!/usr/bin/env bash
# METHODOLOGY.md §4.35, more opinions: the second TIMIT recognizer with its unnamed /ɪ/ output named, and a small
# TIMIT recognizer (wav2vec2-base, 95 M parameters) for an app.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
P="$BENCH_DATA/precomputed"
[ -f "$P/core/timit-xlsr2-unnamed.npz" ] || mv "$P/core/timit-xlsr2.npz" "$P/core/timit-xlsr2-unnamed.npz"
./run_free.sh logits.py timit-xlsr2 hf:jimregan/wav2vec2-xls-r-300m-phoneme-timit 2>&1 | grep -E "logits written|Traceback|Error"
./run_cpu.sh core_eval.py timit-xlsr2 2>&1 | grep -E "scored|missing|Traceback"
./run_free.sh logits.py timit-small hf:mostafaashahin/wav2vec2-base-timit-phoneme-arpa-39 2>&1 | grep -E "logits written|Traceback|Error"
./run_cpu.sh core_eval.py timit-small 2>&1 | grep -E "scored|missing|Traceback"
./run_cpu.sh arms_eval.py base base+timit-xlsr timit-xlsr2-unnamed timit-xlsr2 base+timit-xlsr2 timit-small base+timit-small base+timit-xlsr+timit-xlsr2 base+timit-xlsr+timit-small 2>&1 | grep -E "development|Traceback|Error"
cp "$P/saa/arms.json" "$P/saa/small.json"
echo "small scored"
