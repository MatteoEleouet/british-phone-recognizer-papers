#!/usr/bin/env bash
# METHODOLOGY.md §4.35: the base read after fewer encoder layers, beside the training queue.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
P="$BENCH_DATA/precomputed"
for n in 22 20 18; do
  r="base-x$n"
  [ -f "$P/core/$r.npz" ] && continue
  ./run_free.sh logits.py "$r" 2>&1 | grep -E "logits written|Traceback|Error"
  ./run_cpu.sh core_eval.py "$r" 2>&1 | grep -E "scored|missing|Traceback"
  [ -f "$P/core/$r.npz" ] && rm -r "$P/logits/$r"
done
./run_cpu.sh arms_eval.py base base-x22 base-x20 base-x18 2>&1 | grep -E "development|Traceback|Error"
echo "exits scored"
