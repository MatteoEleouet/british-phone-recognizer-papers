#!/usr/bin/env bash
# METHODOLOGY.md §4.35, second step: HuPER (arXiv:2602.01634, MIT) alone and averaged with the base.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
P="$BENCH_DATA/precomputed"
[ -f "$P/core/huper.npz" ] || ./run_free.sh logits.py huper hf:huper29/huper_recognizer 2>&1 | grep -E "logits written|Traceback|Error"
./run_cpu.sh core_eval.py huper 2>&1 | grep -E "scored|missing|Traceback"
./run_cpu.sh arms_eval.py base huper huper+base 2>&1 | grep -E "development|Traceback|Error"
echo "huper scored"
