#!/usr/bin/env bash
# Test E (METHODOLOGY.md §4.17): retrieval from frozen w2v-BERT 2.0, after test D.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
if [ -n "${AFTER:-}" ]; then until grep -qE "${AFTER_MARK:?}" "$AFTER" 2>/dev/null; do sleep 15; done; fi
./run.sh retrieval.py 2>&1 | grep -E "pool|test phones|scored|reliable|contrast|held-out|Traceback|Error" | cut -c1-2600
echo "test E done"
