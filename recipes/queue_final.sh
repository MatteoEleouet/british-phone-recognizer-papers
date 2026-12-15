#!/usr/bin/env bash
# After queue_master2.sh: broad-phone posteriors (group_broad.py) for the night's main recognizers and their
# evaluations on the Speech Accent Archive and the six held-out L2-ARCTIC learners.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
if [ -n "${AFTER:-}" ]; then until grep -qE "${AFTER_MARK:?}" "$AFTER" 2>/dev/null; do sleep 30; done; fi
M="base f1-head f1-lw-head f1-lw-head-l2a r5-head-l2a r5-lpft-l2a r5-lpft-llrd-l2a f1-lpft-llrd-fr20 f1-lpft-llrd-ml20 koel"
./run.sh group_broad.py $M 2>&1 | grep -E "broad|Traceback"
B=$(for m in $M; do printf '%s-broad ' "$m"; done)
./run.sh saa_posterior.py $B 2>&1 | grep -E "^(reliable|contrast) |skipped|Traceback"
cp "$BENCH_DATA/precomputed/saa/posterior.json" "$BENCH_DATA/precomputed/saa/posterior-broad.json"
L2A_SPEAKERS=ABA,ASI,HJK,BWC,EBVS,HQTV ./run.sh l2a_posterior.py base-broad f1-head-broad f1-lw-head-broad r5-head-l2a-broad r5-lpft-l2a-broad r5-lpft-llrd-l2a-broad f1-lw-head-l2a-broad 2>&1 | grep -E "recognizers|Traceback"
./run.sh saa_variants.py base-broad r5-lpft-l2a-broad 2>&1 | grep -E "C[0-3]|agreement|Traceback"
echo "final done"
