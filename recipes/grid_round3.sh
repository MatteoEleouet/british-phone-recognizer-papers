#!/usr/bin/env bash
# Round 3 (METHODOLOGY.md §4.3), after queue_master.sh: the detector stays a frozen backbone (rounds 1-2), so the
# output layer gets more to read. Layer-weighted probes (S11, layer_probe.py) alone, with French replay and with
# multilingual replay; the fp32 native-fit / detection front by weight interpolation (WiSE-FT, base to f1-lpft); then
# every human-ground-truth evaluation of them, connected speech included.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
if [ -n "${AFTER:-}" ]; then until grep -qE "${AFTER_MARK:?}" "$AFTER" 2>/dev/null; do sleep 30; done; fi
run() {
  local name="$1"; shift
  ./run.sh finetune.py --name "$name" "$@" 2>&1 | grep -E '"best_val_per"|stopped|Traceback'
  ./run.sh logits.py "$name" 2>&1 | grep -E "logits written|Traceback"
}
P="--fp32 --batch-seconds 100 --unfreeze head --layer-weights --no-augment --lr 1e-4 --epochs 5"
run f1-lw-head $P
run f1-lw-head-fr20 $P --replay-fr 0.2
run f1-lw-head-ml20 $P --replay-fr 0.2 --replay-set ml
./run.sh wise.py f1-lpft 0.25,0.5,0.75 2>&1 | grep -E "saved|Traceback"
for a in 0.25 0.5 0.75; do ./run.sh logits.py "wise-f1-lpft-$a" 2>&1 | grep -E "logits written|Traceback"; done
R3="f1-lw-head f1-lw-head-fr20 f1-lw-head-ml20 wise-f1-lpft-0.25 wise-f1-lpft-0.5 wise-f1-lpft-0.75"
CMP="base r1-head f1-head f1-head-fr20 r1-lpft-llrd-fr20 f1-lpft-llrd-fr20 f1-lpft-llrd-ml20 f1-lpft"
./run.sh per_eval.py base $R3 2>&1 | grep -E "PER|rror"
./run.sh saa_eval.py $CMP $R3 2>&1 | grep -E "^(england|french) |Traceback"
./run.sh saa_posterior.py $CMP $R3 2>&1 | grep -E "^(reliable|contrast) |Traceback"
./run.sh l2a_posterior.py $CMP $R3 2>&1 | grep -E "scored|^(base|r1|f1|wise)|Traceback"
./run.sh saa_variants.py $CMP $R3 2>&1 | grep -E "judges|C[0-3]|agreement|Traceback"
./run.sh live_variants.py $CMP $R3 2>&1 | grep -E "C[0-3] |Traceback"
echo "round 3 done"
