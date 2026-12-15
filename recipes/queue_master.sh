#!/usr/bin/env bash
# The whole round-2 GPU queue, one job at a time: (1) the external 2025-2026 recognizers and the key round-1/fp32 runs
# through the human-ground-truth tables (Speech Accent Archive, L2-ARCTIC); (2) the round-2 trainings (grid_fp32b.sh);
# (3) L2-ARCTIC outputs and frozen-feature mixtures (mixgop.py) for everything, and every evaluation again.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
if [ -n "${AFTER:-}" ]; then until grep -qE "${AFTER_MARK:?}" "$AFTER" 2>/dev/null; do sleep 30; done; fi
logits() { ./run.sh logits.py "$@" 2>&1 | grep -E "logits written|Traceback"; }
evals() {
  ./run.sh saa_eval.py "$@" 2>&1 | grep -E "^(england|french) |Traceback"
  ./run.sh saa_posterior.py "$@" 2>&1 | grep -E "^(reliable|contrast) |Traceback"
  ./run.sh l2a_posterior.py "$@" 2>&1 | grep -E "scored|^(base|r1|f1|gbphone|koel|zipa|xeus|powsm|mix)|Traceback"
}
KEY="r1-head r1-lpft-llrd-fr20 r1-full-fp32 f1-head f1-lpft f1-lpft-llrd f1-full-8ep"
EXT="koel zipa xeus powsm"
# (1) External recognizers first.
for m in base $KEY; do logits "$m"; done
logits gbphone /data/gbphone/GBPhone/checkpoint-2300
logits koel hf:KoelLabs/xlsr-english-01
for m in zipa xeus powsm; do ./run_external.sh external_logits.py "$m" 2>&1 | grep -E "logits written|Traceback|Error"; done
evals base $KEY gbphone $EXT
./run.sh saa_aspiration.py base r1-head r1-full-fp32 f1-lpft koel zipa xeus powsm 2>&1 | grep -E "judges|^(base|r1|f1|koel|zipa|xeus|powsm)|Traceback"
echo "externals done"
# (2) Round-2 trainings.
./grid_fp32b.sh
# (3) Everything on L2-ARCTIC, the mixtures, every evaluation.
R1="r1-head r1-lpft r1-lpft-llrd r1-lpft-llrd-fr20 r1-full r1-llrd r1-full-fp32"
F1="f1-head f1-lpft f1-lpft-llrd f1-full-8ep f1-head-fr20 f1-lpft-llrd-fr20 f1-lpft-llrd-ml20 f1-lpft-fr20 f1-lpft-ml20 f1-lpft-llrd-fr40 f1-lpft-llrd-ml40 f1-full-aug f1-crctc r1-full-fp16"
for m in $R1 $F1; do logits "$m"; done
./run.sh mixgop.py 2>&1 | grep -E "tokens modelled|scored|Traceback|Error"
MIX="mixgop-L6 mixgop-L9 mixgop-L12 mixgop-L15 mixgop-L18 mixgop-L24 mixll-L12 mixll-L18"
./run.sh per_eval.py base $F1 2>&1 | grep -E "PER|rror"
./run.sh saa_eval.py base $R1 $F1 gbphone $EXT 2>&1 | grep -E "^(england|french) |Traceback"
./run.sh saa_posterior.py base $R1 $F1 gbphone $EXT $MIX 2>&1 | grep -E "^(reliable|contrast) |Traceback"
./run.sh l2a_posterior.py base $R1 $F1 gbphone $EXT $MIX 2>&1 | grep -E "scored|^(base|r1|f1|gbphone|koel|zipa|xeus|powsm|mix)|Traceback"
./run.sh saa_aspiration.py base $R1 $F1 $EXT 2>&1 | grep -E "judges|^(base|r1|f1|koel|zipa|xeus|powsm)|Traceback"
echo "round 2 done"
