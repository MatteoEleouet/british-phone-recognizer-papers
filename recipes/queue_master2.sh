#!/usr/bin/env bash
# The rest of the night's GPU queue, one job at a time, replacing queue_master.sh after the adversarial review and
# the first external results (METHODOLOGY.md, deviation of 2026-12-13): round 2 cut to its replay question, round 5
# (human-annotated learner speech, L2-ARCTIC) added, round 3 (layer-weighted probes, WiSE front), then L2-ARCTIC
# outputs, frozen-feature mixtures and every evaluation.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
while docker ps --no-trunc --format '{{.Command}}' | grep -qE '/src/(finetune|fr_labels|logits|external_logits)'; do sleep 20; done
run() {
  local name="$1"; shift
  # A run already finished (its log holds best_val_per) is not trained again.
  if ! grep -qs '"best_val_per"' "$BENCH_DATA/precomputed/asr/runs/$name/log.jsonl"; then
    ./run.sh finetune.py --name "$name" "$@" 2>&1 | grep -E '"best_val_per"|stopped|Traceback'
  fi
  ./run.sh logits.py "$name" 2>&1 | grep -E "logits written|Traceback"
}
[ -f "$BENCH_DATA/precomputed/asr/ml_labels.json" ] || ./run.sh fr_labels.py 300 ml 2>&1 | grep -E "^ml |Traceback"
F="--fp32 --batch-seconds 100 --no-augment --lr 5e-6 --epochs 8 --keep-epochs"
H="--fp32 --batch-seconds 100 --unfreeze head --no-augment --lr 1e-4"
# Round 2 (replay): French only against French + six MLS languages, from a probe trained with French too.
run f1-head-fr20 $H --epochs 3 --replay-fr 0.2
run f1-lpft-llrd-fr20 $F --init f1-head-fr20 --llrd 0.85 --replay-fr 0.2
run f1-lpft-llrd-ml20 $F --init f1-head-fr20 --llrd 0.85 --replay-fr 0.2 --replay-set ml
echo "round 2 done"
# Round 5 (human-annotated learner speech): British natives with L2-ARCTIC's perceived phones of 18 learners.
run r5-head-l2a $H --epochs 3 --replay-fr 0.3 --replay-set l2a
run r5-lpft-l2a $F --init r5-head-l2a --replay-fr 0.3 --replay-set l2a
run r5-lpft-llrd-l2a $F --init r5-head-l2a --llrd 0.85 --replay-fr 0.3 --replay-set l2a
echo "round 5 done"
# Round 3 (frozen backbone, more to read): layer-weighted probes; the WiSE native-fit / detection front.
run f1-lw-head $H --epochs 5 --layer-weights
run f1-lw-head-l2a $H --epochs 5 --layer-weights --replay-fr 0.3 --replay-set l2a
./run.sh wise.py f1-lpft 0.25,0.5,0.75 2>&1 | grep -E "saved|Traceback"
for a in 0.25 0.5 0.75; do ./run.sh logits.py "wise-f1-lpft-$a" 2>&1 | grep -E "logits written|Traceback"; done
echo "round 3 done"
# L2-ARCTIC and Phonon outputs for every compared recognizer (logits.py writes only what is missing), mixtures.
R1="r1-head r1-lpft r1-lpft-llrd r1-lpft-llrd-fr20 r1-full r1-llrd r1-full-fp32"
F1="f1-head f1-lpft f1-lpft-llrd f1-full-8ep"
NEW="f1-head-fr20 f1-lpft-llrd-fr20 f1-lpft-llrd-ml20 r5-head-l2a r5-lpft-l2a r5-lpft-llrd-l2a f1-lw-head f1-lw-head-l2a wise-f1-lpft-0.25 wise-f1-lpft-0.5 wise-f1-lpft-0.75"
for m in base $R1 $F1; do ./run.sh logits.py "$m" 2>&1 | grep -E "logits written|Traceback"; done
./run.sh mixgop.py 2>&1 | grep -E "tokens modelled|scored|Traceback|Error"
echo "outputs done"
MIX="mixgop-L6 mixgop-L9 mixgop-L12 mixgop-L15 mixgop-L18 mixgop-L24 mixll-L12 mixll-L18"
EXT="koel zipa xeus powsm"
ALL="base $R1 $F1 $NEW gbphone $EXT"
./run.sh per_eval.py base $F1 $NEW 2>&1 | grep -E "PER|rror"
./run.sh saa_eval.py $ALL 2>&1 | grep -E "^(england|french) |Traceback"
./run.sh saa_posterior.py $ALL $MIX 2>&1 | grep -E "^(reliable|contrast) |skipped|Traceback"
./run.sh l2a_posterior.py base $R1 $F1 $NEW gbphone zipa xeus powsm $MIX 2>&1 | grep -E "scored|recognizers|Traceback"
L2A_SPEAKERS=ABA,ASI,HJK,BWC,EBVS,HQTV ./run.sh l2a_posterior.py base f1-head f1-lpft f1-lw-head r5-head-l2a r5-lpft-l2a r5-lpft-llrd-l2a f1-lw-head-l2a 2>&1 | grep -E "scored|recognizers|Traceback"
./run.sh saa_scoring.py base r1-head f1-head r1-lpft-llrd-fr20 f1-lpft $NEW koel zipa xeus powsm 2>&1 | grep -E "Traceback" 
./run.sh saa_variants.py base f1-head f1-lpft f1-lw-head r5-head-l2a r5-lpft-l2a koel 2>&1 | grep -E "truth|C[0-3]|agreement|Traceback"
./run.sh live_variants.py base f1-head f1-lpft f1-lw-head r5-head-l2a r5-lpft-l2a koel 2>&1 | grep -E "C[0-3] |Traceback"
./run.sh saa_aspiration.py base r1-head f1-head f1-lpft $NEW $EXT 2>&1 | grep -E "judges|^(base|r1|f1|r5|wise|koel|zipa|xeus|powsm)|Traceback"
echo "night queue done"
