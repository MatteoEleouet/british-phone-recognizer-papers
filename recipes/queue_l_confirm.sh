#!/usr/bin/env bash
# Round L's chosen recipe on the two test corpora, three seeds (METHODOLOGY.md §4.24): the encoder trained for English
# ASR, chosen on the development set.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
P="$BENCH_DATA/precomputed"; GPU="${GPU_RUNNER:-./run.sh}"
train() {
  local n="$1"; shift
  grep -qs '"best_val_per"' "$P/asr/runs/$n/log.jsonl" || $GPU finetune.py --name "$n" --fp32 --batch-seconds 100 --no-augment --no-export --native-set cl11 "$@" 2>&1 \
    | grep -E '"best_val_per"|stopped|Traceback|Error'
}
for s in 0 1 2; do
  train "l-asr-head-s$s" --seed $s --encoder facebook/wav2vec2-large-robust-ft-libri-960h --unfreeze head --lr 1e-3 --steps 816
  train "l-asr-s$s" --seed $s --lr 3e-5 --steps 2720 --init "l-asr-head-s$s" --replay-fr 0.5 --replay-set wide25-cl11
  r="l-asr-s$s"
  [ -f "$P/core/$r.npz" ] && continue
  $GPU logits.py "$r" 2>&1 | grep -E "logits written|Traceback"
  ./run_cpu.sh core_eval.py "$r" 2>&1 | grep -E "$r scored|missing|Traceback"
  [ $s = 0 ] || rm -rf "$P/logits/$r"
done
$GPU dev_eval.py base l-ssl-s0 l-asr-s0 l-asr-s1 l-asr-s2 2>&1 | grep -E "AUC|Traceback|Error"
echo "L confirmed"
