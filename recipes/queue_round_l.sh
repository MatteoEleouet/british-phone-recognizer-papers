#!/usr/bin/env bash
# Round L (METHODOLOGY.md §4.24), seed 0: dose of contradictions, then starting encoder, compared on the development set
# only (dev_eval.py). The test corpora are not scored here.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
A="$BENCH_DATA/precomputed/asr"
done_() { grep -qs '"best_val_per"' "$A/runs/$1/log.jsonl"; }
train() { # name, finetune.py options
  local n="$1"; shift
  done_ "$n" || ./run.sh finetune.py --name "$n" --fp32 --batch-seconds 100 --no-augment --no-export --seed 0 --native-set cl11 "$@" 2>&1 \
    | grep -E '"best_val_per"|stopped|Traceback|Error'
}
dev() { ./run.sh dev_eval.py "$@" 2>&1 | grep -E "AUC|sentences|Traceback|Error"; }
[ -f "$A/wide25-cl11_labels.json" ] || ./run.sh synth_errors.py cl11 wide25 2>&1 | grep -E "utterances|Traceback|Error" | cut -c1-160
K="base k-neutral-cl11-s0 k-synth-cl11-s0 k-wide-cl11-s0"
dev $K
train l-wide25-half-s0 --lr 5e-6 --steps 2720 --init k-head-cl11-s0 --replay-fr 0.5 --replay-set wide25-cl11
train l-wide25-most-s0 --lr 5e-6 --steps 2720 --init k-head-cl11-s0 --replay-fr 0.9 --replay-set wide25-cl11
dev $K l-wide25-half-s0 l-wide25-most-s0; echo "L1 done"
best=$(python -c "
import json,sys
d=json.load(open(sys.argv[1])); print(max(('k-wide-cl11-s0','l-wide25-half-s0','l-wide25-most-s0'), key=lambda r: d[r]['AUC']))" "$BENCH_DATA/precomputed/core/dev.json")
case "$best" in k-wide*) mix="0.5 --replay-set wide-cl11";; *half*) mix="0.5 --replay-set wide25-cl11";; *) mix="0.9 --replay-set wide25-cl11";; esac
echo "dose chosen: $best"
for e in robust robust-ft-libri-960h; do
  n=$([ $e = robust ] && echo ssl || echo asr)
  train "l-$n-head-s0" --encoder "facebook/wav2vec2-large-$e" --unfreeze head --lr 1e-3 --steps 816
  train "l-$n-s0" --lr 3e-5 --steps 2720 --init "l-$n-head-s0" --replay-fr $mix
done
dev $K l-wide25-half-s0 l-wide25-most-s0 l-ssl-s0 l-asr-s0; echo "L2 done"
