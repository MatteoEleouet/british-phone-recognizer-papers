#!/usr/bin/env bash
# METHODOLOGY.md §4.32: the best recognizer with human transcriptions allowed, after queue_next.sh.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
P="$BENCH_DATA/precomputed"
A="$P/asr"
[ "${1:-}" = now ] || until grep -q "issue 4 trained" queue_next.log 2>/dev/null; do sleep 60; done
mix() { [ -f "$A/$1_labels.json" ] || ./run_cpu.sh mix_sets.py "$@" 2>&1 | grep -E " h$|Traceback|Error"; }
mix l2a12r l2a12:10.9
mix l2a12-synth l2a12:5.45 synth-cl11:5.45
train() { # name, finetune.py options
  local n="$1"; shift
  grep -qs '"best_val_per"' "$A/runs/$n/log.jsonl" || ./run.sh finetune.py --name "$n" --fp32 --batch-seconds 100 --no-augment --no-export --seed 0 --native-set cl11 "$@" 2>&1 \
    | grep -E '"best_val_per"|stopped|Traceback|Error'
}
recipe() { # letter, what fills the audio: head stage, full stage, outputs, cached scores
  local n="$1"; shift
  train "a-head-$n-s0" --unfreeze head --lr 1e-4 --steps 816 "$@"
  train "a-lpft-$n-s0" --lr 5e-6 --steps 2720 --init "a-head-$n-s0" "$@"
  [ -f "$P/core/a-lpft-$n-s0.npz" ] && return
  ./run.sh logits.py "a-lpft-$n-s0" 2>&1 | grep -E "logits written|Traceback"
  ./run_cpu.sh core_eval.py "a-lpft-$n-s0" 2>&1 | grep -E "scored|missing|Traceback"
}
recipe c --replay-fr 0.5 --replay-set l2a12-synth
recipe b --replay-fr 0.5 --replay-set l2a12r
recipe d --no-native --replay-fr 0.5 --replay-set l2a12-synth
recipe a --no-native --replay-fr 0.5 --replay-set l2a12
./run_cpu.sh arms_eval.py base a-lpft-a-s0 a-lpft-b-s0 a-lpft-c-s0 a-lpft-d-s0 k-synth-cl11-s0 --choose ZHAA,TXHC,TNI,YKWK,NJS,TLV 2>&1 | grep -E "development|Traceback|Error"
echo "practical arms trained"
