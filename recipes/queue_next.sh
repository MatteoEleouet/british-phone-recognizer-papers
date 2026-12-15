#!/usr/bin/env bash
# The research plan's first trainings (METHODOLOGY.md §4.27, §4.28), after round K's last runs (queue_round_k_final.sh).
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
P="$BENCH_DATA/precomputed"; A="$P/asr"
[ "${1:-}" = now ] || until [ -f "$P/core/k-synth-cl21-s0.npz" ]; do sleep 60; done
train() { # name, finetune.py options
  local n="$1"; shift
  grep -qs '"best_val_per"' "$A/runs/$n/log.jsonl" || ./run.sh finetune.py --name "$n" --fp32 --batch-seconds 100 --no-augment --no-export --seed 0 "$@" 2>&1 \
    | grep -E '"best_val_per"|stopped|Traceback|Error'
}
scored() { # outputs, cached scores, then the outputs go
  [ -f "$P/core/$1.npz" ] && return
  ./run.sh logits.py "$1" 2>&1 | grep -E "logits written|Traceback"
  ./run_cpu.sh core_eval.py "$1" 2>&1 | grep -E "$1 scored|missing|Traceback"
  [ -f "$P/core/$1.npz" ] && rm -rf "${P:?}/logits/$1"
}
[ -f "$A/pairs-cl11.npz" ] || ./run.sh context_pairs.py cl11 2>&1 | grep -E "pairs,|Traceback|Error"
for w in 0 1 3 0.3; do
  train "p-w$w-s0" --lr 5e-6 --steps 2720 --init k-head-cl11-s0 --native-set cl11 --replay-fr 0.5 --pairs-set cl11 --pairs-weight "$w"
  scored "p-w$w-s0"
done
./run_cpu.sh arms_eval.py base p-w0-s0 p-w0.3-s0 p-w1-s0 p-w3-s0 k-wide-cl11-s0 2>&1 | grep -E "development|Traceback|Error"
echo "issue 2 trained"
for m in 10 30 75; do
  h=$(python -c "print($m / 60)")
  [ -f "$A/l2a-${m}r_labels.json" ] || { ./run_cpu.sh mix_sets.py "l2a-$m" "l2a:$h"; ./run_cpu.sh mix_sets.py "l2a-${m}r" "l2a-$m:2.6"; } 2>&1 | grep -E " h$|Traceback|Error"
  train "h-head-$m-s0" --unfreeze head --lr 1e-4 --steps 970 --no-native --replay-fr 0.5 --replay-set "l2a-${m}r"
  train "h-lpft-$m-s0" --lr 5e-6 --steps 776 --init "h-head-$m-s0" --no-native --replay-fr 0.5 --replay-set "l2a-${m}r"
  scored "h-lpft-$m-s0"
done
echo "issue 4 trained"
