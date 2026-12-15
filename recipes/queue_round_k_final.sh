#!/usr/bin/env bash
# The end of round K (METHODOLOGY.md §4.23, §4.25): its two controls, then its sizes with one seed. The three seeds at
# 10.9 h came from queue_round_k.sh.
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
A="$BENCH_DATA/precomputed/asr"
done_() { grep -qs '"best_val_per"' "$A/runs/$1/log.jsonl"; }
built() { # set kind
  [ -f "$A/$2-$1_labels.json" ] || ./run.sh synth_errors.py "$1" $([ "$2" = synth ] || echo "$2") 2>&1 | grep -E "edits|Traceback|Error" | cut -c1-400
}
arm() { # set kind seed
  local h="k-head-$1-s$3" r="k-$2-$1-s$3"
  built "$1" "$2"
  done_ "$h" || ./run.sh finetune.py --name "$h" --fp32 --batch-seconds 100 --no-augment --no-export --unfreeze head --lr 1e-4 --steps 816 --seed "$3" \
    --native-set "$1" 2>&1 | grep -E '"best_val_per"|stopped|Traceback'
  done_ "$r" || ./run.sh finetune.py --name "$r" --fp32 --batch-seconds 100 --no-augment --no-export --lr 5e-6 --steps 2720 --seed "$3" --init "$h" \
    --native-set "$1" --replay-fr 0.5 --replay-set "$2-$1" 2>&1 | grep -E '"best_val_per"|stopped|Traceback'
  [ -f "$BENCH_DATA/precomputed/core/$r.npz" ] && return
  ./run.sh logits.py "$r" 2>&1 | grep -E "logits written|Traceback"
  # Scores are cached, then the 2.6 GB of outputs go (logits.py writes them again from the checkpoint).
  ./run_cpu.sh core_eval.py "$r" 2>&1 | grep -q "$r scored" && rm -rf "$BENCH_DATA/precomputed/logits/$r" && echo "$r scored"
}
C="$BENCH_DATA/precomputed"
score() { # scores cached, then the outputs go
  [ -f "$C/core/$1.npz" ] || ./run_cpu.sh core_eval.py "$1" 2>&1 | grep -E "$1 scored|missing|Traceback"
  [ -f "$C/core/$1.npz" ] && case "$1" in base*) ;; *) rm -rf "${C:?}/logits/$1";; esac
}
windowed() { # recognizer[=output] name of the scores
  [ -f "$C/core/$2.npz" ] || CORPORA=saa,l2a,cal ./run.sh windowed_logits.py "$1" 500 2>&1 | grep -E "files|Traceback|Error"
  score "$2"
}
control() { # name, more options: §4.25
  local n="$1"; shift
  done_ "$n" || ./run.sh finetune.py --name "$n" --fp32 --batch-seconds 100 --no-augment --no-export --lr 5e-6 --steps 2720 --seed 0 \
    --init k-head-cl11-s0 --native-set cl11 "$@" 2>&1 | grep -E '"best_val_per"|stopped|Traceback|Error'
}
# §4.25: the two controls, first.
control k-plain-cl11-s0
[ -f "$C/core/k-plain-cl11-s0.npz" ] || ./run.sh logits.py k-plain-cl11-s0 2>&1 | grep -E "logits written|Traceback"
score k-plain-cl11-s0; echo "control plain done"
windowed base base-w500
windowed k-plain-cl11-s0 k-plain-cl11-s0-w500
control k-plain-b500-cl11-s0 --chunk-ms 500
windowed k-plain-b500-cl11-s0=k-plain-b500-cl11-s0 k-plain-b500-cl11-s0; echo "control 500 ms done"
# The sizes, one seed (Deviations, 2026-12-12). The spliced audio of a size is rebuilt from its seed if needed.
for n in cl1 cl5 cl3 cl21; do
  for k in neutral synth; do arm $n $k 0; rm -f "$A/audio-$k-$n-train.npz" "$A/audio-$k-$n-val.npz" "$A/$k-${n}_labels.json"; done
  echo "$n done"; df -h "$BENCH_DATA" | tail -1
done
echo "round K trained"
