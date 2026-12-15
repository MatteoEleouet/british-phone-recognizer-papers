#!/usr/bin/env bash
# Round K (METHODOLOGY.md §4.23): the clean rerun. Builds each spliced set, trains each arm (its own head stage first),
# writes its outputs. Seed 0 of the three arms at 10.9 h first.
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
for s in 0 1 2; do for k in neutral synth wide; do arm cl11 $k $s; done; echo "cl11 seed $s done"; done
for s in 0 1; do for n in cl1 cl5 cl3; do for k in neutral synth; do arm $n $k $s; done; done; echo "scaling seed $s done"; done
for s in 0 1; do for k in neutral synth; do arm cl21 $k $s; done; done
echo "round K trained"
