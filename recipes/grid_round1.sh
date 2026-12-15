#!/usr/bin/env bash
# Round 1 grid (METHODOLOGY.md §4), with the training code as fixed on 2026-12-11 (« Deviations »). Every run then
# gets its full-precision outputs (logits.py) for the app bench's evaluation (the application bench).
# BENCH_DATA = the bench data folder. Runs one after the other on the GPU.
set -uo pipefail
cd "$(dirname "$0")"
# One GPU job at a time: two large models overflow the 24 GB and the driver silently pages to system memory.
while docker ps --filter ancestor=pron-hf-base --format '{{.ID}}' | grep -q .; do sleep 15; done
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
COMMON="--no-augment --lr 5e-6 --epochs 5 --keep-epochs"
run() {  # name, then finetune.py options
  local name="$1"; shift
  ./run.sh finetune.py --name "$name" "$@" 2>&1 | grep -E '"best_val_per"|stopped|Traceback'
  ./run.sh logits.py "$name" 2>&1 | grep -E "logits written|Traceback"
}
run r1-full $COMMON                                                     # S1, the reference
run r1-head --unfreeze head --no-augment --lr 1e-4 --epochs 3           # linear probe (LP-FT's first stage)
run r1-lpft --init r1-head $COMMON                                      # S7, LP-FT
run r1-gradual --unfreeze gradual --unfreeze-every 12 $COMMON           # S2, top-down gradual unfreezing
run r1-l2sp-0.1 --l2sp 0.1 $COMMON                                      # S4, L2-SP on the backbone only
run r1-full-aug --lr 5e-6 --epochs 5 --keep-epochs                      # was the collapse the augmentation or the rate?
run r1-freeze-bottom --freeze-bottom $COMMON                            # S9: the spikes come from below the first block
./run.sh wise.py r1-full 0.25,0.5,0.75 2>&1 | grep -E "saved|Traceback"  # S5, WiSE-FT
for a in 0.25 0.5 0.75; do ./run.sh logits.py "wise-r1-full-$a" 2>&1 | grep -E "logits written|Traceback"; done
echo "grid done"
