#!/usr/bin/env bash
# One run (METHODOLOGY.md §4.51): §4.49's recipe started from Koel Labs' encoder instead of the base's, read with the same
# limit; Koel Labs' own recognizer read on the 972 learners and in the silence probe for the comparison.
# Usage: BENCH_DATA=<bench data folder> ./queue_koel.sh
set -uo pipefail
cd "$(dirname "$0")"
: "${BENCH_DATA:?set BENCH_DATA to the bench data folder}"
A="$BENCH_DATA/precomputed/asr"
K=KoelLabs/xlsr-english-01
h=m-koel-head-cl11-s0; r=m-koel-a3m-cl11-s0
common=(--fp32 --batch-seconds 100 --no-augment --no-export --seed 0 --native-set cl11)
grep -qs '"best_val_per"' "$A/runs/$h/log.jsonl" || ./run.sh finetune.py --name "$h" "${common[@]}" --unfreeze head --lr 1e-4 --steps 816 \
  --encoder "$K" 2>&1 | grep -E '"best_val_per"|stopped|Traceback|Error'
[ -d "$A/runs/$h/ckpt-best" ] || { echo "$h: no checkpoint"; exit 1; }
grep -qs '"best_val_per"' "$A/runs/$r/log.jsonl" || ./run.sh finetune.py --name "$r" "${common[@]}" --lr 5e-6 --steps 2720 \
  --init "$h" --attend 3-9-16 2>&1 | grep -E '"best_val_per"|stopped|Traceback|Error'
[ -d "$A/runs/$r/ckpt-best" ] || { echo "$r: no checkpoint"; exit 1; }
CORPORA=saa,saa-others ./run.sh logits.py "$r@a3-9-16" 2>&1 | grep -E "logits written|warning|Traceback|Error"
CORPORA=saa-others ./run.sh logits.py koel "hf:$K" 2>&1 | grep -E "logits written|warning|Traceback|Error"
./run.sh silence_probe.py koel "$K" 2>&1 | grep -E "silenced|Traceback|Error" | tail -1
./run.sh silence_probe.py "$r@a3-9-16" 2>&1 | grep -E "silenced|Traceback|Error" | tail -1
echo "koel start done"
