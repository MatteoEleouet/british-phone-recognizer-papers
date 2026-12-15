#!/usr/bin/env bash
# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# Copies every run's configuration and log (never its weights) from the bench data folder into runs/, so that each
# number in RESULTS.md can be traced to the run that produced it. BENCH_DATA = the bench data folder.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
src="${BENCH_DATA:?set BENCH_DATA to the bench data folder}/precomputed/asr/runs"
for d in "$src"/*/; do
  name="$(basename "$d")"
  mkdir -p "$here/runs/$name"
  for f in config.json log.jsonl drift_blocks.json cka.json; do [ -f "$d/$f" ] && cp "$d/$f" "$here/runs/$name/"; done
done
ls "$here/runs"
