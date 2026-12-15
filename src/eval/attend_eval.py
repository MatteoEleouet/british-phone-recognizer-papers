# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised run (GPU_VERIFY=1) finished unstopped 2026-12-14; AUCs of every draw on CUDA; output identical to the saved JSON (GPU_PORT.md).
"""The run trained with its middle layers limited (METHODOLOGY.md §4.49) against the free control, the control limited at
inference only, and the base: the paper's AUC on L2-ARCTIC and on the Archive's 972 learners, differences within shared
resamplings of speakers and prompts or words.

Usage (run.sh): python attend_eval.py /data /out
Writes <out>/saa/attend.json.
"""
import json
import sys

sys.argv = sys.argv[:3]
from core_eval import out, scores
from window_eval import interval, others_scores, two_aucs

RUNS = {"base": "base", "free control": "k-plain-cl11-s0", "control, limited at inference": "k-plain-cl11-s0@a3-9-16",
        "trained with the limit": "k-plain-a3m-cl11-s0@a3-9-16", "contradictions, free": "k-synth-cl11-s0",
        "contradictions, trained with the limit": "k-synth-a3m-cl11-s0@a3-9-16"}
COMPARE = (("trained with the limit", "free control"), ("trained with the limit", "base"), ("trained with the limit", "control, limited at inference"),
           ("control, limited at inference", "free control"), ("free control", "base"),
           ("contradictions, trained with the limit", "base"), ("contradictions, trained with the limit", "trained with the limit"),
           ("contradictions, trained with the limit", "contradictions, free"))

if __name__ == "__main__":
    arctic = {run: scores(run)[1] for run in RUNS.values()}
    there = {run: others_scores(run) for run in RUNS.values()}
    auc = {}
    for name, run in RUNS.items():
        auc[name] = two_aucs(arctic[run]["l2a"], there[run])
    report = {"AUC": {name: {c: interval(v) for c, v in values.items()} for name, values in auc.items()},
              "minus": {f"{a} - {b}": {c: interval(auc[a][c] - auc[b][c]) for c in auc[a]} for a, b in COMPARE}}
    (out / "saa" / "attend.json").write_text(json.dumps(report, indent=1), encoding="utf8")
    for key, row in report["minus"].items():
        print(f"{key:58}", " | ".join(f"{c}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for c, v in row.items()), flush=True)
