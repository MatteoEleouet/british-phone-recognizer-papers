# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised run (GPU_VERIFY=1) finished unstopped 2026-12-14; AUCs of every draw on CUDA; output identical to the saved JSON (GPU_PORT.md).
"""Deletions among the contradictions (METHODOLOGY.md §4.52): the run whose replay set removes every second changed sound
against the same positions with substitutions only, the base, and the contradictions trained with the middle layers
limited: the paper's AUC on L2-ARCTIC and on the Archive's 972 learners, differences within shared resamplings of
speakers and prompts or words (attend_eval.py's reading).

Usage (run.sh): python mute_eval.py /data /out
Writes <out>/saa/mute.json.
"""
import json
import sys

sys.argv = sys.argv[:3]
from core_eval import out, scores
from window_eval import interval, others_scores, two_aucs

RUNS = {"base": "base", "contradictions": "k-synth-cl11-s0", "contradictions with removals": "k-mute-cl11-s0",
        "contradictions, trained with the limit": "k-synth-a3m-cl11-s0@a3-9-16"}
COMPARE = (("contradictions with removals", "contradictions"), ("contradictions with removals", "base"),
           ("contradictions with removals", "contradictions, trained with the limit"))

if __name__ == "__main__":
    arctic = {run: scores(run)[1] for run in RUNS.values()}
    there = {run: others_scores(run) for run in RUNS.values()}
    auc = {}
    for name, run in RUNS.items():
        auc[name] = two_aucs(arctic[run]["l2a"], there[run])
    report = {"AUC": {name: {c: interval(v) for c, v in values.items()} for name, values in auc.items()},
              "minus": {f"{a} - {b}": {c: interval(auc[a][c] - auc[b][c]) for c in auc[a]} for a, b in COMPARE}}
    (out / "saa" / "mute.json").write_text(json.dumps(report, indent=1), encoding="utf8")
    for key, row in report["AUC"].items():
        print(f"{key:58}", " | ".join(f"{c}: {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" for c, v in row.items()), flush=True)
    for key, row in report["minus"].items():
        print(f"{key:58}", " | ".join(f"{c}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for c, v in row.items()), flush=True)
