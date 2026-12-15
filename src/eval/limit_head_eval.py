# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised run (gpuq q0116, --verify) finished unstopped 2026-12-14; its check row reproduces head-control.json.
"""Paper 3's referee: the runs trained with the attention limit against the output-layer-only run, whose native PER they match,
paired on L2-ARCTIC and on the Archive's 972 learners. Descriptive, chosen after the numbers of attend.json and head-control.json
(no prediction). The contradictions-with-limit row repeats head-control.json's and serves as a check.

Usage (run.sh): python limit_head_eval.py /data /out
Writes <out>/saa/limit-head.json.
"""
import json
import sys

sys.argv = sys.argv[:3]
from core_eval import out, scores
from window_eval import interval, others_scores, two_aucs

RUNS = {"base": "base", "output layer only": "k-head-cl11-s0", "trained with the limit": "k-plain-a3m-cl11-s0@a3-9-16",
        "contradictions, trained with the limit": "k-synth-a3m-cl11-s0@a3-9-16"}
COMPARE = (("trained with the limit", "output layer only"), ("contradictions, trained with the limit", "output layer only"),
           ("output layer only", "base"))

if __name__ == "__main__":
    arctic = {run: scores(run)[1] for run in RUNS.values()}
    there = {run: others_scores(run) for run in RUNS.values()}
    auc = {name: two_aucs(arctic[run]["l2a"], there[run]) for name, run in RUNS.items()}
    report = {"AUC": {name: {c: interval(v) for c, v in values.items()} for name, values in auc.items()},
              "minus": {f"{a} - {b}": {c: interval(auc[a][c] - auc[b][c]) for c in auc[a]} for a, b in COMPARE}}
    (out / "saa" / "limit-head.json").write_text(json.dumps(report, indent=1), encoding="utf8")
    for key, row in report["minus"].items():
        print(f"{key:58}", " | ".join(f"{c}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for c, v in row.items()), flush=True)
