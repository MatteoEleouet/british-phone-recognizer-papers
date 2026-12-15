# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised run (GPU_VERIFY=1) finished unstopped 2026-12-14; AUCs of every draw on CUDA; output identical to the saved JSON (GPU_PORT.md).
"""Is a run trained with the attention limit more than a run whose encoder was left alone? (METHODOLOGY.md §4.53, second control.)
The run whose output layer alone was trained, alone and averaged with the free run, against the limited run and its pair.

Usage (run.sh): python head_control_eval.py /data /out
Writes <out>/saa/head-control.json.
"""
import json
import sys

sys.argv = sys.argv[:3]
from core_eval import out, scores
from window_eval import interval, others_scores, two_aucs

RUNS = {"base": "base", "free run": "k-synth-cl11-s0", "limited run": "k-synth-a3m-cl11-s0@a3-9-16", "output layer only": "k-head-cl11-s0"}
FUSIONS = {"limited run + free run": ("limited run", "free run"), "output layer only + free run": ("output layer only", "free run"),
           "base + free run": ("base", "free run")}
COMPARE = (("output layer only", "base"), ("limited run", "output layer only"), ("output layer only + free run", "base"),
           ("limited run + free run", "output layer only + free run"), ("base + free run", "base"), ("limited run + free run", "base + free run"))

if __name__ == "__main__":
    got = {run: scores(run)[1] for run in RUNS.values()}
    arctic = {name: got[run]["l2a"] for name, run in RUNS.items()}
    there = {name: others_scores(run) for name, run in RUNS.items()}
    for name, (a, b) in FUSIONS.items():
        arctic[name], there[name] = (arctic[a] + arctic[b]) / 2, (there[a] + there[b]) / 2
    auc = {}
    for name in arctic:
        auc[name] = two_aucs(arctic[name], there[name])
    report = {"AUC": {name: {c: interval(v) for c, v in values.items()} for name, values in auc.items()},
              "minus": {f"{a} - {b}": {c: interval(auc[a][c] - auc[b][c]) for c in auc[a]} for a, b in COMPARE}}
    (out / "saa" / "head-control.json").write_text(json.dumps(report, indent=1), encoding="utf8")
    for name, row in report["AUC"].items():
        print(f"{name:44}", " | ".join(f"{c}: {v[0]:.3f}" for c, v in row.items()), flush=True)
    for key, row in report["minus"].items():
        print(f"{key:58}", " | ".join(f"{c}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for c, v in row.items()), flush=True)
