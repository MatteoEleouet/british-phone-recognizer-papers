# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED (q0167, supervised, 2026-12-15)
"""Paper 3's third review, the two training runs, read as paper 3's main table: the paper's AUC on L2-ARCTIC (24 learners) and on
the Archive's 972 learners, differences within window_eval.py's 1000 paired draws, and the native validation PER (each run's
best_val_per in its log.jsonl).

  reheaded (METHODOLOGY.md §4.74): k-reheaded-cl11-s0, the encoder of k-neutral-cl11-s0 frozen with the output layer and final layer
    norm put back to the base's and trained as k-head-cl11-s0 was, against the base, k-head-cl11-s0 and k-neutral-cl11-s0.
  stopped (§4.76): k-plain-stop-cl11-s0, k-plain-cl11-s0's recipe stopped at the first validation at or below the limited run's
    native PER, against k-plain-a3m-cl11-s0 (read with its limit, @a3-9-16), the base and the free run.

New runs are read on l2a and saa-others only (arctic_scores.py). Usage (run.sh): python trained_controls_eval.py /data /out
reheaded|stopped   Writes <out>/saa/reheaded.json or <out>/saa/stopped.json.
"""
import json
import sys

which = sys.argv[3]
sys.argv = sys.argv[:3]
from arctic_scores import arctic_scores
from core_eval import out
from window_eval import interval, others_scores, two_aucs

if which == "reheaded":
    RUNS = {"base": "base", "k-head": "k-head-cl11-s0", "k-neutral": "k-neutral-cl11-s0", "reheaded": "k-reheaded-cl11-s0"}
    COMPARE = (("reheaded", "base"), ("reheaded", "k-head"), ("reheaded", "k-neutral"), ("k-head", "base"), ("k-neutral", "base"),
               ("k-neutral", "k-head"))
else:
    assert which == "stopped", which
    RUNS = {"base": "base", "limited": "k-plain-a3m-cl11-s0@a3-9-16", "free": "k-plain-cl11-s0", "stopped": "k-plain-stop-cl11-s0"}
    COMPARE = (("stopped", "limited"), ("stopped", "base"), ("stopped", "free"), ("limited", "base"), ("free", "base"), ("limited", "free"))


def log(run):
    f = out / "asr" / "runs" / run.split("@")[0] / "log.jsonl"
    return [json.loads(x) for x in f.read_text(encoding="utf8").splitlines()] if f.exists() else []


auc = {name: two_aucs(arctic_scores(run), others_scores(run)) for name, run in RUNS.items()}
report = {"runs": RUNS,
          "native validation PER (best_val_per)": {name: next((x["best_val_per"] for x in log(run) if "best_val_per" in x), None)
                                                   for name, run in RUNS.items() if run != "base"},
          "AUC": {name: {c: interval(v) for c, v in values.items()} for name, values in auc.items()},
          "minus": {f"{a} - {b}": {c: interval(auc[a][c] - auc[b][c]) for c in auc[a]} for a, b in COMPARE}}
if which == "stopped":
    report["stop"] = next((x for x in log(RUNS["stopped"]) if "stopped_at_step" in x or "stopped_at_epoch" in x), None)
    m = report["minus"]
    report["predictions"] = {
        "1. a(stop) - a(limited) within +-0.010 on both corpora (point estimates)": all(abs(v[0]) <= 0.010 for v in m["stopped - limited"].values()),
        "2. the stopped run is not above the base on L2-ARCTIC (interval includes or is below zero)": m["stopped - base"]["L2-ARCTIC"][1] <= 0}
else:
    m = report["minus"]
    report["predictions"] = {
        "1. a(reheaded) - a(k-neutral) within +-0.010 on both corpora (point estimates)": all(abs(v[0]) <= 0.010 for v in m["reheaded - k-neutral"].values()),
        "2. a(reheaded) - a(k-head) below zero with its interval below zero on L2-ARCTIC": m["reheaded - k-head"]["L2-ARCTIC"][2] < 0}
(out / "saa" / f"{which}.json").write_text(json.dumps(report, indent=1), encoding="utf8")
for name, row in report["AUC"].items():
    print(f"{name:12}", " | ".join(f"{c}: {v[0]:.4f}" for c, v in row.items()), flush=True)
for key, row in report["minus"].items():
    print(f"{key:24}", " | ".join(f"{c}: {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]" for c, v in row.items()), flush=True)
print(json.dumps({k: report[k] for k in ("native validation PER (best_val_per)", "predictions")}, indent=1), flush=True)
