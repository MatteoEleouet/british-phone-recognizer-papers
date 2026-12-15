# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised run (GPU_VERIFY=1) finished unstopped 2026-12-14; scores, alignments and every draw's AUC on CUDA; output identical to the saved JSON (GPU_PORT.md).
"""Two readings and their fusions (METHODOLOGY.md §4.53): the run trained with the limit read limited and free, the free run, and
the means of their scores, on L2-ARCTIC and the Archive's 972 learners, differences within shared resamplings.

Usage (run.sh): python two_readings_eval.py /data /out
Writes <out>/saa/two-readings.json.
"""
import json
import sys

SEED = sys.argv[3] if len(sys.argv) > 3 else "0"  # the seed of the pair (the confirmation: 1)
OTHER = "1" if SEED == "0" else "0"
sys.argv = sys.argv[:3]
from core_eval import out, scores
from window_eval import interval, others_scores, two_aucs

RUNS = {"base": "base", "free run": f"k-synth-cl11-s{SEED}", "limited run": f"k-synth-a3m-cl11-s{SEED}@a3-9-16",
        "limited run, read free": f"k-synth-a3m-cl11-s{SEED}", f"free run, seed {OTHER}": f"k-synth-cl11-s{OTHER}"}
if SEED != "0":  # the confirmation reads the limited run with its limit only
    del RUNS["limited run, read free"]
FUSIONS = {"its two readings": ("limited run", "limited run, read free"), "limited run + free run": ("limited run", "free run"),
           "two free seeds": ("free run", f"free run, seed {OTHER}")}  # the control: any two fine-tuned recognizers?
COMPARE = (("limited run, read free", "limited run"), ("its two readings", "limited run"), ("limited run + free run", "limited run"),
           ("limited run + free run", "free run"), ("limited run + free run", "base"), ("its two readings", "base"),
           ("two free seeds", "free run"), ("limited run + free run", "two free seeds"), ("two free seeds", "base"))

if __name__ == "__main__":
    got = {run: scores(run)[1] for run in RUNS.values()}
    arctic = {name: got[run]["l2a"] for name, run in RUNS.items()}
    there = {name: others_scores(run) for name, run in RUNS.items()}
    FUSIONS = {name: pair for name, pair in FUSIONS.items() if all(part in arctic for part in pair)}
    COMPARE = [pair for pair in COMPARE if all(part in arctic or part in FUSIONS for part in pair)]
    for name, (a, b) in FUSIONS.items():
        arctic[name], there[name] = (arctic[a] + arctic[b]) / 2, (there[a] + there[b]) / 2
    auc = {}
    for name in arctic:
        auc[name] = two_aucs(arctic[name], there[name])
    report = {"AUC": {name: {c: interval(v) for c, v in values.items()} for name, values in auc.items()},
              "minus": {f"{a} - {b}": {c: interval(auc[a][c] - auc[b][c]) for c in auc[a]} for a, b in COMPARE}}
    (out / "saa" / ("two-readings.json" if SEED == "0" else f"two-readings-s{SEED}.json")).write_text(json.dumps(report, indent=1), encoding="utf8")
    for name, row in report["AUC"].items():
        print(f"{name:44}", " | ".join(f"{c}: {v[0]:.3f}" for c, v in row.items()), flush=True)
    for key, row in report["minus"].items():
        print(f"{key:44}", " | ".join(f"{c}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for c, v in row.items()), flush=True)
