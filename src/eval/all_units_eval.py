# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised run (GPU_VERIFY=1) finished unstopped 2026-12-14; scores, alignments and every draw's AUC on CUDA; output identical to the saved JSON (GPU_PORT.md).
"""The loss of fine-tuning on every unit of the Archive's paragraph, the excluded ones included (METHODOLOGY.md §4.47).

The paper's AUC (phone-stratified, minus the log posterior ratio) on the 972 learners of other first languages and on
the 43 French, for three sets of units: the reliable ones, all of them, and those the paper leaves out. Cached scores.
Resamplings of speakers and of the paragraph's words, all words here (core_eval.py's draws cover the reliable units' words only).
Every draw's AUC on the GPU (gpu_bootstrap.StrataGPU); the draws are the same numpy draws as before (seed 0, same order).

Usage (run.sh): python all_units_eval.py /data /out
Writes <out>/saa/all-units.json.
"""
import json
import sys

import numpy as np

sys.argv = sys.argv[:3]
from core_eval import SETS, U, W, er, french, out, scores
from gpu_bootstrap import StrataGPU, grid_factors
from window_eval import heard, ids, interval, others_scores

DRAWS = 1000
SEEDS = {"dictionary": [f"k-neutral-cl11-s{s}" for s in range(3)], "contradictions": [f"k-synth-cl11-s{s}" for s in range(3)], "timit": ["timit-xlsr"]}
COMPARE = (("dictionary", "base"), ("contradictions", "dictionary"), ("contradictions", "base"), ("base + timit", "base"))
UNITS = {"reliable": SETS["reliable"], "all": np.ones(len(U), bool), "excluded": ~SETS["reliable"]}

if __name__ == "__main__":
    runs = ["base"] + [r for seeds in SEEDS.values() for r in seeds]
    archive = {run: scores(run)[1] for run in runs}
    there = {run: others_scores(run) for run in runs}
    tests = {"new learners": ({run: there[run] for run in runs}, heard, len(ids)),
             "French learners": ({run: archive[run]["saa"][:len(french)] for run in runs}, er, len(french))}
    rng = np.random.default_rng(0)
    words = np.unique(W)
    counts = lambda n: np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
    report = {"units": {name: int(mask.sum()) for name, mask in UNITS.items()}}
    for test, (by_run, errors, speakers) in tests.items():
        arm = {"base": by_run["base"]} | {name: np.mean([by_run[r] for r in seeds], axis=0) for name, seeds in SEEDS.items()}
        arm["base + timit"] = (arm["base"] + arm["timit"]) / 2
        draws = [(np.ones(speakers), np.ones(len(words)))] + [(counts(speakers), counts(len(words))) for _ in range(DRAWS)]
        factors = grid_factors(np.array([s for s, _ in draws]), np.array([w for _, w in draws]), np.searchsorted(words, W))
        report[test] = {}
        for name, mask in UNITS.items():
            auc = {a: StrataGPU(np.where(mask, v, np.nan).ravel(), errors.ravel(), np.tile(U, speakers)).auc(factors) for a, v in arm.items()}
            report[test][name] = {"errors": int(errors[:, mask].sum()), "base": interval(auc["base"])} | {f"{a} - {b}": interval(auc[a] - auc[b]) for a, b in COMPARE}
            print(test, "|", name, report[test][name], flush=True)
    (out / "saa" / "all-units.json").write_text(json.dumps(report, indent=1), encoding="utf8")
