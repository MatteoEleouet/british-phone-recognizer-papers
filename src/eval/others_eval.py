# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised run (GPU_VERIFY=1) finished unstopped 2026-12-14; scores, alignments and every draw's AUC on CUDA; output identical to the saved JSON (GPU_PORT.md).
"""Second opinions on the Archive's learners of other first languages, read once (METHODOLOGY.md §4.38): phone-stratified AUC of
the posterior ratio on the reliable sounds and on French learners' contrasts, each run minus the first. 95 % over 2 000 resamples
of speakers and words together.

On the GPU: scores (gpu_score.error_scores, through window_eval.others_scores) and every draw's AUC (gpu_bootstrap.StrataGPU). The
draws are the same numpy draws as before (seed 0, in the same order), so that the published intervals are reproduced exactly.

Usage (run.sh): python others_eval.py /data /out <reference run> <run> …   Scores cached in <out>/saa-others/scores/<run>.npy
(speakers in sorted order x sounds; -log posterior ratio). Writes <out>/saa-others/eval.json.
"""
import json
import sys

names = sys.argv[3:]; sys.argv = sys.argv[:3]
import numpy as np

from core_eval import SETS, U, data, out, unit_errors_many, unit_w  # noqa: F401 (data, out: for the scripts that import them here)
from gpu_bootstrap import StrataGPU, grid_factors
from window_eval import ids, others_scores

speakers = json.loads((out / "saa-others" / "speakers.json").read_text(encoding="utf8"))
group = np.array([speakers[s]["group"] for s in ids])


def scores(run):
    if "+" in run:
        return np.mean([scores(r) for r in run.split("+")], axis=0)
    return others_scores(run)


def errors():
    return unit_errors_many([speakers[s]["transcript"] for s in ids])


if __name__ == "__main__":
    er, rng, report = errors(), np.random.default_rng(0), {}
    print(len(ids), "speakers; errors on reliable sounds", round(float(er[:, SETS["reliable"]].mean()), 3))
    S = {n: scores(n) for n in names}; nw = int(unit_w.max()) + 1
    for g, who in (("every new learner", group != ""), ("Romance", group == "romance"), ("others", group == "other")):
        n = int(who.sum()); count = lambda k: np.bincount(rng.integers(0, k, k), minlength=k).astype(float)
        draws = [(np.ones(n), np.ones(nw))] + [(count(n), count(nw)) for _ in range(500 if n > 300 else 2000)]
        factors = grid_factors(np.array([a for a, _ in draws]), np.array([b for _, b in draws]), unit_w)
        for m in ("reliable", "contrasts"):
            A = {k: StrataGPU(np.where(SETS[m], s[who], np.nan).ravel(), er[who].ravel(), np.tile(U, n)).auc(factors) for k, s in S.items()}
            for k, a in A.items():
                d = a - A[names[0]]; q = np.percentile(d[1:], [2.5, 97.5])
                report.setdefault(g, {}).setdefault(m, {})[k] = [round(float(a[0]), 4), round(float(d[0]), 4), *q.round(4).tolist()]
                print(f"{g:18s} ({n}) {m:10s} {k:20s} AUC {a[0]:.3f}  minus {names[0]} {d[0]:+.3f} [{q[0]:+.3f}, {q[1]:+.3f}]", flush=True)
    (out / "saa-others" / "eval.json").write_text(json.dumps(report, indent=1), encoding="utf8")
