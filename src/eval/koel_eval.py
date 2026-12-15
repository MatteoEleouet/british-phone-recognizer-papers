# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised run (GPU_VERIFY=1) finished unstopped 2026-12-14; scores, alignments and every draw's AUC on CUDA; output identical to the saved JSON (GPU_PORT.md).
"""The run started from Koel Labs' encoder (METHODOLOGY.md §4.51) against its start, the same recipe from the base, and the
base: the paper's AUC within phone types on the Archive's 972 learners and on its 43 French, differences within shared
resamplings of speakers and words. Nothing on L2-ARCTIC (Koel Labs' recognizer was trained on it). Scores and every draw's AUC
on the GPU (gpu_score.error_scores, gpu_bootstrap.StrataGPU; window_eval.py's and core_eval.py's draws).

Usage (run.sh): python koel_eval.py /data /out
Writes <out>/saa/koel-start.json.
"""
import json
import sys

import numpy as np

sys.argv = sys.argv[:3]
from core_eval import SETS, U, WF, WW, data, er, french, out, unit_w, units
from gpu_bootstrap import StrataGPU, grid_factors
from gpu_score import error_scores
from window_eval import DRAWS, LEARNERS, heard, ids, interval, others_scores

RUNS = {"base": "base", "Koel Labs": "koel", "limit, from the base": "k-plain-a3m-cl11-s0@a3-9-16", "limit, from Koel Labs": "m-koel-a3m-cl11-s0@a3-9-16"}
COMPARE = (("Koel Labs", "base"), ("limit, from Koel Labs", "limit, from the base"), ("limit, from Koel Labs", "Koel Labs"),
           ("limit, from Koel Labs", "base"), ("limit, from the base", "base"))
FRENCH = grid_factors(WF[:DRAWS + 1], WW[:DRAWS + 1], unit_w)  # a French learner's sound: its speaker's count times its word's

if __name__ == "__main__":
    auc = {}
    for name, run in RUNS.items():
        there = others_scores(run)
        here = np.array([np.full(len(units), np.nan) if r is None else r for r in error_scores(data, out, run, [("saa", s, units) for s in french])])
        auc[name] = {"972 new learners": StrataGPU(np.where(SETS["reliable"], there, np.nan).ravel(), heard.ravel(), np.tile(U, len(ids))).auc(LEARNERS),
                     "43 French": StrataGPU(np.where(SETS["reliable"], here, np.nan).ravel(), er.ravel(), np.tile(U, len(french))).auc(FRENCH)}
    report = {"AUC": {name: {c: interval(v) for c, v in values.items()} for name, values in auc.items()},
              "minus": {f"{a} - {b}": {c: interval(auc[a][c] - auc[b][c]) for c in auc[a]} for a, b in COMPARE}}
    (out / "saa" / "koel-start.json").write_text(json.dumps(report, indent=1), encoding="utf8")
    for name, row in report["AUC"].items():
        print(f"{name:44}", " | ".join(f"{c}: {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" for c, v in row.items()), flush=True)
    for key, row in report["minus"].items():
        print(f"{key:44}", " | ".join(f"{c}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for c, v in row.items()), flush=True)
