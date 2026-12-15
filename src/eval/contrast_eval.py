# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised run (GPU_VERIFY=1) finished unstopped 2026-12-14; scores, alignments and every draw's AUC on CUDA; output identical to the saved JSON (GPU_PORT.md).
"""The other side of the base (METHODOLOGY.md §4.45): the base's score moved away from the dictionary-taught recognizer's,
s = s_base + a (s_base - s_dictionary), and the expert / anti-expert form s = s_base + a (s_contradictions - s_dictionary).
Cached scores only. a is chosen on L2-ARCTIC's 18 development learners; the six held out and the Archive's 972 learners
are then read for the chosen a (every a is written to the result file, the chosen one marked). Every draw's AUC on the GPU
(gpu_bootstrap.StrataGPU, window_eval.py's draws).

Usage (run.sh): python contrast_eval.py /data /out
Writes <out>/saa/contrast.json.
"""
import json
import sys

import numpy as np

sys.argv = sys.argv[:3]
from core_eval import SETS, U, l_err, l_ph, l_spk, out, scores
from gpu_bootstrap import StrataGPU
from window_eval import ARCTIC, LEARNERS, heard, ids, interval, others_scores

HELD_OUT = {"ABA", "ASI", "HJK", "BWC", "EBVS", "HQTV"}
WEIGHTS = (0.25, 0.5, 1.0, 2.0)
SEEDS = {"dictionary": [f"k-neutral-cl11-s{s}" for s in range(3)], "contradictions": [f"k-synth-cl11-s{s}" for s in range(3)]}
FORMS = {"away from the dictionary": lambda s, a: s["base"] + a * (s["base"] - s["dictionary"]),
         "contradictions less dictionary": lambda s, a: s["base"] + a * (s["contradictions"] - s["dictionary"])}

if __name__ == "__main__":
    runs = ["base"] + [r for seeds in SEEDS.values() for r in seeds]
    arctic = {run: scores(run)[1] for run in runs}
    there = {run: others_scores(run) for run in runs}
    held = np.isin(l_spk, list(HELD_OUT))

    def mean_of(source, key):
        return {"base": source["base"] if key is None else source["base"][key]} | {
            name: np.mean([source[r] if key is None else source[r][key] for r in seeds], axis=0) for name, seeds in SEEDS.items()}

    one, two = mean_of(arctic, "l2a"), mean_of(there, None)

    def aucs(score_arctic, score_others):
        """AUC under every draw on development, the six held out, and the 972."""
        return {"development": StrataGPU(np.where(held, np.nan, score_arctic), l_err, l_ph).auc(ARCTIC),
                "held out": StrataGPU(np.where(held, score_arctic, np.nan), l_err, l_ph).auc(ARCTIC),
                "new learners": StrataGPU(np.where(SETS["reliable"], score_others, np.nan).ravel(), heard.ravel(), np.tile(U, len(ids))).auc(LEARNERS)}

    base = aucs(one["base"], two["base"])
    report = {"base": {k: interval(v) for k, v in base.items()}}
    for form, score in FORMS.items():
        rows = {a: aucs(score(one, a), score(two, a)) for a in WEIGHTS}
        chosen = max(WEIGHTS, key=lambda a: rows[a]["development"][0])
        report[form] = {"chosen": chosen} | {str(a): {k: interval(v - base[k]) for k, v in rows[a].items()} for a in WEIGHTS}
        print(form, "| chosen a =", chosen, "| minus base:", {k: report[form][str(chosen)][k] for k in base}, flush=True)
        for a in WEIGHTS:
            print("   a =", a, "development", report[form][str(a)]["development"], flush=True)
    (out / "saa" / "contrast.json").write_text(json.dumps(report, indent=1), encoding="utf8")
