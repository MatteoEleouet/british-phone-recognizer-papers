# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: scores (second_opinion.load's gpu_score), every draw's AUC (StrataGPU) and the written shares on CUDA.
"""The readout of METHODOLOGY.md §4.68: the head trained with CTC on TIMIT's hand labels (head_ctc.py, `hc-timithand-tf`) against
the distilled head (`h3-tf`), alone and averaged with the base, with second_opinion.py's scores, tests and 2 000 paired draws.

Also: where the new learners err, the share at which each writes the dictionary phone (second_opinion.py's « written »).

Usage (through run.sh, RESULTS_DIR=paper/results CACHE_DIR=paper/data/scores):
  python paper/head_ctc_eval.py /data /out /results /cache
Writes <results>/head-ctc.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "core")); sys.path.insert(1, str(Path(__file__).resolve().parent))
import second_opinion as so  # noqa: E402

RUNS = {"base": "base", "distilled head": "h3-tf", "CTC head": "hc-timithand-tf", "timit": "timit-xlsr", "timit hand s0": "x-xlsr-timithand-s0"}
ARMS = {**RUNS, **{f"base + {a}": f"base+{r}" for a, r in RUNS.items() if a != "base"}}
DIFF = [(a, "base") for a in ARMS if a != "base"] + [("base + CTC head", "base + distilled head"), ("CTC head", "distilled head"),
                                                     ("base + CTC head", "base + timit hand s0"), ("base + distilled head", "base + timit")]
TESTS = {"new learners": "others, reliable", "French learners": "French, reliable", "L2-ARCTIC (24)": "L2-ARCTIC, all",
         "L2-ARCTIC, held out, new sentences": "L2-ARCTIC, held out, new sentences"}
SCORES = {"paper's score": 0, "without blank": 1, "ranks averaged": 3}


def main():
    S, texts = {}, {}
    for r in RUNS.values():
        S[r], texts[r] = so.load(r)
    report = {"runs": RUNS, "AUC": {}, "minus": {}, "written": {}}
    for tn, t in TESTS.items():
        T = so.TESTS[t]
        for sn, i in SCORES.items():
            A = {a: so.stratified(so.averaged([T["pick"](S[p][T["corpus"]])[:, i % 3] for p in r.split("+")], i == 3), T["err"], T["code"], T["factors"])
                 for a, r in ARMS.items() if (i < 3 or "+" in r)}
            if i == 3:
                A |= {a: v for a, v in report["_alone"][tn].items()}
            else:
                report.setdefault("_alone", {}).setdefault(tn, {a: A[a] for a, r in ARMS.items() if "+" not in r and i == 0})
            report["AUC"].setdefault(tn, {})[sn] = {a: so.q(v) for a, v in A.items()}
            report["minus"].setdefault(tn, {})[sn] = {f"{a} - {b}": so.q(A[a] - A[b]) for a, b in DIFF if a in A and b in A}
    del report["_alone"]
    d = [(np.ones(len(so.new)), np.ones(so.nw))] + [(so.count(len(so.new)), so.count(so.nw)) for _ in range(so.DRAWS)]
    at_heard = so.align_many(so.canon, [so.segs(so.others[s]["transcript"]) for s in so.new])
    W = {}
    for a, r in RUNS.items():
        X = so.written_many([so.others[s]["transcript"] for s in so.new], [texts[r][s] for s in so.new], at_heard)
        W[a] = so.written_shares(X, d, so.PLACES["reliable"])
    report["written"] = {a: {k: {"value": so.q(W[a][:, j]), "minus base": so.q(W[a][:, j] - W["base"][:, j])} for j, k in enumerate(("expected", "heard"))} for a in RUNS}
    m = report["minus"]
    report["predictions (METHODOLOGY.md §4.68)"] = {
        "1: base + CTC head - base positive on the new learners (point)": m["new learners"]["paper's score"]["base + CTC head - base"][0] > 0,
        "2: base + CTC head below base + distilled head on the new learners and the held-out learners' new sentences (points)":
            all(m[t]["paper's score"]["base + CTC head - base + distilled head"][0] < 0 for t in ("new learners", "L2-ARCTIC, held out, new sentences")),
        "3: the CTC head writes the dictionary phone at errors less often than the base (point)": report["written"]["CTC head"]["expected"]["minus base"][0] < 0}
    (so.results / "head-ctc.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
    print(json.dumps({k: report[k] for k in ("minus", "written", "predictions (METHODOLOGY.md §4.68)")}, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
