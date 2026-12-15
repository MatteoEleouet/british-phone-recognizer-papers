# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: scores (second_opinion.load), every draw's AUC (StrataGPU) and the written shares on CUDA; supervised run 2026-12-14.
"""The readout of METHODOLOGY.md §4.69: the dictionary-label recipe fine-tuned with maximum-entropy CTC (`k-entropy-cl11-s0`,
finetune.py --entropy-beta 0.2) against the base and the three dictionary-label seeds, with second_opinion.py's scores, tests and
2 000 paired draws (the three seeds resampled as there); the share of the new learners' errors where it writes the dictionary
phone; and the validation frame entropy of the chosen epoch from the training log.

Usage (through run.sh, RESULTS_DIR=paper/results CACHE_DIR=paper/data/scores):
  python paper/entropy_eval.py /data /out /results /cache
Writes <results>/entropy.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "core")); sys.path.insert(1, str(Path(__file__).resolve().parent))
import second_opinion as so  # noqa: E402

RUN = "k-entropy-cl11-s0"
ARMS = {"base": ["base"], "dictionary": [f"k-neutral-cl11-s{s}" for s in range(3)], "dictionary s0": ["k-neutral-cl11-s0"], "entropy": [RUN]}
DIFF = [("entropy", "base"), ("entropy", "dictionary"), ("entropy", "dictionary s0"), ("dictionary", "base")]
TESTS = {"new learners": "others, reliable", "L2-ARCTIC (24)": "L2-ARCTIC, all", "French learners": "French, reliable"}
SCORES = {"paper's score": 0, "without blank": 1}


def main():
    S, texts = {}, {}
    for r in {r for v in ARMS.values() for r in v}:
        S[r], texts[r] = so.load(r)
    report = {"AUC": {}, "minus": {}, "written": {}}
    for tn, t in TESTS.items():
        T = so.TESTS[t]
        for sn, i in SCORES.items():
            A = {}
            for a, v in ARMS.items():
                per = [so.stratified(T["pick"](S[r][T["corpus"]])[:, i], T["err"], T["code"], T["factors"]) for r in v]
                A[a] = so.arm([np.stack([x, x], 1) for x in per])[:, 0]
            report["AUC"].setdefault(tn, {})[sn] = {a: so.q(v) for a, v in A.items()}
            report["minus"].setdefault(tn, {})[sn] = {f"{a} - {b}": so.q(A[a] - A[b]) for a, b in DIFF}
    d = [(np.ones(len(so.new)), np.ones(so.nw))] + [(so.count(len(so.new)), so.count(so.nw)) for _ in range(so.DRAWS)]
    at_heard = so.align_many(so.canon, [so.segs(so.others[s]["transcript"]) for s in so.new])
    W = {}
    for a, v in ARMS.items():
        per = [so.written_shares(so.written_many([so.others[s]["transcript"] for s in so.new], [texts[r][s] for s in so.new], at_heard), d, so.PLACES["reliable"]) for r in v]
        W[a] = so.arm(per)
    report["written"] = {a: {k: {"value": so.q(W[a][:, j]), "minus base": so.q(W[a][:, j] - W["base"][:, j]), "minus dictionary": so.q(W[a][:, j] - W["dictionary"][:, j])}
                             for j, k in enumerate(("expected", "heard"))} for a in ARMS}
    lines = [json.loads(x) for x in (so.out / "asr" / "runs" / RUN / "log.jsonl").read_text(encoding="utf8").splitlines() if x.strip()]
    best = next(x["best_val_per"] for x in lines if "best_val_per" in x)
    chosen = [x for x in lines if "epoch" in x and x.get("val_per") == best and x["epoch"] > 0]
    report["training"] = {"best validation PER": best, "chosen epoch": chosen[-1] if chosen else None,
                          "epochs": [x for x in lines if "epoch" in x]}
    m = report["minus"]
    loss = lambda t: -m[t]["paper's score"]["dictionary - base"][0]
    report["predictions (METHODOLOGY.md §4.69)"] = {
        "1: validation frame entropy at the chosen epoch above k-neutral-cl11-s0's 0.0705": bool(chosen) and chosen[-1]["frame_entropy"] > 0.0705,
        "2: below the base on the new learners and on L2-ARCTIC (points)": all(m[t]["paper's score"]["entropy - base"][0] < 0 for t in ("new learners", "L2-ARCTIC (24)")),
        "3: entropy - dictionary below half of (base - dictionary) on the new learners (points)": m["new learners"]["paper's score"]["entropy - dictionary"][0] < loss("new learners") / 2,
        "4: writes the dictionary phone at the new learners' errors more often than the base (point)": report["written"]["entropy"]["expected"]["minus base"][0] > 0}
    (so.results / "entropy.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
    print(json.dumps({k: report[k] for k in ("minus", "written", "training", "predictions (METHODOLOGY.md §4.69)")}, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
