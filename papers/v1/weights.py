# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: the mixed scores, every draw's AUC (StrataGPU) and Equation 3 with ties one half on CUDA; reproduces weights.json bit for bit.
"""Exploratory, in hindsight (asked by a referee): the phone-stratified AUC of the base averaged with a partner under every
weight λ of the partner, s = (1 − λ) s_base + λ s_partner, λ from 0 to 1 by 0.05, on the 972 new learners and the 24
L2-ARCTIC learners. Since λ is chosen after the results, a curve shows the best a partner could do, not what it does.
Partners: the two controls (the TIMIT recognizer's encoder and recipe, dictionary labels) and the TIMIT recognizer.
Scores, test sets and the 2000 bootstrap draws are second_opinion.py's own (λ = 0.5 gives its numbers); every λ is compared
with λ = 0 on the units both recognizers score. From the scores second_opinion.py cached.

Also a check of the tie convention: Strata (saa_common) orders an error and a correct production with equal scores by their
index, where Equation 3 of the paper counts the pair one half; « ties » gives the largest difference between the two, over the
recognizers of second_opinion.py alone, averaged with the base, and averaged by rank, on its main test sets.

On the GPU: the mixed scores, every draw's AUC (gpu_bootstrap.StrataGPU over second_opinion.py's draws, the same numpy draws, so
that the intervals are reproduced exactly) and Equation 3 with ties one half.

Usage (weights.sh): RESULTS_DIR=<results> CACHE_DIR=<scores cache> ./run.sh paper/weights.py /results /cache   Writes <results>/weights.json.
"""
import json

import numpy as np
import torch

import second_opinion as so  # noqa: E402  (reads /data /out <results> <cache> from sys.argv)
from gpu_bootstrap import StrataGPU

PARTNERS = {"British control": "x-xlsr-cl3-s0", "American control": "x-xlsr-us3-s0", "TIMIT": "timit-xlsr"}
TESTS = {"new learners": "others, reliable", "L2-ARCTIC": "L2-ARCTIC, all"}
LAMBDAS = [round(x, 2) for x in np.linspace(0, 1, 21)]
S = {r: dict(np.load(so.cache / f"{r}.three.npz")) for r in ["base", *PARTNERS.values()]}
ONES = lambda n: [(np.ones((1, 1)), np.zeros(n, dtype=int))]


@torch.no_grad()
def job(x):
    test, run, lam = x; T = so.TESTS[TESTS[test]]
    a, b = (so.gpu(T["pick"](S[r][T["corpus"]])[:, 0]) for r in ("base", run))
    s = torch.where(torch.isnan(a) | torch.isnan(b), torch.nan, (1 - lam) * a + lam * torch.nan_to_num(b, nan=0.0)).cpu().numpy()
    return StrataGPU(s, T["err"], T["code"]).auc(T["factors"])


@torch.no_grad()
def half(s, e, ph):
    """Equation 3 with unit weights, ties counted one half."""
    S, E = so.gpu(s), so.gpu(e)
    _, code = np.unique(ph, return_inverse=True); P = so.gpu(code)
    num = den = 0.0
    for p in range(int(code.max()) + 1):
        m = (P == p) & ~torch.isnan(S); good = torch.sort(S[m & ~E]).values; bad = S[m & E]
        if len(good) and len(bad):
            num += float(((torch.searchsorted(good, bad, side="left") + torch.searchsorted(good, bad, side="right")) / 2).sum()); den += len(good) * len(bad)
    return num / den


def ties(x):
    test, run = x; T = so.TESTS[test]; Z = dict(np.load(so.cache / f"{run}.three.npz"))
    if T["corpus"] not in Z:
        return 0.0
    b = T["pick"](dict(np.load(so.cache / "base.three.npz"))[T["corpus"]])[:, 0]; z = T["pick"](Z[T["corpus"]])
    cases = [z[:, i] for i in range(2)] + [so.averaged([b, z[:, 0]]), so.averaged([b, z[:, 0]], by_rank=True)]
    return max(abs(half(s, T["err"], T["code"]) - StrataGPU(s, T["err"], T["code"]).auc(ONES(len(s)))[0]) for s in cases)


def main():
    jobs = [(t, r, lam) for t in TESTS for r in PARTNERS.values() for lam in LAMBDAS]
    V = {j: job(j) for j in jobs}
    T3 = [(t, r) for t in ("others, reliable", "French, reliable", "L2-ARCTIC, all", "L2-ARCTIC, held out, new sentences") for r in so.RUNS]
    tie = max(map(ties, T3))
    report = {"lambdas": LAMBDAS, "draws": so.DRAWS, "ties": {"largest AUC difference, ties one half against ties by index": round(float(tie), 6),
                                                               "runs": so.RUNS}}
    for t in TESTS:
        for name, r in PARTNERS.items():
            zero = V[t, r, 0.0]; rows = [so.q(V[t, r, lam] - zero) for lam in LAMBDAS]
            best = int(np.argmax([x[0] for x in rows]))
            report.setdefault(t, {})[name] = {"AUC": [round(float(V[t, r, lam][0]), 6) for lam in LAMBDAS], "minus lambda 0": rows,
                                              "best lambda": LAMBDAS[best], "at the best lambda": rows[best],
                                              "lambdas whose interval is above zero": [lam for lam, x in zip(LAMBDAS, rows) if x[1] > 0]}
        T = report[t]["TIMIT"]["best lambda"]
        for name, r in PARTNERS.items():
            if name != "TIMIT":  # both at the weight best for each, in hindsight
                x = report[t][name]; x["TIMIT at its best lambda minus this partner at its best"] = so.q(V[t, "timit-xlsr", T] - V[t, r, x["best lambda"]])
    (so.results / "weights.json").write_text(json.dumps(report, indent=1), encoding="utf8")
    for t in TESTS:
        for name in PARTNERS:
            x = report[t][name]; print(t, name, "best", x["best lambda"], x["at the best lambda"], "half", x["minus lambda 0"][10], "above zero at", x["lambdas whose interval is above zero"], x.get("TIMIT at its best lambda minus this partner at its best"), flush=True)


if __name__ == "__main__":
    main()
