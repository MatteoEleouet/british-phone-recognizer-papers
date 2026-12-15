# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED (q0127, 2026-12-14, supervised): scores, mixed scores, every draw's AUC (StrataGPU) on CUDA through second_opinion.py and referee_eval.py; reproduces referee.json's two-seed λ readout exactly.
"""The readouts of METHODOLOGY.md §4.77 and §4.78, with paper 1's own scorers (paper/second_opinion.py: the scores, the test sets,
the phone-stratified AUC and its 2 000 draws of speakers and words or prompts, the « written » share; paper/referee_eval.py: the
score mixing, the seed resampling of an arm and the partner weight λ chosen on L2-ARCTIC). No setting is chosen here.

- 477: the base fine-tuned on TIMIT, hand labels (k-timithand-s0/s1) against dictionary labels (k-timitdict-s0/s1), each read
  alone like paper 1's fine-tuned arms. Paired AUC differences dict − base, hand − base, hand − dict on L2-ARCTIC (24 learners)
  and the 972 learners, the two seeds of an arm pooled and resampled in every draw (referee_eval.py's seed2, the same pick for
  both arms); the share of the 972 learners' errors where each arm writes the dictionary phone; each run's validation PER.
  Writes <results>/timit-finetune.json.
- 478: the label-only control with its third seed (x-xlsr-timit{dict,hand}-s0/s1/s2), as a second opinion of the base:
  (1 − λ) s_base + λ s_partner, λ chosen on the 24 L2-ARCTIC learners as referee_eval.py chooses it (the λ that maximises the
  mean over a recipe's runs of their point AUC), applied unchanged to the 972 learners, the three seeds pooled and resampled
  (second_opinion.py's seed_draws, the same pick for both arms). Writes <results>/timit-third-seed.json.
- check: the two-seed λ readout of referee_eval.py recomputed by this script, against paper/results/referee.json (read only).
  Writes <results>/timit-ft-check.json.

The written draws are taken first after import, as second_opinion.py and paper/timit_labels_eval.py take them.
On the GPU, through second_opinion.py's and referee_eval.py's functions: scoring a run read for the first time, every draw's AUC
(StrataGPU), the mixed scores, the alignments and the sums over draws of the written share.

Usage: ./gpuq.sh submit -- timit_finetune_eval.py <results> <scores cache> 477|478|check   (gpuq adds /data /out first)
The cache holds <run>.three.npz/.json (second_opinion.load); new runs are scored into it.
"""
import json
import sys
from pathlib import Path

MODE = sys.argv.pop(5)  # before second_opinion reads (and trims) sys.argv
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "papers" / "v1"))
import numpy as np  # noqa: E402

import second_opinion as so  # noqa: E402  (reads /data /out <results> <cache> from sys.argv)
import referee_eval as rf  # noqa: E402  (loads its own runs' cached scores from the same cache)

NEW, L2 = "others, reliable", "L2-ARCTIC, all"
TESTS = {"972 learners": NEW, "L2-ARCTIC (24)": L2}
SCORES = {"paper's score": 0, "without blank": 1}
d = [(np.ones(len(so.new)), np.ones(so.nw))] + [(so.count(len(so.new)), so.count(so.nw)) for _ in range(so.DRAWS)]


def use(runs):
    """Scores of runs absent from referee_eval's set, scored (and cached) on first reading."""
    texts = {}
    for r in runs:
        S, texts[r] = so.load(r)
        rf.S.setdefault(r, S)
    return texts


def pool(v):
    """referee_eval.arm's pooling of runs' draws (also for the written shares): the mean, the seeds resampled in every draw but the
    first, two runs by referee_eval.seed2, three by second_opinion.seed_draws."""
    v = np.stack(v)
    if len(v) == 1:
        return v[0]
    pick = so.seed_draws if len(v) == 3 else rf.seed2
    return np.array([v[:, 0].mean(0)] + [v[pick[j], j].mean(0) for j in range(1, v.shape[1])])


def val_per(run):
    lines = [json.loads(x) for x in (so.out / "asr" / "runs" / run / "log.jsonl").read_text(encoding="utf8").splitlines() if x.strip()]
    end = next(x for x in lines if "best_val_per" in x)
    return {"best validation PER": end["best_val_per"], "before training": end["base_val_per"],
            "stopped": next((x["stopped"] for x in lines if "stopped" in x), None)}


def finetune():
    arms = {"base": ["base"], "dictionary": [f"k-timitdict-s{s}" for s in range(2)], "hand": [f"k-timithand-s{s}" for s in range(2)]}
    texts = use(r for v in arms.values() for r in v)
    diff = [("dictionary", "base"), ("hand", "base"), ("hand", "dictionary")]
    report = {"arms": arms, "AUC": {}, "minus": {}, "written": {}, "validation": {}}
    for tn, t in TESTS.items():
        for sn, i in SCORES.items():
            A = {a: rf.arm(t, v, i) for a, v in arms.items()}
            report["AUC"].setdefault(tn, {})[sn] = {a: so.q(x) for a, x in A.items()}
            report["minus"].setdefault(tn, {})[sn] = {f"{a} - {b}": so.q(A[a] - A[b]) for a, b in diff}
    at_heard = so.align_many(so.canon, [so.segs(so.others[s]["transcript"]) for s in so.new])
    W = {a: pool([so.written_shares(so.written_many([so.others[s]["transcript"] for s in so.new], [texts[r][s] for s in so.new], at_heard), d,
                                    so.PLACES["reliable"]) for r in v]) for a, v in arms.items()}
    report["written"] = {a: {k: {"value": so.q(W[a][:, j]), "minus base": so.q(W[a][:, j] - W["base"][:, j]),
                                 "minus dictionary": so.q(W[a][:, j] - W["dictionary"][:, j])} for j, k in enumerate(("expected", "heard"))} for a in arms}
    report["validation"] = {r: val_per(r) for a in ("dictionary", "hand") for r in arms[a]}
    m = {tn: report["minus"][tn]["paper's score"] for tn in TESTS}
    report["predictions (METHODOLOGY.md §4.77)"] = {
        "1: dict - base below zero, interval below zero, on both corpora": all(m[t]["dictionary - base"][2] < 0 for t in TESTS),
        "2: hand - dict above zero, interval above zero, on both corpora": all(m[t]["hand - dictionary"][1] > 0 for t in TESTS),
        "3: hand - base >= -0.010 at the point on both corpora": all(m[t]["hand - base"][0] >= -0.010 for t in TESTS),
        "4: hand runs write the dictionary phone at the 972's errors less often than dict runs (point)": report["written"]["hand"]["expected"]["minus dictionary"][0] < 0}
    return "timit-finetune.json", report


def lambda_readout(seeds):
    """referee_eval.py's « lambda from L2-ARCTIC » for the label-only control with these seeds."""
    D, H = [rf.DICT.format(s) for s in seeds], [rf.HAND.format(s) for s in seeds]
    use(r for r in D + H if r not in rf.S)
    curve = {r: [rf.point(L2, f"base+{r}", lam) for lam in rf.LAMBDAS] for r in D + H}
    partners = {"dictionary": D, "hand": H}
    lam = {p: rf.LAMBDAS[int(np.argmax(np.mean([curve[r] for r in runs], 0)))] for p, runs in partners.items()}
    res = {"runs": partners, "lambda": lam, "L2-ARCTIC point AUC per lambda": {r: [round(x, 6) for x in c] for r, c in curve.items()}}
    for tn, t in TESTS.items():
        base = rf.draws(t, "base")
        A = {p: rf.arm(t, [f"base+{r}" for r in runs], 0, lam[p]) for p, runs in partners.items()}
        res[tn] = {"base + dictionary - base": so.q(A["dictionary"] - base), "base + hand - base": so.q(A["hand"] - base),
                   "base + hand - base + dictionary": so.q(A["hand"] - A["dictionary"])}
    return res


def third_seed():
    report = {"three seeds": lambda_readout(range(3))}
    x = report["three seeds"]["972 learners"]["base + hand - base + dictionary"]
    report["predictions (METHODOLOGY.md §4.78)"] = {"1: hand pair - dict pair > 0 with its interval above zero on the 972 learners": x[0] > 0 and x[1] > 0}
    return "timit-third-seed.json", report


def check():
    mine = lambda_readout(range(2))
    old = json.loads((Path(__file__).resolve().parents[2] / "papers" / "v1" / "results" / "referee.json").read_text(encoding="utf8"))["lambda from L2-ARCTIC"]
    pairs = {"lambda, dictionary": [mine["lambda"]["dictionary"], old["lambda"]["dictionary, two seeds"]],
             "lambda, hand": [mine["lambda"]["hand"], old["lambda"]["hand, two seeds"]],
             "hand - dictionary, two seeds, 972": [mine["972 learners"]["base + hand - base + dictionary"], old["new learners, differences"]["hand - dictionary, two seeds"]]}
    return "timit-ft-check.json", {"this script against referee.json": pairs, "equal": all(a == b for a, b in pairs.values())}


if __name__ == "__main__":
    name, report = {"477": finetune, "478": third_seed, "check": check}[MODE]()
    (so.results / name).write_text(json.dumps(report, indent=1, ensure_ascii=False, default=lambda o: o.item()), encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("AUC",)}, ensure_ascii=False, indent=1, default=lambda o: o.item())[:6000], flush=True)
