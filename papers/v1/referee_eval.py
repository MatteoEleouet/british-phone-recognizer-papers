# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED (q0120, 2026-12-14, supervised): mixed scores, every draw's AUC (StrataGPU), per-speaker AUCs and the alignment of the two readings on CUDA; reproduces second_opinion.json and timit-labels.json exactly.
"""Descriptive re-analyses asked by the referee of paper 1 (2026-12-14), from the scores second_opinion.py cached and on its
own draws (2 000 draws of speakers and words or prompts, the same numpy draws), so that every interval is paired with the
paper's. No recognizer is run and no setting is chosen on the new learners. Written to <results>/referee.json.

1. « per speaker »: the AUC gain of the base averaged with a partner, speaker by speaker (each speaker's own phone-stratified
   AUC, Equation 3 with that speaker's units only), on the six held-out L2-ARCTIC learners and on the 972 new learners, with an
   exact two-sided sign test over the speakers whose gain is not zero.
2. « lambda from L2-ARCTIC »: the partner weight λ of (1 − λ) s_base + λ s_partner chosen on the 24 L2-ARCTIC learners (best point
   AUC over λ = 0, 0.05, …, 1), then applied unchanged to the 972 new learners; for a recipe with two seeds, the λ that maximises
   the mean of its two runs' AUC on L2-ARCTIC.
3. « two seeds pooled »: the label-only control's two runs per labelling as one arm, the seed resampled in every draw (as
   second_opinion.py resamples the three seeds of the fine-tuned arms), equal weights and the λ of 2.
4. « unit subsets »: the main comparisons on the new learners restricted to consonant units, and to the units whose American
   reading (eSpeak NG en-us in the bench lexicon, aligned word by word with the British reading) has the same broad symbol.
5. « primary contrasts »: six contrasts declared primary after review, each fixed by a prediction written before its run;
   two-sided bootstrap p-values (twice the smaller share of draws on either side of zero) and Holm's adjustment.
6. « held out »: the label-only control on the six held-out L2-ARCTIC learners (the paper's table of partners).

On the GPU: every mixed score, every draw's AUC (gpu_bootstrap.StrataGPU; a speaker's AUC is a draw whose weights are that
speaker's indicator), the alignments of the two readings (gpu_bootstrap.align_many).

Usage (referee_eval.sh): RESULTS_DIR=<results> CACHE_DIR=<scores cache> ./run.sh paper/referee_eval.py /results /cache
"""
import json
import math

import numpy as np
import torch

import second_opinion as so  # noqa: E402  (reads /data /out <results> <cache> from sys.argv)
from gpu_bootstrap import StrataGPU, align_many  # noqa: E402
from saa_common import PARAGRAPH, broad, is_consonant  # noqa: E402

DICT, HAND = "x-xlsr-timitdict-s{}", "x-xlsr-timithand-s{}"
RUNS = ["base", "timit-xlsr", "h3-tf", "x-xlsr-cl3-s0", "x-xlsr-us3-s0"] + [f"k-{k}-cl11-s{s}" for k in ("neutral", "synth") for s in range(3)] \
    + [x.format(s) for x in (DICT, HAND) for s in range(2)]
S = {r: dict(np.load(so.cache / f"{r}.three.npz")) for r in RUNS}
NEW, L2, HELD, HELDNEW = "others, reliable", "L2-ARCTIC, all", "L2-ARCTIC, held out", "L2-ARCTIC, held out, new sentences"
LAMBDAS = [round(x, 2) for x in np.linspace(0, 1, 21)]
seed2 = [None] + [np.random.default_rng(1000 + j).integers(0, 2, 2) for j in range(so.DRAWS)]  # the two seeds resampled in every draw


@torch.no_grad()
def mixed(T, run, i=0, lam=None):
    """The score of a run, or of the base and a partner (« base+x »): equal mean (second_opinion.averaged) or (1 − λ) base + λ x."""
    parts = [T["pick"](S[r][T["corpus"]])[:, i] for r in run.split("+")]
    if lam is None:
        return so.averaged(parts)
    a, b = so.gpu(parts[0]), so.gpu(parts[1])
    return torch.where(torch.isnan(a) | torch.isnan(b), torch.nan, (1 - lam) * a + lam * torch.nan_to_num(b, nan=0.0)).cpu().numpy()


SUBSETS = {}


def test_of(name, sub=None):
    T = so.TESTS[name]
    if sub is None:
        return T["err"], T["code"], T["factors"], slice(None)
    m = SUBSETS[sub]
    return T["err"][m], T["code"][m], [(c, u[m]) for c, u in T["factors"]], m


MEMO = {}


def draws(name, run, i=0, lam=None, sub=None):
    key = (name, run, i, lam, sub)
    if key not in MEMO:
        err, code, F, m = test_of(name, sub)
        MEMO[key] = so.stratified(mixed(so.TESTS[name], run, i, lam)[m], err, code, F)
    return MEMO[key]


def arm(name, runs, i=0, lam=None, sub=None):
    """Mean over runs, the runs resampled in every draw but the first (three seeds: second_opinion.py's draws; two: seed2)."""
    v = np.stack([draws(name, r, i, lam if not isinstance(lam, dict) else lam[r], sub) for r in runs])
    if len(v) == 1:
        return v[0]
    pick = so.seed_draws if len(v) == 3 else seed2
    return np.array([v[:, 0].mean(0)] + [v[pick[j], j].mean(0) for j in range(1, v.shape[1])])


def point(name, run, lam):
    T = so.TESTS[name]; s = mixed(T, run, 0, lam)
    return float(StrataGPU(s, T["err"], T["code"]).auc([(np.ones((1, 1)), np.zeros(len(s), dtype=int))])[0])


def sign_test(gains):
    g = [x for x in gains if x == x and x != 0]; n, k = len(g), sum(x > 0 for x in g)
    tail = sum(math.comb(n, j) for j in range(min(k, n - k) + 1)) / 2 ** n
    return {"speakers": len(gains), "positive": k, "negative": n - k, "zero or undefined": len(gains) - n, "p, two-sided": round(min(1.0, 2 * tail), 6)}


def per_speaker(name, pairs):
    T = so.TESTS[name]; spk = T["factors"][0][1]; n = int(spk.max()) + 1
    eye = [(np.eye(n), spk)]
    res = {}
    for a, b in pairs:
        A, B = (StrataGPU(mixed(T, r), T["err"], T["code"]).auc(eye) for r in (a, b))
        g = A - B
        res[f"{a} - {b}"] = {"gains": [round(float(x), 6) for x in g], "median": round(float(np.nanmedian(g)), 6), "sign test": sign_test(list(g))}
    return res


def p_two_sided(d):
    x = d[1:][~np.isnan(d[1:])]
    return min(1.0, 2 * min(float(np.mean(x <= 0)), float(np.mean(x >= 0))))


def main():
    report = {"draws": so.DRAWS}
    # 1. Per speaker.
    names = list(np.unique(so.l_spk[so.held]))
    assert names == sorted(so.HELD_OUT), names
    report["per speaker"] = {"held-out L2-ARCTIC learners": names,
                             HELD: per_speaker(HELD, [("base+timit-xlsr", "base")]),
                             HELDNEW: per_speaker(HELDNEW, [("base+timit-xlsr", "base"), ("base+h3-tf", "base")]),
                             "new learners": per_speaker(NEW, [("base+timit-xlsr", "base"), ("base+h3-tf", "base")])}
    # 2. λ chosen on L2-ARCTIC, applied to the new learners.
    partners = {"British control": ["x-xlsr-cl3-s0"], "American control": ["x-xlsr-us3-s0"], "TIMIT": ["timit-xlsr"],
                **{f"dictionary, seed {s}": [DICT.format(s)] for s in range(2)}, **{f"hand, seed {s}": [HAND.format(s)] for s in range(2)},
                "dictionary, two seeds": [DICT.format(s) for s in range(2)], "hand, two seeds": [HAND.format(s) for s in range(2)]}
    curve = {r: [point(L2, f"base+{r}", lam) for lam in LAMBDAS] for r in dict.fromkeys(x for v in partners.values() for x in v)}
    lam = {}
    for p, runs in partners.items():
        mean = np.mean([curve[r] for r in runs], 0); lam[p] = LAMBDAS[int(np.argmax(mean))]
    base_new = draws(NEW, "base")
    A = {p: arm(NEW, [f"base+{r}" for r in runs], 0, lam[p]) for p, runs in partners.items()}
    L = {"chosen on": "L2-ARCTIC, all 24 learners, best point AUC", "lambda": lam,
         "L2-ARCTIC AUC at the chosen lambda": {p: round(float(np.mean([curve[r][LAMBDAS.index(lam[p])] for r in runs])), 6) for p, runs in partners.items()},
         "new learners, minus base": {p: so.q(v - base_new) for p, v in A.items()}}
    L["new learners, differences"] = {
        "TIMIT - British control": so.q(A["TIMIT"] - A["British control"]), "TIMIT - American control": so.q(A["TIMIT"] - A["American control"]),
        **{f"hand - dictionary, seed {s}": so.q(A[f"hand, seed {s}"] - A[f"dictionary, seed {s}"]) for s in range(2)},
        "hand - dictionary, two seeds": so.q(A["hand, two seeds"] - A["dictionary, two seeds"])}
    report["lambda from L2-ARCTIC"] = L
    # 3. Two seeds pooled, equal weights.
    P = {}
    for name, short in ((NEW, "new learners"), (L2, "L2-ARCTIC (24)"), (HELD, "L2-ARCTIC, held out (6)")):
        for i, score in ((0, "paper's score"), (1, "without blank")):
            b = draws(name, "base", i)
            d, h = (arm(name, [x.format(s) for s in range(2)], i) for x in (DICT, HAND))
            bd, bh = (arm(name, [f"base+{x.format(s)}" for s in range(2)], i) for x in (DICT, HAND))
            P.setdefault(short, {})[score] = {"dictionary - base": so.q(d - b), "hand - base": so.q(h - b), "hand - dictionary": so.q(h - d),
                                              "base + dictionary - base": so.q(bd - b), "base + hand - base": so.q(bh - b),
                                              "base + hand - base + dictionary": so.q(bh - bd)}
    report["two seeds pooled"] = P
    # 6. The label-only control (seed 0) on the six held-out learners, as the table of partners shows the others.
    b = draws(HELD, "base")
    report["held out (6), seed 0"] = {f"{k} - base": so.q(draws(HELD, r) - b) for k, r in
                                      (("dictionary", DICT.format(0)), ("hand", HAND.format(0)), ("base + dictionary", "base+" + DICT.format(0)), ("base + hand", "base+" + HAND.format(0)))}
    # 4. Unit subsets of the new learners.
    lex = json.loads((so.data / "lexicon" / "lexicon-en.json").read_text(encoding="utf8"))
    agree = np.zeros(len(so.units), bool)
    for w, word in enumerate(PARAGRAPH.split()):
        key = word.strip(".,:;").lower(); uk, us = lex["uk"][key].split(" "), lex["us"][key].split(" ")
        at = [k for k in range(len(so.units)) if so.unit_word[k] == w]
        assert [so.units[k] for k in at] == uk, (word, uk)
        a, b2 = [broad(x) for x in uk], [broad(x) for x in us]
        for k, j in zip(at, align_many(a, [b2])[0]):
            agree[k] = j is not None and a[at.index(k)] == b2[j]
    T = so.TESTS[NEW]; n = T["speakers"]; keep = np.tile(so.SETS["reliable"] & (so.unit_w >= 0), n)
    assert keep.sum() == len(T["err"])
    cons = np.array([is_consonant(u) for u in so.U])
    SUBSETS["consonants"] = np.tile(cons, n)[keep]; SUBSETS["American reading agrees"] = np.tile(agree, n)[keep]
    SUBSETS["consonants, American reading agrees"] = np.tile(cons & agree, n)[keep]
    rel = so.SETS["reliable"] & (so.unit_w >= 0)
    U = {"units of the paragraph kept": int(rel.sum()), "units with an American reading that differs": sorted({so.units[k] + " (" + PARAGRAPH.split()[so.unit_word[k]].strip(".,:;") + ")" for k in np.where(rel & ~agree)[0]})}
    comps = {"dictionary - base": (["k-neutral-cl11-s{}".format(s) for s in range(3)], ["base"]),
             "contradictions - dictionary": (["k-synth-cl11-s{}".format(s) for s in range(3)], ["k-neutral-cl11-s{}".format(s) for s in range(3)]),
             "base + timit - base": (["base+timit-xlsr"], ["base"]), "base + head - base": (["base+h3-tf"], ["base"]),
             **{f"base + hand - base + dictionary, seed {s}": (["base+" + HAND.format(s)], ["base+" + DICT.format(s)]) for s in range(2)},
             "base + hand - base + dictionary, two seeds": (["base+" + HAND.format(s) for s in range(2)], ["base+" + DICT.format(s) for s in range(2)])}
    for sub in [None, *SUBSETS]:
        label = sub or "all reliable units"
        e = T["err"] if sub is None else T["err"][SUBSETS[sub]]
        U[label] = {"units": int(len(e)), "errors": int(e.sum()),
                    "minus": {c: so.q(arm(NEW, a, 0, None, sub) - arm(NEW, b2, 0, None, sub)) for c, (a, b2) in comps.items()}}
    report["unit subsets, new learners"] = U
    # 5. Primary contrasts, Holm.
    neutral, synth = ["k-neutral-cl11-s{}".format(s) for s in range(3)], ["k-synth-cl11-s{}".format(s) for s in range(3)]
    primary = {"1. dictionary labels - base, L2-ARCTIC (24)": arm(L2, neutral) - draws(L2, "base"),
               "2. contradictions - dictionary labels, L2-ARCTIC (24)": arm(L2, synth) - arm(L2, neutral),
               "3. base + TIMIT - base, new learners": draws(NEW, "base+timit-xlsr") - draws(NEW, "base"),
               "4. base + head - base, new learners": draws(NEW, "base+h3-tf") - draws(NEW, "base"),
               **{f"{5 + s}. base + hand - base + dictionary, seed {s}, new learners": draws(NEW, "base+" + HAND.format(s)) - draws(NEW, "base+" + DICT.format(s)) for s in range(2)}}
    ps = {k: p_two_sided(v) for k, v in primary.items()}; order = sorted(ps, key=ps.get); m = len(ps); adj, run = {}, 0.0
    for r, k in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[k])); adj[k] = run
    report["primary contrasts"] = {k: {"difference": so.q(v), "p, two-sided bootstrap": round(ps[k], 6), "p, Holm": round(adj[k], 6),
                                       "below 0.05 after Holm": adj[k] < 0.05} for k, v in primary.items()}
    report["primary contrasts, note"] = f"p resolution 1/{so.DRAWS}; a p of 0 means no draw on the other side of zero (p < {2 / so.DRAWS})"
    # Checks against second_opinion.json and timit-labels.json (the same draws must give the published intervals).
    SO = json.loads((so.results / "second_opinion.json").read_text(encoding="utf8"))["minus"]
    TL = json.loads((so.results / "timit-labels.json").read_text(encoding="utf8"))
    checks = [(primary["3. base + TIMIT - base, new learners"], SO[NEW]["with blank"]["base + timit - base"]),
              (primary["1. dictionary labels - base, L2-ARCTIC (24)"], SO[L2]["with blank"]["neutral - base"]),
              (primary["5. base + hand - base + dictionary, seed 0, new learners"], TL["minus"]["972 learners"]["paper's score"]["base + hand - base + dictionary"])]
    report["largest difference against the published intervals"] = max(abs(x - y) for a, b2 in checks for x, y in zip(so.q(a), b2))
    (so.results / "referee.json").write_text(json.dumps(report, indent=1, ensure_ascii=False, default=lambda o: o.item()), encoding="utf8")
    print(json.dumps(report["primary contrasts"], ensure_ascii=False, indent=1, default=lambda o: o.item()), flush=True)


if __name__ == "__main__":
    main()
