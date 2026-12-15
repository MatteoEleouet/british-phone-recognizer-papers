# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: raw logits, merges, alignments (frame_tokens), every draw's AUC (StrataGPU) on CUDA; supervised run 2026-12-14.
"""Paper 1's comparisons under a logit-based score, GOP_MaxLogit (Parikh et al., Interspeech 2025, Eq. 3; METHODOLOGY.md §4.67).

Per recording: the raw logits of logits.py's files; the paper's CTC Viterbi alignment of the canonical tokens on the merged log
posteriors (gpu_score.frame_tokens, the recursion of the paper's score); per token, the maximum over its aligned frames of its merged
logit (log-sum-exp of the members' logits, whose softmax is the sum of their posteriors, as the paper's merge); per unit, the mean
over its tokens that got frames; error score = minus that (higher = more likely an error); NaN without frames. Pairs: the mean of
the two recognizers' scores (the paper's Eq. 2) and the mean of their ranks. Draws, tests and seeds: second_opinion.py's.

Check: for the base, the paper's own score (mean over the same frames of log p(token) minus the best other symbol, blank included)
is recomputed from these alignments and compared with the cached one (<cache>/base.three.npz).

Usage (through run.sh, RESULTS_DIR=paper/results CACHE_DIR=paper/data/scores):
  python paper/maxlogit_eval.py /data /out /results /cache
Scores are cached as <cache>/<run>.maxlogit.npz; writes <results>/maxlogit.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "core")); sys.path.insert(1, str(Path(__file__).resolve().parent))
import second_opinion as so  # noqa: E402  (reads /data /out /results /cache from sys.argv)
from gpu_score import frame_tokens, raw_logits, tokens_of, vocab_and_merger  # noqa: E402

DEV = "cuda"
SEEDS = range(3)
seeds = lambda k: [f"k-{k}-cl11-s{s}" for s in SEEDS]
ALONE = {"base": ["base"], "dictionary": seeds("neutral"), "contradictions": seeds("synth"), "timit": ["timit-xlsr"], "head": ["h3-tf"],
         "british control": ["x-xlsr-cl3-s0"], "american control": ["x-xlsr-us3-s0"],
         "timit dictionary s0": ["x-xlsr-timitdict-s0"], "timit hand s0": ["x-xlsr-timithand-s0"],
         "timit dictionary s1": ["x-xlsr-timitdict-s1"], "timit hand s1": ["x-xlsr-timithand-s1"]}
ARMS = ALONE | {f"base + {a}": [f"base+{r}" for r in v] for a, v in ALONE.items() if a != "base"}
DIFF = [("dictionary", "base"), ("contradictions", "dictionary"), ("contradictions", "base"), ("base + dictionary", "base"),
        ("base + british control", "base"), ("base + timit", "base"), ("base + timit", "base + british control"),
        ("base + american control", "base"), ("base + timit", "base + american control"), ("base + head", "base"),
        ("base + timit", "base + dictionary"), ("base + timit hand s0", "base + timit dictionary s0"),
        ("base + timit hand s1", "base + timit dictionary s1"), ("base + timit hand s0", "base"), ("base + timit dictionary s0", "base")]
TESTS = {"new learners": "others, reliable", "French learners": "French, reliable", "L2-ARCTIC (24)": "L2-ARCTIC, all",
         "L2-ARCTIC, held out, new sentences": "L2-ARCTIC, held out, new sentences"}
CORPORA = {"saa": so.PEOPLE["saa"], "l2a": so.UTT, "saa-others": so.new}


@torch.no_grad()
def scored(run, corpus, folder, ids, block=48):
    """Per recording, units x 2: minus the MaxLogit of each unit, and the paper's score (blank a competitor) on the same frames."""
    vocab, blank, merge = vocab_and_merger(so.data, so.out, run)
    res = []
    for start in range(0, len(ids), block):
        chunk = ids[start:start + block]
        raw = [torch.as_tensor(raw_logits(folder / f"{u}.bin").copy(), device=DEV).double() for u in chunk]
        logit = [merge(x) for x in raw]  # log-sum-exp over the members of each merged symbol
        lps = [merge(x.log_softmax(-1)) for x in raw]
        readings = [so.can[so.utt[u]["utt"]] if corpus == "l2a" else so.units for u in chunk]
        spelled = [tokens_of(r, merge.names) for r in readings]
        owners = frame_tokens(lps, [flat for _, flat, _ in spelled], block=block)
        for lg, lp, (toks, flat, owner), o in zip(logit, lps, spelled, owners):
            on = torch.nonzero(o >= 0).flatten(); k = o[on]
            tok = torch.as_tensor(flat, device=DEV)[k]
            n_tok = len(flat)
            best = torch.full((n_tok,), -torch.inf, dtype=torch.float64, device=DEV).scatter_reduce(0, k, lg[on, tok], "amax")
            x = lp[on, tok]
            top, arg = lp[on].topk(2, 1)
            margin = x - torch.where(arg[:, 0] == tok, top[:, 1], top[:, 0])
            frames = torch.bincount(k, minlength=n_tok).double()
            mean_margin = torch.zeros(n_tok, dtype=torch.float64, device=DEV).index_add(0, k, margin) / frames.clamp(min=1)
            has = frames > 0
            own = torch.as_tensor(owner, device=DEV)
            n = torch.zeros(len(toks), dtype=torch.float64, device=DEV).index_add(0, own, has.double())
            u = []
            for v in (best, mean_margin):
                s = torch.zeros(len(toks), dtype=torch.float64, device=DEV).index_add(0, own, torch.where(has, v, 0.0))
                u.append(torch.where(n > 0, -s / n.clamp(min=1), torch.nan))
            res.append(torch.stack(u, 1).cpu().numpy())
    return res


def load(run):
    """A run's MaxLogit scores (units x 3: MaxLogit, the paper's score on the same frames, NaN) on each corpus, cached."""
    f = so.cache / f"{run}.maxlogit.npz"
    res = dict(np.load(f)) if f.exists() else {}
    for corpus, ids in CORPORA.items():
        if corpus in res:
            continue
        folder = so.where(run, corpus)
        if folder is None:
            print(run, corpus, "no outputs on disk", flush=True); continue
        r = scored(run, corpus, folder, ids)
        if corpus == "l2a":
            res[corpus] = np.full((len(so.L2A), 3), np.nan)
            for u, s in zip(ids, r):
                for n, k in so.POS.get(u, []):
                    res[corpus][n, :2] = s[k]
        else:
            res[corpus] = np.concatenate([np.array(r), np.full(np.array(r).shape[:-1] + (1,), np.nan)], -1)
        np.savez(f, **res); print(run, corpus, "scored", flush=True)
    return res


def main():
    runs = sorted({r for v in ALONE.values() for r in v})
    S = {r: load(r) for r in runs}
    check = {}  # every run's outputs (the regenerated ones included) and alignments give back its cached paper's score
    for r in runs:
        cached = so.load(r)[0]
        for c in ("saa", "l2a", "saa-others"):
            if c in S[r] and c in cached:
                a, b = S[r][c][..., 1], cached[c][..., 0]
                ok = ~np.isnan(a) & ~np.isnan(b)
                check[f"{r}, {c}"] = {"largest difference": float(np.abs(a[ok] - b[ok]).max()), "units": int(ok.sum()), "NaN differ": int((np.isnan(a) != np.isnan(b)).sum())}
    three = so.load("base")[0]
    print("check, the paper's score from these alignments against the cache:", json.dumps(check), flush=True)
    report = {"check against base.three.npz (paper's score)": check, "AUC": {}, "minus": {}, "MaxLogit - paper's score, base": {}}
    for tn, t in TESTS.items():
        T = so.TESTS[t]
        has = lambda run: all(T["corpus"] in S[r] for r in run.split("+"))
        for kind, by_rank in (("scores averaged", False), ("ranks averaged", True)):
            V = {}
            for a, v in ARMS.items():
                if by_rank and "+" not in v[0]:
                    continue
                if not all(has(r) for r in v):
                    continue
                per = [so.stratified(so.averaged([T["pick"](S[p][T["corpus"]])[:, 0] for p in r.split("+")], by_rank), T["err"], T["code"], T["factors"]) for r in v]
                V[a] = so.arm([np.stack([x, x], 1) for x in per])[:, 0]
            if not by_rank:
                V0 = V
            else:
                V = {**{a: x for a, x in V0.items() if "+" not in ARMS[a][0]}, **V}
            report["AUC"].setdefault(tn, {})[kind] = {a: so.q(x) for a, x in V.items()}
            report["minus"].setdefault(tn, {})[kind] = {f"{a} - {b}": so.q(V[a] - V[b]) for a, b in DIFF if a in V and b in V}
        if all(T["corpus"] in x for x in (S["base"], three)):
            ml = so.stratified(T["pick"](S["base"][T["corpus"]])[:, 0], T["err"], T["code"], T["factors"])
            pa = so.stratified(T["pick"](three[T["corpus"]])[:, 0], T["err"], T["code"], T["factors"])
            report["MaxLogit - paper's score, base"][tn] = {"MaxLogit": so.q(ml), "paper's score": so.q(pa), "difference": so.q(ml - pa)}
    m = report["minus"]; new, l2 = m["new learners"]["scores averaged"], m["L2-ARCTIC (24)"]["scores averaged"]
    report["predictions (METHODOLOGY.md §4.67)"] = {
        "1: dictionary - base below zero on both (points), interval below zero on one": new["dictionary - base"][0] < 0 and l2["dictionary - base"][0] < 0 and (new["dictionary - base"][2] < 0 or l2["dictionary - base"][2] < 0),
        "2: base + timit - base positive on both, interval above zero on the new learners": new["base + timit - base"][0] > 0 and l2["base + timit - base"][0] > 0 and new["base + timit - base"][1] > 0,
        "3: base + timit above base + dictionary, British, American controls on the new learners (points)": all(new[f"base + timit - base + {k}"][0] > 0 for k in ("dictionary", "british control", "american control")),
        "4: hand pair above dictionary pair on the new learners, both seeds (points)": all(new.get(f"base + timit hand s{s} - base + timit dictionary s{s}", [np.nan])[0] > 0 for s in (0, 1)),
        "5: the base ranks less well under MaxLogit than under the paper's score on both test sets": all(report["MaxLogit - paper's score, base"][t]["difference"][0] < 0 for t in ("new learners", "L2-ARCTIC (24)")),
        "6: pairs where scores averaged and ranks averaged disagree in sign (new learners, L2-ARCTIC)": [f"{tn}: {k}" for tn in ("new learners", "L2-ARCTIC (24)") for k, v in m[tn]["scores averaged"].items()
                                                                                                    if "+" in k and k in m[tn]["ranks averaged"] and np.sign(v[0]) != np.sign(m[tn]["ranks averaged"][k][0])]}
    (so.results / "maxlogit.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
    print(json.dumps({k: report[k] for k in ("minus", "MaxLogit - paper's score, base", "predictions (METHODOLOGY.md §4.67)")}, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
