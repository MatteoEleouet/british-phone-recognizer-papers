# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Data of three figures that show what the recognizers do where a learner errs, on the Archive's 972 new learners
(paper/results/figure_data.json). From the outputs in precomputed/logits, and the scores second_opinion.py cached.

1. « posteriors »: the four substitutions heard most often on reliable units of one phone (canonical c heard as h).
   Around the frame that the CTC alignment of the reading gives to c, by each recognizer on its own outputs, the
   posteriors of c, of h and of the blank, averaged over every such error, and over every correct production of c.
2. « points »: the same errors and correct productions of c and of h, each the mean log posterior over its aligned frames
   (as in the score), projected on each recognizer's own two principal axes (separate axes: their symbols and confidence
   differ; only the signs are set, the first axis from correct h towards correct c). At most 250 tokens of each kind,
   drawn once. And, on every token, the errors' position on the line from the mean of correct h (0) to that of correct c
   (1), with an interval over speakers.
3. « percentiles »: where each error falls among the correct productions of its phone, for the base and for a partner.
   x = F_p(s), the share of correct productions of phone p whose score is below the error's (ties count half). The
   phone-stratified AUC is the mean of x over errors, each weighted by the number of correct productions of its phone;
   the script checks this against second_opinion.json.

On the GPU: the posteriors and the CTC alignment of every reading (gpu_score.frame_tokens, saa_common.viterbi's), the alignments of
the transcriptions (gpu_bootstrap.align_many), the means, principal axes, bootstrap and percentiles. The tokens drawn and the
bootstrap draws are the same numpy draws as before (seed 0).

Usage (figure_data.sh): RESULTS_DIR=<results> CACHE_DIR=<scores cache> ./run.sh paper/figure_data.py /results /cache
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

results, cache = Path(sys.argv[3]), Path(sys.argv[4]); sys.argv = sys.argv[:3]
from core_eval import SETS, U, data, out, unit_errors_many, unit_w, units, canon, seg_unit  # noqa: E402
from gpu_bootstrap import align_many  # noqa: E402
from gpu_score import frame_tokens, log_post, raw_logits, tokens_of, vocab_and_merger  # noqa: E402
from saa_common import broad, segs  # noqa: E402

DEV = "cuda"
gpu = lambda x: torch.as_tensor(np.asarray(x), device=DEV)
others = json.loads((out / "saa-others" / "speakers.json").read_text(encoding="utf8")); new = sorted(others)
RUNS = {"base": "base", "fine-tuned": "k-neutral-cl11-s0", "TIMIT": "timit-xlsr"}
PARTNERS = {"fine-tuned": "k-neutral-cl11-s0", "American control": "x-xlsr-us3-s0", "TIMIT": "timit-xlsr"}
HALF, TOP, KEEP, FLOOR = 8, 4, 250, -15.0  # frames on each side (20 ms each); pairs shown; tokens of each kind; log floor
single = [k for k in range(len(units)) if seg_unit.count(k) == 1 and SETS["reliable"][k]]
first = {k: seg_unit.index(k) for k in single}

# Per reliable one-segment unit of each learner: the phone heard (None: left out) and whether the unit is an error.
_heard = [segs(others[s]["transcript"]) for s in new]
others_err = unit_errors_many([others[s]["transcript"] for s in new])
H = {s: {k: (h[c2h[first[k]]] if c2h[first[k]] is not None else None, bool(e[k])) for k in single}
     for s, h, c2h, e in zip(new, _heard, align_many(canon, _heard), others_err)}
pairs = Counter((canon[first[k]], h) for s in new for k, (h, e) in H[s].items() if e and h is not None and h != canon[first[k]])
TOPS = [p for p, _ in pairs.most_common(TOP)]
PAIR = dict(TOPS); assert len(PAIR) == TOP, "one canonical phone in two of the pairs"
INTEREST = set(PAIR) | set(PAIR.values())
ENGLISH = sorted({broad(u) for u in canon} | {h for _, h in TOPS})


@torch.no_grad()
def tokens_seen(run, block=48):
    """One recognizer on every learner: for every unit of a phone of interest that gets frames, the posteriors of c, h and blank
    around its aligned frame (3 x 2 HALF + 1, NaN beyond the recording) and its mean log posteriors over its frames on the English
    phones and the blank (floored). Returns ({(speaker, unit): row}, windows, features) with the rows on the GPU."""
    _, _, merge = vocab_and_merger(data, out, run)
    names = merge.names
    toks, flat, owner = tokens_of(units, names)
    unit_of = gpu(owner)
    feat = gpu([0] + [names[p] for p in ENGLISH if p in names])
    wanted = [k for k in single if canon[first[k]] in INTEREST]
    cols = gpu([[names[canon[first[k]]], names[PAIR[canon[first[k]]]], 0] if canon[first[k]] in PAIR else [0, 0, 0] for k in wanted])
    windowed = gpu([canon[first[k]] in PAIR for k in wanted])
    wanted_t = gpu(wanted)
    offsets = torch.arange(-HALF, HALF + 1, device=DEV)
    rows, windows, features = {}, [], []
    for start in range(0, len(new), block):
        chunk = new[start:start + block]
        lps = [merge(log_post(raw_logits(out / "logits" / run / "saa-others" / f"{s}.bin"))) for s in chunk]
        for s, lp, o in zip(chunk, lps, frame_tokens(lps, [flat] * len(lps), block=block)):
            t_of = torch.nonzero(o >= 0).flatten()  # the frames of every token, in time order: units in reading order
            u = unit_of[o[t_of]]
            n = torch.bincount(u, minlength=len(units))
            at = torch.cumsum(n, 0) - n
            mid = t_of[(at + n // 2).clamp(max=max(len(t_of) - 1, 0))]  # fr[len(fr) // 2]
            mean = torch.zeros((len(units), len(feat)), dtype=torch.float64, device=DEV).index_add_(0, u, lp[t_of][:, feat].clamp(min=FLOOR)) / n[:, None]
            have = n[wanted_t] > 0
            times = mid[wanted_t][:, None] + offsets  # wanted x window
            inside = (times >= 0) & (times < len(lp))
            post = torch.exp(lp[times.clamp(0, len(lp) - 1)[:, :, None], cols[:, None, :]]).permute(0, 2, 1)  # wanted x 3 x window
            post = torch.where((inside & windowed[:, None])[:, None, :], post, torch.nan)
            keep = torch.nonzero(have).flatten()
            for i in keep.tolist():
                rows[s, wanted[i]] = len(rows)
            windows.append(post[keep]); features.append(mean[wanted_t[keep]])
    return rows, torch.cat(windows), torch.cat(features)


@torch.no_grad()
def percentiles(s, err, phone):
    """x of every error (NaN elsewhere) and the weight of its phone (its number of correct productions)."""
    S, E = gpu(s), gpu(err)
    _, code = np.unique(phone, return_inverse=True); P = gpu(code)
    x, w = torch.full_like(S, torch.nan), torch.zeros_like(S)
    for p in range(int(code.max()) + 1):
        m = (P == p) & ~torch.isnan(S); good = torch.sort(S[m & ~E]).values; bad = m & E
        if len(good) and bad.any():
            x[bad] = (torch.searchsorted(good, S[bad], side="left") + torch.searchsorted(good, S[bad], side="right")).double() / 2 / torch.full_like(S[bad], len(good))  # an IEEE division (a scalar divisor is a multiplication by its inverse on CUDA)
            w[bad] = len(good)
    return x, w


def average(v, w):
    return float((v * w).sum() / w.sum())


@torch.no_grad()
def main():
    report = {"learners": len(new), "pairs": [{"expected": c, "heard": h, "errors": pairs[c, h]} for c, h in TOPS],
              "rule": f"the {TOP} substitutions heard most often on reliable units of one phone", "half window, frames": HALF}
    R = {name: tokens_seen(run) for name, run in RUNS.items()}
    # 1. Posteriors around the aligned frame.
    report["posteriors"] = {}
    for c, h in TOPS:
        kinds = {"errors": [(s, k) for s in new for k, (hh, e) in H[s].items() if canon[first[k]] == c and e and hh == h],
                 "correct": [(s, k) for s in new for k, (hh, e) in H[s].items() if canon[first[k]] == c and not e]}
        report["posteriors"][f"{c} {h}"] = {
            kind: {"tokens": len(v), "speakers": len({s for s, _ in v}),
                   **{name: torch.nanmean(R[name][1][gpu([R[name][0][x] for x in v if x in R[name][0]])], 0).cpu().numpy().round(5).tolist() for name in RUNS}}
            for kind, v in kinds.items()}
    # 2. Points: each recognizer's own two principal axes (its symbols and its confidence differ), fitted on the tokens
    # drawn; the first oriented from correct h towards correct c, the second so that the errors' mean is positive. And,
    # on every token, where an error lies on the line from the mean of correct h (0) to the mean of correct c (1), with
    # a 95 % interval over 1000 draws of speakers.
    rng = np.random.default_rng(0); report["points"] = {}
    spk = {s: i for i, s in enumerate(new)}; draws = gpu(np.array([np.bincount(rng.integers(0, len(new), len(new)), minlength=len(new)) for _ in range(1000)])).double()
    for c, h in TOPS:
        every = {f"{c} heard {c}": [(s, k) for s in new for k, (hh, e) in H[s].items() if canon[first[k]] == c and not e],
                 f"{h} heard {h}": [(s, k) for s in new for k, (hh, e) in H[s].items() if canon[first[k]] == h and not e],
                 f"{c} heard {h}": [(s, k) for s in new for k, (hh, e) in H[s].items() if canon[first[k]] == c and e and hh == h]}
        every = {n: [x for x in v if all(x in R[name][0] for name in RUNS)] for n, v in every.items()}
        drawn = {n: [v[i] for i in sorted(rng.choice(len(v), min(KEEP, len(v)), replace=False))] for n, v in every.items()}
        entry = report["points"][f"{c} {h}"] = {"tokens": {n: len(v) for n, v in every.items()}}
        for name in RUNS:
            rows, _, feats = R[name]
            F = {n: feats[gpu([rows[x] for x in v])] for n, v in every.items()}
            mc, mh = F[f"{c} heard {c}"].mean(0), F[f"{h} heard {h}"].mean(0); d = mc - mh
            t = (F[f"{c} heard {h}"] - mh) @ d / (d @ d); who = gpu([spk[s] for s, _ in every[f"{c} heard {h}"]])
            b = draws[:, who]; total = b.sum(1)
            boot = ((b @ t)[total > 0] / total[total > 0]).cpu().numpy()
            X = {n: feats[gpu([rows[x] for x in v])] for n, v in drawn.items()}
            both = torch.cat(list(X.values())); mean = both.mean(0)
            _, sv, vt = torch.linalg.svd(both - mean, full_matrices=False)
            P = {n: (x - mean) @ vt[:2].T for n, x in X.items()}
            sign = torch.stack([torch.sign(P[f"{c} heard {c}"][:, 0].mean() - P[f"{h} heard {h}"][:, 0].mean()), torch.sign(P[f"{c} heard {h}"][:, 1].mean())])
            sign[1] = sign[1] if sign[1] != 0 else 1.0
            entry[name] = {"variance explained": (sv[:2] ** 2 / (sv ** 2).sum()).cpu().numpy().round(4).tolist(),
                           "position of the errors, 0 = correct h, 1 = correct c": [round(float(t.mean()), 4)] + np.percentile(boot, [2.5, 97.5]).round(4).tolist(),
                           **{n: (p * sign).cpu().numpy().round(3).tolist() for n, p in P.items()}}
    # 3. Percentiles of the errors among correct productions, base against partner.
    keep = np.tile(SETS["reliable"] & (unit_w >= 0), len(new)); err = others_err.ravel()[keep]; phone = np.tile(U, len(new))[keep]
    score = lambda run: np.load(cache / f"{run}.three.npz")["saa-others"][:, :, 0].ravel()[keep]
    xb, wb = percentiles(score("base"), err, phone)
    auc = json.loads((results / "second_opinion.json").read_text(encoding="utf8"))["AUC"]["others, reliable"]["with blank"]
    ok = ~torch.isnan(xb)
    base_auc = average(xb[ok], wb[ok])
    assert abs(base_auc - auc["base"][0]) < 1e-3, (base_auc, auc["base"][0])
    edges = np.linspace(0, 1, 21); report["percentiles"] = {"edges": edges.round(3).tolist(), "base AUC": round(base_auc, 6)}
    bin_of = lambda v: (torch.searchsorted(gpu(edges), v, side="right") - 1).clamp(0, len(edges) - 2)  # np.histogram2d's bins, the last closed
    ranks = lambda v: torch.argsort(torch.argsort(v, stable=True), stable=True)
    for name, run in PARTNERS.items():
        xp, wp = percentiles(score(run), err, phone); m = ok & ~torch.isnan(xp)
        n = len(edges) - 1
        hist = torch.zeros(n * n, dtype=torch.float64, device=DEV).index_add_(0, bin_of(xb[m]) * n + bin_of(xp[m]), wb[m]).reshape(n, n)
        rb, rp = ranks(xb[m]).double(), ranks(xp[m]).double()
        rb, rp = rb - rb.mean(), rp - rp.mean()
        report["percentiles"][name] = {"histogram (base rows, partner columns), weighted": (hist / hist.sum()).cpu().numpy().round(6).tolist(), "errors": int(m.sum()),
                                       "partner AUC": round(average(xp[m], wp[m]), 6),
                                       "rank correlation over errors": round(float((rb * rp).sum() / torch.sqrt((rb * rb).sum() * (rp * rp).sum())), 4),
                                       "errors in the top fifth of the partner, not of the base": round(average(((xp[m] >= 0.8) & (xb[m] < 0.8)).double(), wb[m]), 4),
                                       "errors in the top fifth of the base, not of the partner": round(average(((xb[m] >= 0.8) & (xp[m] < 0.8)).double(), wb[m]), 4)}
    (results / "figure_data.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k != "points"}, ensure_ascii=False)[:6000])


if __name__ == "__main__":
    main()
