# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: scores (gpu_score, GOP-SF-SD included), alignments (align_many), every draw's AUC (StrataGPU) and errors caught on CUDA.
"""The paper's recognizers, alone and averaged with the base, on every test set, under the three scores (SECOND_OPINION_PLAN.md).

Test sets: the Archive's 972 learners of other first languages (« others »), its 43 French learners, L2-ARCTIC's 18 development
and 6 held-out learners. Scores of a sound, higher = more likely an error: the posterior ratio with blank among the competitors
(fixed before the runs), without it, and GOP-SF-SD (Cao et al.), which needs no alignment. Two recognizers are averaged score by
score, equal weights. Measures: phone-stratified AUC; errors caught when 5 % of the right productions of each phone are flagged;
what is written where a learner errs. 95 % intervals over 2 000 draws of seeds, speakers, and words or prompts together.

On the GPU: the scores of a run read for the first time (gpu_score: the two ratios, GOP-SF-SD and the greedy text, equal to the
former CPU ones to rounding), every draw's AUC (gpu_bootstrap.StrataGPU) and errors caught (one cumulative sum per draw), the ranks,
the alignments of the « written » analysis (gpu_bootstrap.align_many) and its sums over draws. The draws are the same numpy draws as
before (seed 0, the same order), so that the published intervals are reproduced exactly.

Usage (second_opinion.sh): RESULTS_DIR=<results> CACHE_DIR=<cache> ./run.sh paper/second_opinion.py /results /cache
Outputs are read from <out>/logits; per-recognizer scores are cached as <cache>/<run>.three.npz. Writes second_opinion.json.
"""
import json
import sys
from pathlib import Path

results, cache = Path(sys.argv[3]), Path(sys.argv[4]); sys.argv = sys.argv[:3]  # core_eval reads /data /out
import numpy as np  # noqa: E402
import torch  # noqa: E402

from core_eval import L2A, SETS, U, can, data, england, er, french, l_err, l_ph, l_spk, l_utt, out, unit_errors_many, unit_w, utt  # noqa: E402
from gpu_bootstrap import StrataGPU, align_many  # noqa: E402
from gpu_score import gop_sf_sd, log_post, raw_logits, score_fast, tokens_of, vocab_and_merger  # noqa: E402
from logits_store import keys_of  # noqa: E402
from saa_common import CONTRASTS, Strata, paragraph_reading, segs  # noqa: E402,F401 (Strata: for timit_replay_eval.py's CPU check only)

DEV = "cuda"
SCORES = ("with blank", "without blank", "segmentation-free", "ranks averaged")  # the last: the first score, two recognizers averaged by rank
units, unit_word, canon, seg_unit = paragraph_reading(data)
speakers = json.loads((out / "saa" / "speakers.json").read_text(encoding="utf8"))
others = json.loads((out / "saa-others" / "speakers.json").read_text(encoding="utf8")); new = sorted(others)
UTT = sorted(utt); POS = {}
for n, (u, k, _) in enumerate(L2A):
    POS.setdefault(u, []).append((n, k))
HELD_OUT = ["ABA", "ASI", "BWC", "EBVS", "HJK", "HQTV"]
unseen = set(json.loads((out / "l2a" / "unseen.json").read_text(encoding="utf8")))
SEEDS = range(3)
RUNS = ["base", "timit-xlsr", "timit-xlsr2", "huper", "h3-tf", "h2n-tf", "x-xlsr-cl3-s0", "x-xlsr-us3-s0"] + [f"l-asr-s{s}" for s in SEEDS] + [f"k-{k}-cl11-s{s}" for k in ("neutral", "synth") for s in SEEDS]
PUBLIC = ["gbphone", "zipa", "xeus", "powsm"]  # other public recognizers tried as partners: the first score alone, from core_eval.py
PEOPLE = {"saa": french + england, "saa-others": new}


FREE = {"base", "timit-xlsr", "h3-tf", "x-xlsr-cl3-s0", "x-xlsr-us3-s0"} | {f"k-{k}-cl11-s{s}" for k in ("neutral", "synth") for s in SEEDS}  # the 972 readings take long


def where(run, corpus):
    """The outputs of a run on a corpus: under its name, or under sf-<run>; None when they are not on disk."""
    n = {"saa": 57, "l2a": len(UTT), "saa-others": len(new)}[corpus]
    for d in (run, f"sf-{run}"):
        p = out / "logits" / d / corpus
        if len(keys_of(out / "logits" / d, corpus)) >= n:  # packed or in their own files
            return p
    return None


@torch.no_grad()
def scored(run, corpus, folder, ids, block=96):
    """The scores of every recording of a corpus, on the GPU: per recording, units x 3 (higher = more likely an error: the ratio
    with blank, without blank, GOP-SF-SD; NaN without frames, or where GOP-SF-SD is not computed) and, off L2-ARCTIC, the greedy
    output in the recognizer's own symbols (its first name for each output: the aliases added for scoring come after)."""
    vocab, blank, merge = vocab_and_merger(data, out, run)
    symbol = {}
    for t, i in vocab.items():
        symbol.setdefault(i, "" if t.startswith("<") or t in ("|", "[PAD]", "[UNK]", "sil", " ") else t)
    sounds = [i for n, i in merge.names.items() if not n.startswith(("<", "[", "|"))]
    res = []
    for start in range(0, len(ids), block):
        chunk = ids[start:start + block]
        raw = [log_post(raw_logits(folder / f"{u}.bin")) for u in chunk]
        lps = [merge(x) for x in raw]
        readings = [can[utt[u]["utt"]] if corpus == "l2a" else units for u in chunk]
        ratios = score_fast(lps, readings, merge.names, block=block)[0]
        spelled = [tokens_of(r, merge.names) for r in readings]
        free = [i for i, (lp, (_, flat, _)) in enumerate(zip(lps, spelled)) if len(lp) > len(flat) and (corpus != "saa-others" or run in FREE)]
        g = dict(zip(free, gop_sf_sd([lps[i] for i in free], [spelled[i][1] for i in free], sounds, block=block)))
        for i, (toks, flat, owner) in enumerate(spelled):
            third = torch.full((len(toks),), np.nan, dtype=torch.float64, device=DEV)
            if i in g:
                o = torch.tensor(owner, device=DEV)
                third = torch.zeros(len(toks), dtype=torch.float64, device=DEV).index_add_(0, o, g[i]) / torch.bincount(o, minlength=len(toks))
            text = ""
            if corpus != "l2a":
                b = raw[i].argmax(1)
                b = b[(b != torch.cat([b.new_full((1,), -1), b[:-1]])) & (b != blank)].tolist()
                text = "".join(symbol.get(k, "") for k in b)
            res.append((np.c_[ratios[i], -third.cpu().numpy()], text))
    return res


def load(run, pool=None):
    """A run's three scores on each corpus and its greedy outputs on the Archive, cached; `pool` is not used (the scoring runs on
    the GPU), kept for the callers that pass one."""
    if run in PUBLIC:
        z = np.load(out / "core" / f"{run}.npz")
        return {c: np.stack([z[c], np.full_like(z[c], np.nan), np.full_like(z[c], np.nan)], -1) for c in ("saa", "l2a")}, {}
    f, t = cache / f"{run}.three.npz", cache / f"{run}.three.json"
    res = dict(np.load(f)) if f.exists() else {}; text = json.loads(t.read_text(encoding="utf8")) if t.exists() else {}
    kept = [out / "core" / f"{run}.npz", cache / f"{run}.blank.npz", out / "core" / f"sf-{run}.npz", cache / f"{run}.decoded.json"]
    if all(p.exists() for p in kept):  # the main experiment: scored before its outputs were deleted (core_eval.py, scoring_checks.py, sf_score.py)
        ratio, blank, free = map(np.load, kept[:3])
        res |= {c: np.stack([ratio[c], -blank[c][..., 1], free[c]], -1) for c in ("saa", "l2a")}; text |= json.loads(kept[3].read_text(encoding="utf8"))
    for corpus in ("saa", "l2a", "saa-others"):
        if corpus in res or (folder := where(run, corpus)) is None:
            continue
        ids = UTT if corpus == "l2a" else PEOPLE[corpus]
        r = scored(run, corpus, folder, ids)
        if corpus == "l2a":
            res[corpus] = np.full((len(L2A), 3), np.nan)
            for u, (s, _) in zip(ids, r):
                for n, k in POS.get(u, []):
                    res[corpus][n] = s[k]
        else:
            res[corpus] = np.array([s for s, _ in r]); text |= {u: w for u, (_, w) in zip(ids, r)}
        np.savez(f, **res); t.write_text(json.dumps(text, ensure_ascii=False), encoding="utf8"); print(run, corpus, "scored", flush=True)
    return res, text


# ---- Test sets: score array of a run -> flat vector, errors, phones, and the weights of each draw ---------------------------------
rng = np.random.default_rng(0); DRAWS = 2000
count = lambda n: np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
seed_draws = [None] + [rng.integers(0, 3, 3) for _ in range(DRAWS)]
er_new = unit_errors_many([others[s]["transcript"] for s in new]); nw = int(unit_w.max()) + 1
romance = np.array([others[s]["group"] == "romance" for s in new])


def archive(corpus, rows, errors, mask, n):
    d = [(np.ones(n), np.ones(nw))] + [(count(n), count(nw)) for _ in range(DRAWS)]
    keep = np.tile(mask & (unit_w >= 0), n); spk = np.repeat(np.arange(n), len(U))[keep]; w = np.tile(np.maximum(unit_w, 0), n)[keep]
    return {"corpus": corpus, "pick": lambda s: s[rows].reshape(-1, 3)[keep], "err": errors.ravel()[keep], "phone": np.tile(U, n)[keep],
            "weight": lambda j: d[j][0][spk] * d[j][1][w], "speakers": n,
            "factors": [(np.array([a for a, _ in d]), spk), (np.array([b for _, b in d]), w)]}  # gpu_bootstrap's form of « weight »


def arctic(mask):
    (su, si), (tu, ti) = (np.unique(x[mask], return_inverse=True) for x in (l_spk, l_utt))
    d = [(np.ones(len(su)), np.ones(len(tu)))] + [(count(len(su)), count(len(tu))) for _ in range(DRAWS)]
    return {"corpus": "l2a", "pick": lambda s: s[mask], "err": l_err[mask], "phone": l_ph[mask], "weight": lambda j: d[j][0][si] * d[j][1][ti], "speakers": len(su),
            "factors": [(np.array([a for a, _ in d]), si), (np.array([b for _, b in d]), ti)]}


held = np.isin(l_spk, HELD_OUT); fresh = np.isin(l_utt, sorted(unseen))
TESTS = {"others, reliable": archive("saa-others", slice(None), er_new, SETS["reliable"], len(new)),
         "others, contrasts": archive("saa-others", slice(None), er_new, SETS["contrasts"], len(new)),
         "Romance, reliable": archive("saa-others", romance, er_new[romance], SETS["reliable"], int(romance.sum())),
         "French, reliable": archive("saa", slice(0, len(french)), er, SETS["reliable"], len(french)),
         "French, contrasts": archive("saa", slice(0, len(french)), er, SETS["contrasts"], len(french)),
         "L2-ARCTIC, all": arctic(np.ones(len(L2A), bool)), "L2-ARCTIC, development": arctic(~held), "L2-ARCTIC, held out": arctic(held),
         "L2-ARCTIC, held out, new sentences": arctic(held & fresh)}
for _T in TESTS.values():  # the phones as integers in their sorted order: the same strata in the same order, without string work
    _T["code"] = np.unique(_T["phone"], return_inverse=True)[1]
one = lambda k: [f"k-{k}-cl11-s{s}" for s in SEEDS]
ARMS = {"base": ["base"], "neutral": one("neutral"), "synth": one("synth"), "timit": ["timit-xlsr"], "timit2": ["timit-xlsr2"], "huper": ["huper"], "head": ["h3-tf"], "head, natives": ["h2n-tf"],
        "xlsr dictionary": ["x-xlsr-cl3-s0"], "xlsr american dictionary": ["x-xlsr-us3-s0"], "asr": [f"l-asr-s{s}" for s in SEEDS], **{r: [r] for r in PUBLIC}}
ARMS |= {f"base + {k}": [f"base+{r}" for r in v] for k, v in list(ARMS.items()) if k != "base"}
ARMS["two dictionary"] = ["k-neutral-cl11-s0+k-neutral-cl11-s1"]  # two runs of one recipe: what averaging alone brings
DIFF = [(a, "base") for a in ARMS if a != "base"] + [("synth", "neutral"), ("base + timit", "base + neutral"), ("base + head", "base + neutral"), ("base + timit", "base + synth"),
                                                     ("base + head", "base + timit"), ("two dictionary", "neutral"), ("timit", "xlsr dictionary"),
                                                     ("base + timit", "base + xlsr dictionary"), ("base + head", "base + xlsr dictionary"), ("timit", "xlsr american dictionary"),
                                                     ("base + timit", "base + xlsr american dictionary"), ("base + head", "base + xlsr american dictionary"),
                                                     ("base + xlsr american dictionary", "base + xlsr dictionary"), ("base + timit", "base + asr"), ("base + synth", "base + neutral")]


RATES = [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3]
gpu = lambda x: torch.as_tensor(np.asarray(x), device=DEV)


def ranks(v):
    """scipy.stats.rankdata(v) on the GPU: average ranks of ties; NaN everywhere when v holds a NaN (scipy's « propagate »)."""
    if torch.isnan(v).any():
        return torch.full_like(v, torch.nan)
    sv, order = torch.sort(v, stable=True)
    new_value = torch.ones(len(v), dtype=torch.bool, device=DEV); new_value[1:] = sv[1:] != sv[:-1]
    group = torch.cumsum(new_value, 0) - 1
    starts = torch.nonzero(new_value).flatten()
    ends = torch.cat([starts[1:], starts.new_full((1,), len(v))])
    r = torch.empty_like(v)
    r[order] = (starts[group] + ends[group] + 1).double() / 2
    return r


@torch.no_grad()
def averaged(parts, by_rank=False):
    """The mean of the recognizers' scores (or of their ranks), as numpy's mean over the first axis."""
    x = [gpu(p) for p in parts]
    if by_rank:
        x = [ranks(p) for p in x]
    return (sum(x[1:], x[0]) / torch.full_like(x[0], len(x))).cpu().numpy()  # an IEEE division, as numpy


@torch.no_grad()
def caught(s, e, ph, factors, rate=0.05, block=100):
    """Errors caught when `rate` of the right productions of each phone are flagged (limits ideal within each phone), for every draw
    of `factors` (gpu_bootstrap's: the product of the counts weighs a sound). Per draw and phone, the right productions in the
    order of their score (stable), the limit is the first whose cumulative weight reaches (1 - rate) of the phone's; the errors above
    it are caught. Integer weights: every sum is exact, so equal to the former loop over phones bit for bit."""
    ok = ~np.isnan(s)
    _, code = np.unique(ph, return_inverse=True)
    S, P, nP = gpu(s), gpu(code), int(code.max()) + 1
    good = torch.nonzero(gpu(ok & ~e)).flatten()
    good = good[torch.sort(S[good], stable=True).indices]
    good = good[torch.sort(P[good], stable=True).indices]  # by phone, then score, then index: np.argsort(kind="stable") in each phone
    gp = P[good]
    size = torch.bincount(gp, minlength=nP)
    first = torch.cumsum(size, 0) - size
    bad = torch.nonzero(gpu(ok & e)).flatten(); bp = P[bad]
    counts, units_of = [gpu(c) for c, _ in factors], [gpu(u) for _, u in factors]
    result = []
    for start in range(0, counts[0].shape[0], block):
        w = torch.ones((min(block, counts[0].shape[0] - start), len(s)), dtype=torch.float64, device=DEV)
        for c, u in zip(counts, units_of):
            w = w * c[start:start + block][:, u]
        wg, wb = w[:, good], w[:, bad]
        zero = torch.zeros((len(w), nP), dtype=torch.float64, device=DEV)
        total = zero.index_add(1, gp, wg)
        c = torch.cumsum(wg, 1)
        c = c - (torch.cumsum(total, 1) - total)[:, gp]  # cumulative weight within the phone
        at = zero.index_add(1, gp, (c < ((1 - rate) * total)[:, gp]).double()).long()  # np.searchsorted, side left
        pos = (first[None] + torch.minimum(size[None] - 1, at)).clamp(0, max(len(good) - 1, 0))
        cut = S[good[pos]] if len(good) else torch.zeros_like(total)
        valid = ((total != 0) & (zero.index_add(1, bp, wb) != 0)).double()[:, bp]
        num = (wb * (S[bad][None] > cut[:, bp]).double() * valid).sum(1); den = (wb * valid).sum(1)
        result.append(torch.where(den != 0, num / den, torch.full_like(num, torch.nan)))
    return torch.cat(result).cpu().numpy()


def stratified(s, err, phone, factors):
    """StrataGPU's AUC of every draw; NaN when no phone has both an error and a right production scored (saa_common.Strata's)."""
    ok = ~np.isnan(s)
    if not set(phone[ok & err]) & set(phone[ok & ~err]):
        return np.full(len(factors[0][0]), np.nan)
    return StrataGPU(s, err, phone).auc(factors)


def series(x):
    """Every draw of one run on one test under one score: AUC, and errors caught (main score and whole-set tests only)."""
    test, i, run = x; T = TESTS[test]
    s = averaged([T["pick"](S[r][T["corpus"]])[:, i % 3] for r in run.split("+")], i == 3)
    a = np.full((DRAWS + 1, 2), np.nan)
    a[:, 0] = stratified(s, T["err"], T["code"], T["factors"])
    if i == 0 and test in ("others, reliable", "French, reliable", "L2-ARCTIC, all"):
        a[:501, 1] = caught(s, T["err"], T["code"], [(c[:501], u) for c, u in T["factors"]])
    return a


q = lambda v: [round(float(v[0]), 6)] + [round(float(x), 6) for x in np.nanpercentile(v[1:], [2.5, 97.5])]


def curve(x):
    """Errors caught by one run on the 972 learners, for every share of right productions flagged."""
    T = TESTS["others, reliable"]; s = averaged([T["pick"](S[r][T["corpus"]])[:, 0] for r in x.split("+")])
    ones = [(np.ones((1, 1)), np.zeros(len(s), dtype=int))]
    return [float(caught(s, T["err"], T["code"], ones, r)[0]) for r in RATES]


def arm(values):
    v = np.stack(values)
    return v[0] if len(v) == 1 else np.array([v[:, 0].mean(0)] + [v[seed_draws[j], j].mean(0) for j in range(1, v.shape[1])])


# ---- What is written where a learner errs ----------------------------------------------------------------------------------------------
_natives = [segs(speakers[s]["transcript"]) for s in sorted(s for s, v in speakers.items() if "england" in v["groups"])]
agree = np.sum([[1.0 if j is not None and h[j] == canon[i] else 0.0 for i, j in enumerate(c2h)] for h, c2h in zip(_natives, align_many(canon, _natives))], 0) / max(1, len(_natives))  # saa_common.native_agreement, aligned on the GPU
seg_w = np.array([unit_w[k] for k in seg_unit])
PLACES = {"reliable": [i for i in range(len(canon)) if agree[i] >= 0.7], "contrasts": [i for i in range(len(canon)) if agree[i] >= 0.7 and canon[i] in CONTRASTS]}


def written_many(transcripts, texts, at_heard=None):
    """written_one for every learner, the alignments on the GPU (gpu_bootstrap.align_many: saa_common.align's tables): people x
    (wrong, wrong and the dictionary phone written, wrong and the phone heard written) x places."""
    heard, read = [segs(x) for x in transcripts], [segs(x) for x in texts]
    at_heard = align_many(canon, heard) if at_heard is None else at_heard
    rows = []
    for h, hs, r, rs in zip(at_heard, heard, align_many(canon, read), read):
        wrong = np.array([h[i] is None or hs[h[i]] != canon[i] for i in range(len(canon))])
        expected = np.array([r[i] is not None and rs[r[i]] == canon[i] for i in range(len(canon))])
        true = np.array([(h[i] is None and r[i] is None) or (h[i] is not None and r[i] is not None and hs[h[i]] == rs[r[i]]) for i in range(len(canon))])
        rows.append(np.stack([wrong, wrong & expected, wrong & true]))
    return np.array(rows)


def written_one(x):
    """(transcript, greedy output) of one learner -> 3 x places (written_many's)."""
    return written_many([x[0]], [x[1]])[0]


@torch.no_grad()
def written_shares(X, d, places):
    """Per draw, the share of a learner error's places where the recognizer writes the dictionary phone, and the phone heard:
    X people x 3 x places (written_many's), d the draws [(people counts, word counts)]; sums of integers, exact."""
    people = gpu(np.stack([a for a, _ in d]))
    wc = torch.cat([gpu(np.stack([b for _, b in d])), torch.zeros((len(d), 1), dtype=torch.float64, device=DEV)], 1)
    z = wc[:, gpu(np.where(seg_w[places] >= 0, seg_w[places], wc.shape[1] - 1))]  # a place outside the resampled words weighs 0
    Y = gpu(X[:, :, places].astype(float))
    T = ((people @ Y.reshape(len(Y), -1)).reshape(len(d), 3, len(places)) * z[:, None]).sum(-1)
    return (T[:, 1:] / T[:, :1]).cpu().numpy()


def main():
    global S
    S, texts = {}, {}
    for r in RUNS + PUBLIC:
        S[r], texts[r] = load(r)
    check = gpu(np.load(out / "saa-others" / "scores" / "base.npy"))  # others_eval.py's own scores of the base
    gap = (gpu(S["base"]["saa-others"][:, :, 0]) - check).abs()
    print("largest difference from others_eval.py:", float(gap[~gap.isnan()].max()), flush=True)
    has = lambda run, test: all(TESTS[test]["corpus"] in S[r] for r in run.split("+"))
    jobs = [(t, i, r) for t in TESTS for i in range(4) for r in dict.fromkeys(x for v in ARMS.values() for x in v)
            if has(r, t) and (i < 3 or r == "base" or "+" in r) and (i in (0, 3) or not set(r.split("+")) & set(PUBLIC))]
    V = {j: series(j) for j in jobs}
    report = {"tests": {t: {"speakers": T["speakers"], "sounds": int(len(T["err"])), "errors": int(T["err"].sum())} for t, T in TESTS.items()}, "AUC": {}, "minus": {}, "caught": {}, "caught, minus": {}}
    report["tests"]["others, reliable"]["languages"] = len({o["l1"] for o in others.values()})
    for t in TESTS:
        for i, name in enumerate(SCORES):
            A = {a: arm([V[t, i, r] for r in v]) for a, v in ARMS.items() if all((t, i, r) in V for r in v)}
            for a, v in A.items():
                report["AUC"].setdefault(t, {}).setdefault(name, {})[a] = q(v[:, 0])
            for a, b in DIFF:
                if a in A and b in A:
                    report["minus"].setdefault(t, {}).setdefault(name, {})[f"{a} - {b}"] = q(A[a][:, 0] - A[b][:, 0])
            if i == 0 and not np.isnan(A["base"][0, 1]):
                report["caught"][t] = {a: q(v[:501, 1]) for a, v in A.items()}
                report["caught, minus"][t] = {f"{a} - {b}": q(A[a][:501, 1] - A[b][:501, 1]) for a, b in DIFF if a in A and b in A}
    shown = {a: [r for r in ARMS[a] if has(r, "others, reliable")] for a in ("base", "neutral", "synth", "base + neutral", "base + xlsr dictionary", "base + xlsr american dictionary", "base + timit", "base + head")}
    report["curve"] = {"right productions flagged": RATES, **{a: np.mean([curve(r) for r in v], 0).round(5).tolist() for a, v in shown.items() if v}}
    report["written"] = {}
    for corpus, ids, truth in (("others", new, others), ("French", french, speakers)):
        d = [(np.ones(len(ids)), np.ones(nw))] + [(count(len(ids)), count(nw)) for _ in range(DRAWS)]
        at_heard = align_many(canon, [segs(truth[s]["transcript"]) for s in ids])
        W1 = {}
        for a, v in ARMS.items():
            if "+" in v[0] or any(ids[0] not in texts[r] for r in v):  # a mean of scores writes nothing
                continue
            per = []
            for r in v:
                X = written_many([truth[s]["transcript"] for s in ids], [texts[r][s] for s in ids], at_heard)  # people x 3 x places
                for m, places in PLACES.items():
                    per.append((m, written_shares(X, d, places)))
            for m in PLACES:
                W1[a, m] = arm([p for n, p in per if n == m])
        for (a, m), v in W1.items():
            report["written"].setdefault(f"{corpus}, {m}", {})[a] = {k: {"value": q(v[:, i]), "minus base": q(v[:, i] - W1["base", m][:, i]), "minus neutral": q(v[:, i] - W1["neutral", m][:, i])} for i, k in enumerate(("expected", "heard"))}
    (results / "second_opinion.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
    for k in ("minus", "caught, minus"):
        for t, x in report[k].items():
            print("==", k, t, json.dumps(x, ensure_ascii=False), flush=True)
    print(json.dumps(report["written"], ensure_ascii=False))


if __name__ == "__main__":
    main()
