# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: scores (gpu_score.score_fast, frame_tokens) and every draw's AUC (StrataGPU) on CUDA.
"""Two checks of the error score, from raw outputs on disk.

1. Blank. The score compares a unit with the best other symbol, blank included. Here also with blank left out of the
   competitors, on both test corpora, and the number of frames a token gets from the alignment.
2. Notation. Which merged spellings change the base recognizer's AUC on the Archive's French contrasts: every contrast phone
   scored with the recognizer's own symbols, with all spellings merged, and with the spellings of one phone merged at a
   time (« only r », …); and the table of the symbols merged under each phone of the British reading.

On the GPU: the scores (gpu_score.score_fast, the two ratios, equal to the former CPU ones to rounding; gpu_score.frame_tokens for the
frames of each token) and every draw's AUC (gpu_bootstrap.StrataGPU over core_eval.py's draws, the same numpy draws as before, so
that the intervals are reproduced exactly).

Usage (extra.sh): RESULTS_DIR=<results> CACHE_DIR=<cache> ./run.sh paper/scoring_checks.py /results /cache [only] [run …]
Per-run parts are cached as <run>.blank.npz; writes scoring_checks.json from every cached part (« only » before the runs: caches
them, no report). Runs without outputs are skipped; part_b.sh caches those of the main experiment, whose outputs are deleted.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

results, cache, runs = Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5:]; sys.argv = sys.argv[:3]
from core_eval import ARCHIVE, ARCTIC, L2A, SETS, U, broad, can, data, draws, er, french, england, l_err, l_ph, out, utt  # noqa: E402
from gpu_bootstrap import StrataGPU  # noqa: E402
from gpu_score import frame_tokens, log_post, raw_logits, score_fast as gpu_scores, tokens_of, vocab_and_merger  # noqa: E402
from logits_store import keys_of  # noqa: E402
from rescore import EARLIER  # noqa: E402
from saa_common import paragraph_reading, spell, vocab_of  # noqa: E402

DEV = "cuda"
units = paragraph_reading(data)[0]
UTT = sorted(utt); POS = {}
for n, (u, k, _) in enumerate(L2A):
    POS.setdefault(u, []).append((n, k))


@torch.no_grad()
def score(lps, readings, names, block=128):
    """Per recording, units x 3: the ratio against the best other symbol, the same without blank, frames per token (NaN without
    frames). lps: merged log posteriors on the GPU."""
    res = []
    for start in range(0, len(lps), block):
        lp, rd = lps[start:start + block], readings[start:start + block]
        ratios = gpu_scores(lp, rd, names, block=block)[0]
        spelled = [tokens_of(r, names) for r in rd]
        for a, owner_of_frame, (toks, flat, owner) in zip(ratios, frame_tokens(lp, [f for _, f, _ in spelled], block=block), spelled):
            n = torch.bincount(owner_of_frame[owner_of_frame >= 0], minlength=len(flat)).double()  # frames of each token
            unit = torch.tensor(owner, device=DEV); has = (n > 0).double()
            frames = torch.zeros(len(toks), dtype=torch.float64, device=DEV).index_add_(0, unit, n) / torch.zeros(len(toks), dtype=torch.float64, device=DEV).index_add_(0, unit, has)
            res.append(np.c_[-a, frames.cpu().numpy()])
    return res


def scores_of(run, corpus, ids):
    vocab, blank, merge = vocab_and_merger(data, out, run)
    lps = [merge(log_post(raw_logits(out / "logits" / run / corpus / f"{uid}.bin"))) for uid in ids]
    return score(lps, [units if corpus == "saa" else can[utt[uid]["utt"]] for uid in ids], merge.names)


q = lambda v: [round(float(v[0]), 6)] + [round(float(x), 6) for x in np.nanpercentile(v[1:], [2.5, 97.5])]
TILE = np.tile(U, len(french))
ONE = [(np.ones((1, 1)), np.zeros(len(TILE), dtype=int))]  # every sound weighs one


def aucs(saa, l2a):
    res = {} if saa is None else {m: StrataGPU(np.where(SETS[m], -saa, np.nan).ravel(), er.ravel(), TILE).auc(ARCHIVE) for m in ("reliable", "contrasts")}
    if l2a is not None:
        res["L2-ARCTIC"] = StrataGPU(-l2a, l_err, l_ph).auc(ARCTIC)
    return res


def nanmean(x):
    x = torch.as_tensor(x, device=DEV)
    return round(float(torch.nanmean(x)), 4)


if __name__ == "__main__":
    alone = runs[:1] == ["only"]; runs = runs[alone:]
    for run in runs:
        f = cache / f"{run.removeprefix('sf-')}.blank.npz"
        if f.exists() or not keys_of(out / "logits" / run, "l2a") and not keys_of(out / "logits" / run, "saa"):
            continue
        # A recognizer trained before the filter has no valid Archive score (rescore.py).
        res = {} if run in EARLIER else {"saa": np.array(scores_of(run, "saa", french + england))}
        if keys_of(out / "logits" / run, "l2a") and run not in ("koel", "r11-lpft-l2a-only", "r12-lpft-human"):
            flat = np.full((len(L2A), 3), np.nan)
            for u, r in zip(UTT, scores_of(run, "l2a", UTT)):
                for n, k in POS.get(u, []):
                    flat[n] = r[k]
            res["l2a"] = flat
        np.savez(f, **res); print(run, {k: v.shape for k, v in res.items()}, flush=True)
    if alone:
        sys.exit()
    report = {"blank": {}}
    V = {}
    for f in sorted(cache.glob("*.blank.npz")):
        run, z = f.name.removesuffix(".blank.npz"), np.load(f)
        V[run] = {n: aucs(z["saa"][: len(french), :, i] if "saa" in z.files else None, z["l2a"][:, i] if "l2a" in z.files else None) for i, n in enumerate(("with blank", "without blank"))}
        report["blank"][run] = {"AUC": {n: {m: q(v) for m, v in x.items()} for n, x in V[run].items()},
                                "without minus with": {m: q(V[run]["without blank"][m] - v) for m, v in V[run]["with blank"].items()},
                                "frames per token": {**({"Archive, learners": nanmean(z["saa"][: len(french), :, 2]), "Archive, natives": nanmean(z["saa"][len(french):, :, 2])} if "saa" in z.files else {}),
                                                     **({"L2-ARCTIC": nanmean(z["l2a"][:, 2])} if "l2a" in z.files else {})},
                                "units without frames": sum(int(torch.isnan(torch.as_tensor(z[c][..., 0], device=DEV)).sum()) for c in ("saa", "l2a") if c in z.files)}
    # Recipes with several seeds: the mean over seeds, the seeds resampled in every draw but the first.
    for name, rs in {"f1-lpft x3": ["f1-lpft", "f1-lpft-s1", "f1-lpft-s2"], "d1-lpft-synth x2": ["d1-lpft-synth", "d1-lpft-synth-s1"], **{f"{k} x3": [f"k-{k}-cl11-s{i}" for i in range(3)] for k in ("neutral", "synth", "wide")}, "asr x3": [f"l-asr-s{i}" for i in range(3)]}.items():
        if all(r in V for r in rs):
            n = len(rs); pick = [np.arange(n) if d[5] is None else np.minimum((d[5][:n] * n).astype(int), n - 1) for d in draws]
            V[name] = {w: {m: np.array([np.mean([V[rs[i]][w][m][j] for i in p]) for j, p in enumerate(pick)]) for m in V[rs[0]][w]} for w in ("with blank", "without blank")}
    PAIRS = [("f1-lpft x3", "base"), ("f1-head", "base"), ("d1-lpft-synth x2", "f1-lpft x3"), ("d1-lpft-synth x2", "base"), ("w2vbert-probe", "base"), ("gbphone", "base"), ("zipa", "base"), ("xeus", "base"), ("powsm", "base"),
             ("neutral x3", "base"), ("synth x3", "neutral x3"), ("synth x3", "base"), ("wide x3", "neutral x3"), ("wide x3", "synth x3"), ("wide x3", "base"), ("k-wide-cl11-s0", "base"), ("k-wide-cl11-s0", "k-synth-cl11-s0"), ("app-synth", "base"), ("l-asr-s0", "base"), ("koel", "base"), ("k-neutral-cl11-s0", "base"), ("k-synth-cl11-s0", "k-neutral-cl11-s0"), ("k-synth-cl11-s0", "base"), ("k-wide-cl11-s0", "k-neutral-cl11-s0"),
             ("asr x3", "base"), ("k-head-cl11-s0", "base"), ("k-neutral-cl11-s0", "k-head-cl11-s0"), ("k-plain-cl11-s0", "base"), ("k-neutral-cl11-s0", "k-plain-cl11-s0"),
             ("k-plain-b500-cl11-s0", "base-w500"), ("k-plain-cl11-s0-w500", "base-w500"), ("base-w500", "base")]
    report["blank, differences"] = {f"{a} - {b}": {n: {m: q(V[a][n][m] - V[b][n][m]) for m in V[a][n] if m in V[b][n]} for n in ("with blank", "without blank")} for a, b in PAIRS if a in V and b in V}
    print(json.dumps(report["blank, differences"]), flush=True)

    # ---- Notation -------------------------------------------------------------------------------------------------------------
    vocab, blank = vocab_of(data, "base")
    own = {t: i for t, i in vocab.items() if i != blank}
    symbol = {i: t for t, i in own.items()}  # the first symbol of an id, as next(t for t, i in own.items() if i == y)
    for t, i in reversed(list(own.items())):
        symbol[i] = t
    group = {}
    for t, i in own.items():
        group.setdefault(t if t.startswith(("<", "[", "|")) else broad(t), []).append(t)
    CON = "θ ð h ɹ z v ŋ w".split()
    with torch.no_grad():
        lps = [log_post(raw_logits(out / "logits" / "base" / "saa" / f"{s}.bin")) for s in french]

    @torch.no_grad()
    def rescored(keys):
        """The base recognizer's Archive scores when only the spellings of `keys` are merged (None: all), on the GPU: the ratio
        against the best other symbol, blank included; 0 for a unit without frames."""
        names = {}
        for t, i in own.items():
            b = t if t.startswith(("<", "[", "|")) else broad(t)
            names.setdefault(b if keys is None or b in keys else "own " + t, []).append(i)
        table = {k: j + 1 for j, k in enumerate(names)}; cols = [[blank]] + list(names.values())
        reading = {}
        for u in units:
            if keys is None or broad(u) in keys:
                reading[u] = [table[k] for k in [broad(u)] if k in table] or [table[broad(symbol[y])] for y in spell(u, vocab)]
            else:
                reading[u] = [table["own " + symbol[y]] if "own " + symbol[y] in table else table[broad(symbol[y])] for y in spell(u, vocab)]
        V_ = max(vocab.values()) + 1; width = max(len(c) for c in cols)
        index = torch.tensor([c + [V_] * (width - len(c)) for c in cols], device=DEV)  # column V_: -inf
        merged = [torch.logsumexp(torch.cat([lp, torch.full_like(lp[:, :1], -torch.inf)], 1)[:, index], -1) for lp in lps]
        s = gpu_scores(merged, [units] * len(merged), {}, spell_unit=lambda u, _: reading[u])[0]
        return np.nan_to_num(-np.array([x[:, 0] for x in s]), nan=0.0)

    def by_phone(s):
        auc = lambda m: round(float(StrataGPU(np.where(m, -s, np.nan).ravel(), er.ravel(), TILE).auc(ONE)[0]), 6)
        return {"all contrasts": auc(SETS["contrasts"]), "all reliable": auc(SETS["reliable"])} | \
            {p: auc(SETS["contrasts"] & (U == broad(p))) for p in CON if er[:, SETS["contrasts"] & (U == broad(p))].any()}

    report["notation"] = {"own symbols": by_phone(rescored(set())), "all merged": by_phone(rescored(None)), **{f"only {p}": by_phone(rescored({p})) for p in CON + ["a", "t", "d", "s", "f", "n"]}}
    for k, v in report["notation"].items():
        print(k, v, flush=True)
    used = {broad(u) for u in units} | {broad(u) for r in can.values() for u in r}
    report["merged symbols"] = {k: sorted(v) for k, v in group.items() if k in used}
    report["vocabulary"] = {"symbols": len(own), "after merging": len(group)}
    (results / "scoring_checks.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
