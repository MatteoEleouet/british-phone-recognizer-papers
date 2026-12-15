# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised run (GPU_VERIFY=1) finished unstopped 2026-12-14; scores, alignments and every draw's AUC on CUDA; output identical to the saved JSON (GPU_PORT.md).
"""Round K's evaluation, as written in METHODOLOGY.md §4.23 before its runs (two co-primary corpora, merged scoring).

Per recognizer: (a) phone-stratified AUC of the log posterior ratio on the Speech Accent Archive's French learners
(reliable units, French contrasts, and the reliable units whose phone the French-typical substitutions taught or did
not) and on L2-ARCTIC's 24 learners (consonants); (b) on the Archive, per-phone thresholds at 5 % of the phones of
calibration speakers (OpenSLR 83 speakers no recognizer hears, sentences no training set holds): errors caught,
learners' right units flagged, England natives' right units flagged; (c) errors caught when 5 % of the learners' right
units are flagged (one shift of those thresholds).
Intervals: 95 % from 2000 draws resampling seeds (an arm = its runs, its value their mean), speakers, and words
(Archive) or prompts (L2-ARCTIC) together; every arm sees the same draws. Resampling is by weights, so an AUC is exact
for each draw. Comparisons and slopes against log2(hours) are differences within a draw.

On the GPU: a run's scores (gpu_score.error_scores, equal to saa_common.unit_scores' to rounding) and every measure of every
draw at once (gpu_bootstrap.StrataGPU for the AUCs, batched tensors for the thresholds). The draws themselves are the same numpy
draws as before (seed 0, the same order), so that the published intervals are reproduced exactly; with integer weights every sum is
exact in float64, so an AUC equals the former CPU one bit for bit.

Usage (run.sh): python core_eval.py /data /out [run, to cache its scores only]   Scores are cached in <out>/core/<run>.npz; runs without
outputs are left out. Writes <out>/saa/core.json, rounded to DECIMALS (default 4; paper/score_cached.sh asks for 6).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from gpu_bootstrap import StrataGPU, align_many, grid_factors
from gpu_score import error_scores
from l2a_positions import l2a_positions
from logits_store import has_logits
from saa_common import Strata, broad, paragraph_reading, segs, unit_positions, vocab_of  # noqa: F401 (Strata: for the scripts not yet ported)

DECIMALS = int(os.environ.get("DECIMALS", 4))
data, out = Path(sys.argv[1]), Path(sys.argv[2])
DRAWS, RATE, ENOUGH = 2000, 0.05, 40
HOURS = {"cl1": 1.5, "cl3": 2.82, "cl5": 5.47, "cl11": 10.87, "cl21": 19.64}
TAUGHT = {broad(p) for p in ("θ", "ð", "h", "ɹ", "w", "ŋ", "z", "v", "ɪ", "iː")}
ARMS = {"base": ["base"], "KoelLabs": ["koel"], "KoelLabs + base": ["koel+base"], "L2-ARCTIC only (r11)": ["r11-lpft-l2a-only"]}
for size in HOURS:
    for kind in ("neutral", "synth", "wide"):
        ARMS[f"{kind} {HOURS[size]} h"] = [f"k-{kind}-{size}-s{s}" for s in range(3)]
ARMS |= {"plain 10.87 h": ["k-plain-cl11-s0"], "base at 500 ms": ["base-w500"], "plain 10.87 h at 500 ms": ["k-plain-cl11-s0-w500"],
         "plain 10.87 h, trained and read at 500 ms": ["k-plain-b500-cl11-s0"]}  # the two controls of §4.25
for kind in ("neutral", "synth", "wide"):  # exploratory, added after seed 0 was read
    ARMS[f"KoelLabs + {kind} 10.87 h"] = [f"koel+k-{kind}-cl11-s{s}" for s in range(3)]

HEARD_L2A = {"koel", "r11-lpft-l2a-only"}  # and KoelLabs' fusions: trained on L2-ARCTIC: no score there (METHODOLOGY.md, Deviations)

ARMS["base, 4-bit"] = ["app-base"]  # the file the application ships
ARMS["ASR encoder, wide 25 %"] = [f"l-asr-s{s}" for s in range(3)]  # round L's choice
ARMS["KoelLabs + ASR encoder"] = [f"koel+l-asr-s{s}" for s in range(3)]
ARMS["synth 10.87 h seed 0, fp32"], ARMS["synth 10.87 h seed 0, 4-bit"] = ["k-synth-cl11-s0"], ["app-synth"]  # what shipping costs (export_app.py)

speakers = json.loads((out / "saa" / "speakers.json").read_text(encoding="utf8"))
units, unit_word, canon, seg_unit = paragraph_reading(data)


def native_agreement(speakers, canon):
    """saa_common.native_agreement with the alignments on the GPU (align_many, the same tables, so the same alignments): the share of
    England natives transcribed as the canonical segment, per canonical position."""
    hs = [segs(s["transcript"]) for s in speakers.values() if "england" in s["groups"]]
    agree = np.zeros(len(canon))
    for h, c2h in zip(hs, align_many(canon, hs)):
        agree += np.array([1.0 if j is not None and h[j] == canon[i] else 0.0 for i, j in enumerate(c2h)])
    return agree / max(1, len(hs))


reliable, contrast, unit_errors = unit_positions(speakers, canon, seg_unit, len(units), native_agreement(speakers, canon))
french = sorted(s for s, v in speakers.items() if "french" in v["groups"])
england = sorted(s for s, v in speakers.items() if "england" in v["groups"])
meta = json.loads((out / "l2a" / "utterances.json").read_text(encoding="utf8"))
utt, can = meta["utterances"], meta["canonical"]
positions = l2a_positions(utt, can, meta["american"])
vocab, _ = vocab_of(data, "base")
tok = {i: t for t, i in vocab.items()}
calibration = json.loads((out / "asr" / "calibration.json").read_text(encoding="utf8"))
L2A = [(uid, k, e) for uid in sorted(utt) for k, e in positions[uid]]


def scores(run):
    """Every score of a run, cached: Archive readings (speakers x units), L2-ARCTIC positions, calibration phones."""
    f = out / "core" / f"{run}.npz"
    if f.exists():
        z = np.load(f)
        return run, {k: z[k] for k in z.files}
    parts = [out / "core" / f"{r}.npz" for r in run.split("+")]
    if len(parts) > 1 and all(p.exists() for p in parts):  # a fusion is the mean of its recognizers' scores
        z = [np.load(p) for p in parts]
        return run, {k: np.mean([x[k] for x in z], axis=0) for k in z[0].files}
    if not all(has_logits(out / "logits" / r / "saa" / f"{french[0]}.bin") for r in run.split("+")):
        return run, None
    ar = error_scores(data, out, run, [("saa", s, units) for s in french + england])
    if any(x is None for x in ar):
        return run, None
    l2a_ids = sorted({u for u, _, _ in L2A})
    by = dict(zip(l2a_ids, error_scores(data, out, run, [("l2a", uid, can[utt[uid]["utt"]]) for uid in l2a_ids])))
    if any(v is None for v in by.values()):
        return run, None
    cal = error_scores(data, out, run, [(str(Path(l["wav"]).parent).replace("\\", "/"), l["id"], [tok[i] for i in l["ids"]]) for l in calibration])
    cal = [np.full(len(l["ids"]), np.nan) if r is None else r for l, r in zip(calibration, cal)]
    res = {"saa": np.array(ar), "l2a": np.array([by[u][k] for u, k, _ in L2A]), "cal": np.concatenate(cal)}
    f.parent.mkdir(exist_ok=True); np.savez(f, **res)
    return run, res


U = np.array([broad(u) for u in units]); W = np.array(unit_word)


def unit_errors_many(transcripts):
    """unit_errors (saa_common.unit_positions) of many transcripts at once: the alignments on the GPU (gpu_bootstrap.align_many, the
    same tables as saa_common.align, so the same alignments)."""
    hs = [segs(t) for t in transcripts]
    owner = np.array(seg_unit)
    result = []
    for h, c2h in zip(hs, align_many(canon, hs)):
        wrong = np.array([j is None or h[j] != canon[i] for i, j in enumerate(c2h)])
        result.append(np.array([wrong[owner == k].any() for k in range(len(units))]))
    return np.array(result)


er, en = unit_errors_many([speakers[s]["transcript"] for s in french]), unit_errors_many([speakers[s]["transcript"] for s in england])
SETS = {"reliable": np.isin(np.arange(len(units)), reliable), "contrasts": np.isin(np.arange(len(units)), contrast)}
SETS["taught phones"] = SETS["reliable"] & np.isin(U, list(TAUGHT)); SETS["other phones"] = SETS["reliable"] & ~np.isin(U, list(TAUGHT))
l_spk = np.array([utt[u]["speaker"] for u, _, _ in L2A]); l_utt = np.array([utt[u]["utt"] for u, _, _ in L2A])
l_err = np.array([e for _, _, e in L2A], dtype=bool); l_ph = np.array([broad(can[utt[u]["utt"]][k]) for u, k, _ in L2A])
cal_ph = np.array([broad(tok[i]) for l in calibration for i in l["ids"]])
rng = np.random.default_rng(0)
words = np.unique(W[reliable]); lsp, lut = np.unique(l_spk), np.unique(l_utt)


def counts(n):
    return np.bincount(rng.integers(0, n, n), minlength=n).astype(float)


draws = [(np.ones(len(french)), np.ones(len(england)), np.ones(len(words)), np.ones(len(lsp)), np.ones(len(lut)), None)]
draws += [(counts(len(french)), counts(len(england)), counts(len(words)), counts(len(lsp)), counts(len(lut)), rng.random(3)) for _ in range(DRAWS)]
word_at = {w: i for i, w in enumerate(words)}; unit_w = np.array([word_at.get(w, -1) for w in W])
li, ui = np.searchsorted(lsp, l_spk), np.searchsorted(lut, l_utt)
NAMES = ["AUC reliable", "AUC contrasts", "AUC taught phones", "AUC other phones", "AUC L2-ARCTIC", "errors caught", "learners' right units flagged",
         "natives' units flagged", "errors caught at 5 % of learners' right units"]


def stack(k):
    """Draw k of every draw (0: the estimate, all ones) as one draws x n array."""
    return np.array([d[k] for d in draws])


WF, WE, WW, WL, WU = (stack(k) for k in range(5))
ARCHIVE = grid_factors(WF, WW, unit_w)  # a French learner's sound: its speaker's count times its word's
ARCTIC = [(WL, li), (WU, ui)]


@torch.no_grad()
def measures(run_scores, block=250):
    """Every measure of one run under every draw, on the GPU: draws x measures."""
    f, e = run_scores["saa"][:len(french)], run_scores["saa"][len(french):]
    cal = torch.as_tensor(run_scores["cal"], device="cuda")
    q = lambda v: float(torch.nanquantile(v, 1 - RATE))  # linear interpolation, as np.nanquantile
    limit = {p: q(cal[torch.as_tensor(cal_ph == p, device="cuda")]) if (cal_ph == p).sum() >= ENOUGH else None for p in np.unique(cal_ph)}
    everyone = q(cal)
    lim = np.array([limit.get(p) if limit.get(p) is not None else everyone for p in U])
    res = np.zeros((len(draws), len(NAMES)))
    for k, name in enumerate(("reliable", "contrasts", "taught phones", "other phones")):
        res[:, k] = StrataGPU(np.where(SETS[name], f, np.nan).ravel(), er.ravel(), np.tile(U, len(french))).auc(ARCHIVE)
    res[:, 4] = StrataGPU(run_scores["l2a"], l_err, l_ph).auc(ARCTIC)
    g = lambda x: torch.as_tensor(np.asarray(x), device="cuda")
    df, de = g(f - lim), g(e - lim)
    R = g(SETS["reliable"])[None]
    right = (R & ~g(er) & ~torch.isnan(df)).double(); wrong = (R & g(er)).double(); natives = (R & ~g(en)).double()
    order = torch.sort(torch.where(right > 0, df, torch.inf).ravel(), stable=True).indices[: int(right.sum())]  # np.argsort's, stable
    df_order = df.ravel()[order]
    ww = g(np.concatenate([WW, np.zeros((len(WW), 1))], 1))
    for start in range(0, len(draws), block):
        sl = slice(start, start + block)
        uw = ww[sl][:, g(np.where(unit_w >= 0, unit_w, WW.shape[1]))]  # draws x units
        wt = g(WF[sl])[:, :, None] * uw[:, None, :]
        wn = g(WE[sl])[:, :, None] * uw[:, None, :] * natives
        flagged = (df > 0).double()
        res[sl, 5] = ((wt * wrong * flagged).sum((1, 2)) / (wt * wrong).sum((1, 2))).cpu().numpy()
        res[sl, 6] = ((wt * right * flagged).sum((1, 2)) / (wt * right).sum((1, 2))).cpu().numpy()
        res[sl, 7] = ((wn * (de > 0).double()).sum((1, 2)) / wn.sum((1, 2))).cpu().numpy()
        c = torch.cumsum(wt.reshape(len(wt), -1)[:, order], 1)
        at = torch.searchsorted(c, 0.95 * c[:, -1:]).clamp(max=len(order) - 1)[:, 0]
        cut = df_order[at]
        res[sl, 8] = ((wt * wrong * (df[None] > cut[:, None, None]).double()).sum((1, 2)) / (wt * wrong).sum((1, 2))).cpu().numpy()
    return res


def job(run):
    run, s = scores(run)
    return run, None if s is None else measures(s)


if __name__ == "__main__":
    if sys.argv[3:]:  # cache one run's scores only: its outputs (2.6 GB) can then go
        print(sys.argv[3], "scored" if scores(sys.argv[3])[1] is not None else "outputs missing")
        sys.exit()
    M = {r: m for r, m in map(job, dict.fromkeys(r for v in ARMS.values() for r in v)) if m is not None}
    for r in [r for r in M if r in HEARD_L2A or r.startswith("koel+")]:
        M[r][:, NAMES.index("AUC L2-ARCTIC")] = np.nan
    A = {}
    for arm, runs in ARMS.items():
        have = [r for r in runs if r in M]
        if not have:
            continue
        stack = np.stack([M[r] for r in have])
        pick = np.array([[int(x * len(have)) for x in (d[5][: len(have)] if d[5] is not None else (np.arange(len(have)) + 0.5) / len(have))] for d in draws])
        A[arm] = (np.take_along_axis(stack, pick.T[:, :, None], 0).mean(0), have)
    q = lambda v: [round(float(v[0]), DECIMALS)] + [round(float(x), DECIMALS) for x in np.nanpercentile(v[1:], [2.5, 97.5])]
    log = lambda r: [json.loads(x) for x in (out / "asr" / "runs" / r / "log.jsonl").read_text(encoding="utf8").splitlines()]
    report = {"arms": {}, "comparisons": {}, "slope per doubling of hours": {}}
    for arm, (m, have) in A.items():
        per = [next((x["best_val_per"] for x in log(r) if "best_val_per" in x), None) for r in have if r.startswith("k-") and (out / "asr" / "runs" / r / "log.jsonl").exists()]
        report["arms"][arm] = {"runs": have, **({"British PER, unseen sentences and speakers": per} if per else {}),
                               **{n: q(m[:, i]) for i, n in enumerate(NAMES)},
                               "by seed, AUC contrasts and L2-ARCTIC": [[round(float(M[r][0, 1]), DECIMALS), round(float(M[r][0, 4]), DECIMALS)] for r in have]}
    main = [("neutral 10.87 h", "base"), ("synth 10.87 h", "neutral 10.87 h"), ("wide 10.87 h", "neutral 10.87 h"), ("wide 10.87 h", "synth 10.87 h"),
            ("synth 10.87 h", "base"), ("wide 10.87 h", "base"), ("KoelLabs + base", "base"), ("synth 10.87 h", "KoelLabs + base"), ("wide 10.87 h", "KoelLabs + base"),
            ("KoelLabs", "base"), ("KoelLabs + synth 10.87 h", "base"), ("KoelLabs + synth 10.87 h", "KoelLabs + base"), ("KoelLabs + wide 10.87 h", "base"),
            ("KoelLabs + wide 10.87 h", "KoelLabs + base"), ("synth 10.87 h seed 0, 4-bit", "synth 10.87 h seed 0, fp32"), ("synth 10.87 h seed 0, 4-bit", "base"), ("base, 4-bit", "base"),
             ("plain 10.87 h", "base"), ("neutral 10.87 h", "plain 10.87 h"), ("synth 10.87 h", "plain 10.87 h"), ("base at 500 ms", "base"),
             ("plain 10.87 h, trained and read at 500 ms", "base at 500 ms"), ("plain 10.87 h at 500 ms", "base at 500 ms"),
             ("plain 10.87 h, trained and read at 500 ms", "plain 10.87 h at 500 ms"),
             ("ASR encoder, wide 25 %", "base"), ("ASR encoder, wide 25 %", "synth 10.87 h"), ("ASR encoder, wide 25 %", "KoelLabs + base"), ("KoelLabs + ASR encoder", "KoelLabs + base")]
    main += [(f"synth {h} h", f"neutral {h} h") for h in HOURS.values() if h != 10.87]
    for a, b in main:
        if a in A and b in A:
            report["comparisons"][f"{a} - {b}"] = {n: q(A[a][0][:, i] - A[b][0][:, i]) for i, n in enumerate(NAMES)}
    sizes = [HOURS[s] for s in ("cl1", "cl3", "cl5", "cl11")]; slopes = {}
    for kind in ("neutral", "synth"):
        have = [h for h in sizes if f"{kind} {h} h" in A]
        if len(have) >= 3:
            x = np.log2(have); x = x - x.mean()
            slopes[kind] = np.tensordot(x, np.stack([A[f"{kind} {h} h"][0] for h in have]), 1) / (x ** 2).sum()
            report["slope per doubling of hours"][kind] = {n: q(slopes[kind][:, i]) for i, n in enumerate(NAMES)}
    if len(slopes) == 2:
        report["slope per doubling of hours"]["synth - neutral"] = {n: q((slopes["synth"] - slopes["neutral"])[:, i]) for i, n in enumerate(NAMES)}
    (out / "saa" / "core.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
    show = [0, 1, 4, 5, 6, 7, 8]
    print("| arm | " + " | ".join(NAMES[i] for i in show) + " |\n|" + "---|" * (len(show) + 1))
    for arm, r in report["arms"].items():
        print(f"| {arm} ({len(r['runs'])}) | " + " | ".join(f"{r[NAMES[i]][0]:.3f}" for i in show) + " |")
    for c, r in report["comparisons"].items():
        print(f"{c}: " + "; ".join(f"{NAMES[i]} {r[NAMES[i]][0]:+.3f} [{r[NAMES[i]][1]:+.3f}, {r[NAMES[i]][2]:+.3f}]" for i in (0, 1, 2, 3, 4, 5, 8)))
    for c, r in report["slope per doubling of hours"].items():
        print(f"slope {c}: " + "; ".join(f"{NAMES[i]} {r[NAMES[i]][0]:+.4f} [{r[NAMES[i]][1]:+.4f}, {r[NAMES[i]][2]:+.4f}]" for i in (0, 1, 4, 5, 8)))
