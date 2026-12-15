# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: every draw's AUC (StrataGPU), edit distances, alignments, weighted shares and ROC curves on CUDA; reproduces extra.json bit for bit.
"""Everything the paper reports beyond core_eval.py, from cached scores (core/*.npz, and rescore.py's cache) and the Archive
decodings. One notation (merged spellings), one bootstrap (core_eval.py's 2000 draws: seeds, speakers and words or prompts
together), differences paired within a draw.

Sections of extra.json:
- l2arctic: every recognizer scored on the 24 L2-ARCTIC learners that none of them heard;
- held_out: the six learners kept out of the runs trained on the other 18, positions judged by those 18 only;
- archive: every recognizer not trained on the Archive's paragraph (learners and words resampled);
- by_first_language, by_phone, by_contrast: the main comparisons broken down (exploratory);
- by_seed: each seed of the main recognizers;
- decoded: PER against the human transcriptions and « expected phone written », on the Archive;
- pairs: mean score of two recognizers, every pair of the clean ones; choice: pair chosen on half of the learners;
- examples: one learner error per French contrast, chosen by rule;
- one_seed: controls and sizes, trained once, against seed 0 of the other recognizers; spread: the three seeds at 10.9 h;
- taught: L2-ARCTIC phones the French-typical substitutions replace, and the others; where the AUC of KoelLabs + base is higher.

On the GPU: every draw's AUC (gpu_bootstrap.StrataGPU over core_eval.py's draws, and the same numpy draws as before for the held-out
learners and the choice of a pair, so that the intervals are reproduced exactly), the means of two recognizers, the edit distances
(gpu_score.edit_distances), the alignments (gpu_bootstrap.align_many, and the display alignment « near » by the same recursion), the
weighted shares and PER of every draw and the ROC curves.

Usage (extra.sh): RESULTS_DIR=<results> CACHE_DIR=<cache> ./run.sh paper/extra_eval.py /cache /results
"""
import functools
import json
import sys
from pathlib import Path

import numpy as np
import torch

cache, results = Path(sys.argv[3]), Path(sys.argv[4]); sys.argv = sys.argv[:3]
from core_eval import (ARCHIVE, ARCTIC, DRAWS, HOURS, L2A, SETS, TAUGHT, U, W, WE, WF, WW, broad, can, draws, england, er, french, l_err, l_ph, l_spk,  # noqa: E402
                       meta, out, speakers, unit_w, utt)
from gpu_bootstrap import StrataGPU, align_many  # noqa: E402
from gpu_score import edit_distances  # noqa: E402
from l2a_positions import l2a_positions  # noqa: E402
from rescore import HUMAN, PEOPLE, PUBLIC, UTT, WINDOWS  # noqa: E402
from saa_common import CONTRASTS, PARAGRAPH, paragraph_reading, segs  # noqa: E402

DEV = "cuda"
gpu = lambda x: torch.as_tensor(np.asarray(x), device=DEV)
units, unit_word, canon, seg_unit = paragraph_reading(Path(sys.argv[1]))
offset = np.cumsum([0] + [len(can[utt[u]["utt"]]) for u in UTT]); start = dict(zip(UTT, offset))
ARMS = {f"{k}": [f"k-{k}-cl11-s{s}" for s in range(3)] for k in ("neutral", "synth", "wide")}
ARMS["asr"] = [f"l-asr-s{s}" for s in range(3)]
q = lambda v: [round(float(v[0]), 6)] + [round(float(x), 6) for x in np.nanpercentile(v[1:], [2.5, 97.5])]


def load(run):
    """Archive scores (learners then natives x units) and L2-ARCTIC scores at core_eval.py's positions, either may be None."""
    f = cache / f"{run}.npz"
    if f.exists():
        z = np.load(f)
        return (-z["saa"] if "saa" in z.files else None), (-z["l2a"] if "l2a" in z.files else None)
    f = out / "core" / f"{run}.npz"
    if f.exists():
        z = np.load(f)
        return z["saa"], None
    raise FileNotFoundError(run)


idx = np.array([start[u] + k for u, k, _ in L2A])


def l2a_scores(run):
    f = out / "core" / f"{run}.npz"
    return np.load(f)["l2a"] if f.exists() else load(run)[1][idx]


def seeds(values):
    """Mean over runs, the runs resampled in every draw but the first."""
    v = np.stack(values); n = len(v)
    pick = [np.arange(n) if d[5] is None else np.minimum((d[5][:n] * n).astype(int), n - 1) for d in draws]
    return np.array([v[p, j].mean() for j, p in enumerate(pick)])


TILE = np.tile(U, len(french))


def l2a_auc(run, mask=None):
    return StrataGPU(l2a_scores(run) if mask is None else np.where(mask, l2a_scores(run), np.nan), l_err, l_ph).auc(ARCTIC)


def saa_auc(score, mask):
    return StrataGPU(np.where(mask, score[: len(french)], np.nan).ravel(), er.ravel(), TILE).auc(ARCHIVE)


@torch.no_grad()
def mean2(a, b):
    """The mean score of two recognizers, on the GPU."""
    return ((gpu(a) + gpu(b)) / 2).cpu().numpy()


report = {}

# ---- L2-ARCTIC, 24 learners -------------------------------------------------------------------------------------------------
SINGLE = ["base", "gbphone", "zipa", "xeus", "powsm", "f1-head", "f1-full-8ep", "f1-lpft-llrd", "f1-lpft-llrd-fr20", "f1-lpft-llrd-ml20", "f1-head-fr20", "f1-lw2-head",
          "wise-f1-lpft-0.25", "wise-f1-lpft-0.5", "wise-f1-lpft-0.75", "c1-lpft-b500-w500", "c1-lpft-b1000-w1000", "w2vbert-probe", "r1-full-fp32",
          "r1-full", "r1-head", "r1-llrd", "r1-lpft", "r1-lpft-llrd", "r1-lpft-llrd-fr20", "app-base", "app-synth"]
GROUPS = {r: [r] for r in SINGLE} | {"f1-head": ["f1-head", "f1-head-s1", "f1-head-s2"], "f1-lpft": ["f1-lpft", "f1-lpft-s1", "f1-lpft-s2"],
                                     "d1-lpft-synth": ["d1-lpft-synth", "d1-lpft-synth-s1"]} | ARMS
A = {}
for g, runs in GROUPS.items():
    A[g] = seeds([l2a_auc(r) for r in runs])
    print("l2arctic", g, q(A[g]), flush=True)
mixtures = json.loads((out / "mixgop" / "scores.json").read_text(encoding="utf8"))["l2a"]  # frozen-feature mixtures (mixgop.py): one score per unit, no symbols to merge
for layer in (6, 9, 12, 15, 18, 24):
    g = f"mixgop-L{layer}"; GROUPS[g] = [g]
    A[g] = StrataGPU(np.array([np.nan if u not in mixtures or mixtures[u][g][k] is None else -mixtures[u][g][k] for u, k, _ in L2A], dtype=float), l_err, l_ph).auc(ARCTIC)
    print("l2arctic", g, q(A[g]), flush=True)
report["l2arctic"] = {g: {"runs": GROUPS[g], "AUC": q(v), "minus base": q(v - A["base"])} for g, v in A.items()}
report["l2arctic"]["f1-lpft minus d1-lpft-synth"] = q(A["f1-lpft"] - A["d1-lpft-synth"])

# ---- L2-ARCTIC, six learners kept out of the runs trained on the other 18 ------------------------------------------------------
HELD = ["ABA", "ASI", "BWC", "EBVS", "HJK", "HQTV"]
judged = l2a_positions(utt, can, meta["american"], judges={u["speaker"] for u in utt.values()} - set(HELD))
H = [(u, k, e) for u in UTT if utt[u]["speaker"] in HELD for k, e in judged[u]]
h_idx = np.array([start[u] + k for u, k, _ in H]); h_err = np.array([e for _, _, e in H], dtype=bool)
h_ph = np.array([broad(can[utt[u]["utt"]][k]) for u, k, _ in H])
h_s = np.searchsorted(HELD, [utt[u]["speaker"] for u, _, _ in H]); pr, h_u = np.unique([utt[u]["utt"] for u, _, _ in H], return_inverse=True)
rng = np.random.default_rng(1)
_hw = [(np.ones(6), np.ones(len(pr)))] + [(np.bincount(rng.integers(0, 6, 6), minlength=6).astype(float), np.bincount(rng.integers(0, len(pr), len(pr)), minlength=len(pr)).astype(float)) for _ in range(DRAWS)]
HW = [(np.array([a for a, _ in _hw]), h_s), (np.array([b for _, b in _hw]), h_u)]  # a position's weight: its learner's count times its prompt's
B = {}
for g, runs in {"base": ["base"], "f1-lpft": ["f1-lpft", "f1-lpft-s1", "f1-lpft-s2"], "r5-lpft-l2a": ["r5-lpft-l2a", "r5-lpft-l2a-s1", "r5-lpft-l2a-s2"],
                "r5-head-l2a": ["r5-head-l2a", "r5-head-l2a-s1", "r5-head-l2a-s2"], "r5-lpft-llrd-l2a": ["r5-lpft-llrd-l2a"], "f1-lw2-head-l2a": ["f1-lw2-head-l2a"],
                "r11-head-l2a-only": ["r11-head-l2a-only"], "r11-lpft-l2a-only": ["r11-lpft-l2a-only"], "r12-head-human": ["r12-head-human"],
                "r12-lpft-human": ["r12-lpft-human"], "c1-lpft-b500-w500": ["c1-lpft-b500-w500"], "c1-lpft-b1000-w1000": ["c1-lpft-b1000-w1000"],
                "w2vbert-probe": ["w2vbert-probe"], "d1-lpft-synth": ["d1-lpft-synth", "d1-lpft-synth-s1"], "l-asr-s0": ["l-asr-s0"]}.items():
    per_run = [StrataGPU(load(r)[1][h_idx], h_err, h_ph).auc(HW) for r in runs]
    B[g] = (seeds(per_run), [round(float(v[0]), 6) for v in per_run])
    print("held out", g, q(B[g][0]), flush=True)
report["held_out"] = {"learners": HELD, "positions": len(H), "errors": int(h_err.sum()),
                      "recognizers": {g: {"AUC": q(v), "by seed": s, "minus base": q(v - B["base"][0]), "minus native only": q(v - B["f1-lpft"][0])} for g, (v, s) in B.items()}}

# ---- The Archive, recognizers that never heard its paragraph ---------------------------------------------------------------------
CLEAN = {r: [r] for r in PUBLIC + HUMAN + WINDOWS + ["base-broad", "kb-fused", "kb-arith", "app-base", "app-synth"]} | ARMS
SA = {r: load(r)[0] for v in CLEAN.values() for r in v}
C = {(g, m): seeds([saa_auc(SA[r], SETS[m]) for r in runs]) for g, runs in CLEAN.items() for m in ("reliable", "contrasts")}
report["archive"] = {g: {m: {"AUC": q(C[g, m]), "minus base": q(C[g, m] - C["base", m])} for m in ("reliable", "contrasts")} for g in CLEAN}
print("archive done", flush=True)

# ---- Breakdowns of the main comparisons (exploratory) -------------------------------------------------------------------------------
MAIN = [("neutral", "base"), ("synth", "neutral"), ("wide", "neutral"), ("synth", "base")]
runs_of = lambda g: ["base"] if g == "base" else ARMS[g]
first = {u["speaker"]: u["l1"] for u in utt.values()}; l_l1 = np.array([first[s] for s in l_spk])


def breakdown(cells, auc_of):
    res = {}
    for name, mask, sizes in cells:
        v = {g: seeds([auc_of(r, mask) for r in runs_of(g)]) for g in ("base", "neutral", "synth", "wide")}
        res[name] = {**sizes, "base AUC": q(v["base"]), **{f"{a} - {b}": q(v[a] - v[b]) for a, b in MAIN}}
        print(name, res[name], flush=True)
    return res


report["by_first_language"] = breakdown([(l1, l_l1 == l1, {"speakers": int(len(set(l_spk[l_l1 == l1]))), "errors": int(l_err[l_l1 == l1].sum()), "positions": int((l_l1 == l1).sum())})
                                         for l1 in sorted(set(l_l1))], l2a_auc)
order = sorted(set(l_ph), key=lambda p: -l_err[l_ph == p].sum())
report["by_phone"] = breakdown([(p, l_ph == p, {"errors": int(l_err[l_ph == p].sum()), "positions": int((l_ph == p).sum())}) for p in order if l_err[l_ph == p].sum() >= 50], l2a_auc)
report["by_phone left out, fewer than 50 errors"] = {p: int(l_err[l_ph == p].sum()) for p in order if l_err[l_ph == p].sum() < 50}
cells = []
for p in [c for c in "θ ð h ɹ z v ŋ w".split()]:
    m = SETS["contrasts"] & (U == broad(p))
    if er[:, m].any() and (~er[:, m]).any():
        cells.append((p, m, {"units": int(m.sum()), "words": len(set(W[m])), "errors": int(er[:, m].sum()), "positions": int(m.sum()) * len(french)}))
report["by_contrast"] = breakdown(cells, lambda r, m: saa_auc(np.load(out / "core" / f"{r}.npz")["saa"], m))

# The phones the French-typical substitutions replace, and the others.
report["taught, L2-ARCTIC"] = breakdown([(n, m, {"errors": int(l_err[m].sum()), "positions": int(m.sum())}) for n, m in (("replaced in training", np.isin(l_ph, list(TAUGHT))), ("other consonants", ~np.isin(l_ph, list(TAUGHT))))], l2a_auc)

# ---- Trained once: the controls and the sizes, against seed 0 of the others -------------------------------------------------------------
ONE = {"base": "base", "neutral": "k-neutral-cl11-s0", "synth": "k-synth-cl11-s0", "wide": "k-wide-cl11-s0", "plain": "k-plain-cl11-s0", "head": "k-head-cl11-s0", "base 500 ms": "base-w500",
       "plain read at 500 ms": "k-plain-cl11-s0-w500", "plain trained at 500 ms": "k-plain-b500-cl11-s0"} | {f"{k} {HOURS[s]} h": f"k-{k}-{s}-s0" for s in HOURS if s != "cl11" for k in ("neutral", "synth")}
ONE = {k: r for k, r in ONE.items() if (out / "core" / f"{r}.npz").exists()}
# A size enters only when both of its arms are scored, so that each size compares the same two recipes.
ONE = {k: r for k, r in ONE.items() if not k.endswith(" h") or all(f"{a} {k.split(' ', 1)[1]}" in ONE for a in ("neutral", "synth"))}
V1 = {(k, "L2-ARCTIC"): l2a_auc(r) for k, r in ONE.items()} | {(k, m): saa_auc(np.load(out / "core" / f"{r}.npz")["saa"], SETS[m]) for k, r in ONE.items() for m in ("reliable", "contrasts")}
MEASURES = ("reliable", "contrasts", "L2-ARCTIC")
report["one_seed"] = {"runs": ONE, "AUC": {k: {m: q(V1[k, m]) for m in MEASURES} for k in ONE}, "differences": {}, "slopes": {}}
for a, b in [("neutral", "base"), ("synth", "neutral"), ("synth", "base"), ("wide", "neutral"), ("plain", "base"), ("neutral", "plain"), ("synth", "plain"), ("head", "base"), ("neutral", "head"), ("plain", "head"),
             ("base 500 ms", "base"), ("plain trained at 500 ms", "base 500 ms"), ("plain read at 500 ms", "base 500 ms"), ("plain trained at 500 ms", "plain read at 500 ms")] \
        + [(f"{k} {h} h", "base") for h in HOURS.values() for k in ("neutral", "synth")] + [(f"synth {h} h", f"neutral {h} h") for h in HOURS.values()]:
    if a in ONE and b in ONE:
        report["one_seed"]["differences"][f"{a} - {b}"] = {m: q(V1[a, m] - V1[b, m]) for m in MEASURES}
sizes = [("cl1", 1.5), ("cl3", 2.82), ("cl5", 5.47), ("cl11", 10.87)]; line = {}
for k in ("neutral", "synth"):
    names = [k if s == "cl11" else f"{k} {h} h" for s, h in sizes]
    if all(n in ONE for n in names):
        x = np.log2([h for _, h in sizes]); x = x - x.mean()
        line[k] = {m: np.tensordot(x, np.stack([V1[n, m] for n in names]), 1) / (x ** 2).sum() for m in MEASURES}
        report["one_seed"]["slopes"][k] = {m: q(v) for m, v in line[k].items()}
if len(line) == 2:
    report["one_seed"]["slopes"]["synth - neutral"] = {m: q(line["synth"][m] - line["neutral"][m]) for m in MEASURES}

# ---- Each seed -------------------------------------------------------------------------------------------------------------------------
report["by_seed"] = {r: {"reliable": round(float(saa_auc(SA[r], SETS["reliable"])[0]), 6), "contrasts": round(float(saa_auc(SA[r], SETS["contrasts"])[0]), 6),
                         "L2-ARCTIC": round(float(l2a_auc(r)[0]), 6)} for g in ARMS for r in ARMS[g]}

report["spread"] = {g: {m: {"lowest": min(v), "highest": max(v), "range": round(max(v) - min(v), 6)} for m in MEASURES for v in [[report["by_seed"][r][m] for r in ARMS[g]]]} for g in ARMS}

# ---- What is written: PER against human transcriptions, expected phone at the learners' contrast errors ----------------------------------
_agree = [segs(speakers[s]["transcript"]) for s in sorted(s for s, v in speakers.items() if "england" in v["groups"])]
agree = np.sum([[1.0 if j is not None and h[j] == canon[i] else 0.0 for i, j in enumerate(c2h)] for h, c2h in zip(_agree, align_many(canon, _agree))], 0) / max(1, len(_agree))  # saa_common.native_agreement, aligned on the GPU
place = [i for i in range(len(canon)) if agree[i] >= 0.7 and canon[i] in CONTRASTS]
heard = {s: segs(speakers[s]["transcript"]) for s in PEOPLE}; on_heard = dict(zip(PEOPLE, align_many(canon, [heard[s] for s in PEOPLE])))
_symbols = {}
ids = lambda seq: [_symbols.setdefault(x, len(_symbols)) for x in seq]


def distances(pairs):
    """Levenshtein distance of every pair of symbol sequences, on the GPU (gpu_score.edit_distances)."""
    return edit_distances([ids(a) for a, _ in pairs], [ids(b) for _, b in pairs])


@functools.lru_cache(maxsize=None)
def written(run):
    f = cache / f"{run}.decoded.json"
    if not f.exists():
        return None
    text = json.loads(f.read_text(encoding="utf8"))
    per = dict(zip(PEOPLE, distances([(heard[s], segs(text[s])) for s in PEOPLE]) / np.array([len(heard[s]) for s in PEOPLE])))
    same, faithful, errors = (np.zeros((len(french), len(canon))) for _ in range(3))
    reads = [segs(text[s]) for s in french]
    for a, (s, r, on_r) in enumerate(zip(french, reads, align_many(canon, reads))):
        for i in place:
            h = None if on_heard[s][i] is None else heard[s][on_heard[s][i]]
            if h != canon[i]:
                w = None if on_r[i] is None else r[on_r[i]]
                errors[a, i] = 1; same[a, i] = w == canon[i]; faithful[a, i] = w == h
    return per, same, faithful, errors


seg_w = np.array([unit_w[k] for k in seg_unit])
_ww = torch.cat([gpu(WW), torch.zeros((len(WW), 1), dtype=torch.float64, device=DEV)], 1)
SEG_W = _ww[:, gpu(np.where(seg_w >= 0, seg_w, WW.shape[1]))]  # draws x places: a place's word count (0 outside the resampled words)


@torch.no_grad()
def shares(x, errors):
    """d[0] @ x @ ww / (d[0] @ errors @ ww) for every draw: sums of integers, exact."""
    f = gpu(WF)
    return (((f @ gpu(x)) * SEG_W).sum(1) / ((f @ gpu(errors)) * SEG_W).sum(1)).cpu().numpy()


@torch.no_grad()
def per_draw(per, who, weights):
    """np.average of the speakers' PER under every draw's speaker counts."""
    w = gpu(weights)
    return ((w @ gpu([per[s] for s in who])) / w.sum(1)).cpu().numpy()


DEC = {}
for g, runs in {**CLEAN, **ARMS}.items():
    w = [x for r in runs if (x := written(r)) is not None]
    if not w:
        continue
    DEC[g] = {"runs": len(w), "England PER": seeds([per_draw(p, england, WE) for p, *_ in w]),
              "learner PER": seeds([per_draw(p, french, WF) for p, *_ in w]),
              "expected phone": seeds([shares(a, e) for _, a, _, e in w]), "heard phone": seeds([shares(f, e) for _, _, f, e in w])}
report["decoded"] = {g: {"runs": v["runs"], **{k: {"value": q(x), "minus base": q(x - DEC["base"][k])} for k, x in v.items() if k != "runs"}} for g, v in DEC.items()}
report["decoded errors"] = int(written("base")[3].sum())
report["decoded, differences"] = {f"{a} - {b}": {"runs": [DEC[a]["runs"], DEC[b]["runs"]], **{k: q(DEC[a][k] - DEC[b][k]) for k in DEC[a] if k != "runs"}}
                                  for a, b in [("synth", "neutral"), ("wide", "neutral"), ("neutral", "base"), ("asr", "app-synth"), ("r12-lpft-human", "r11-lpft-l2a-only")] if a in DEC and b in DEC}
report["more human labels - fewer"] = {m: q(C["r12-lpft-human", m] - C["r11-lpft-l2a-only", m]) for m in ("reliable", "contrasts")}
print("decoded", {g: v["expected phone"]["value"] for g, v in report["decoded"].items()}, flush=True)

# ---- Mean score of two recognizers; choosing the pair on half of the learners ---------------------------------------------------------------
NAMES = PUBLIC + ["r11-lpft-l2a-only", "r12-lpft-human"]
PAIRS = [(a, b) for i, a in enumerate(NAMES) for b in NAMES[i + 1:]]
MEAN = {(a, b): mean2(SA[a], SA[b]) for a, b in PAIRS}
PV = {(a, b, m): saa_auc(MEAN[a, b], SETS[m]) for a, b in PAIRS for m in ("reliable", "contrasts")}
report["pairs"] = {f"{a}+{b}": {m: {"AUC": q(PV[a, b, m]), "minus base": q(PV[a, b, m] - C["base", m])} for m in ("reliable", "contrasts")} for a, b in PAIRS}


@torch.no_grad()
def roc(s, good_mask, bad_mask, grid):
    """Errors caught against the share of correct productions flagged, limits ideal (every correct score, descending), ties one
    half, read on `grid` by linear interpolation (np.interp's)."""
    good, bad = torch.sort(s[good_mask], descending=True).values, torch.sort(s[bad_mask]).values
    limits = torch.cat([good.new_full((1,), torch.inf), good])
    left, right = torch.searchsorted(bad, limits, side="left"), torch.searchsorted(bad, limits, side="right")
    n_bad = torch.full_like(limits, len(bad))  # IEEE divisions, as numpy (a scalar divisor is a multiplication by its inverse on CUDA)
    fp = (len(bad) - right).double() / n_bad + 0.5 * (right - left).double() / n_bad
    xp = torch.arange(len(limits), device=DEV, dtype=torch.float64) / torch.full_like(limits, len(good))
    j = (torch.searchsorted(xp, grid, side="right") - 1).clamp(0, len(xp) - 2)
    slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j])
    return torch.where(grid >= xp[-1], fp[-1], slope * (grid - xp[j]) + fp[j])


# Where the mean of KoelLabs and the base gains: by phone (share of the weighted AUC difference), and along the ROC curve (mean
# gain in errors caught over a range of correct productions flagged, limits ideal within each phone, so not the limits of a user).
with torch.no_grad():
    a, b = [gpu(x[: len(french)]) for x in (mean2(SA["koel"], SA["base"]), SA["base"])]; R = SETS["reliable"]
    grid = gpu(np.linspace(0, 1, 1001)); phones, curve = {}, torch.zeros((2, len(grid)), dtype=torch.float64, device=DEV); total = 0
    for p in np.unique(U[R]):
        m = R & (U == p); e = er[:, m]; n = int(e.sum()) * int((~e).sum())
        if n:
            cols, E = gpu(np.flatnonzero(m)), gpu(e)
            r = [roc(s[:, cols], ~E, E, grid) for s in (a, b)]
            curve += n * torch.stack(r); total += n; phones[p] = (n, int(e.sum()), float(np.trapezoid((r[0] - r[1]).cpu().numpy(), np.linspace(0, 1, 1001))))  # the final sum of a 1001-vector, in numpy's order
    gain = (curve[0] - curve[1]).cpu().numpy(); grid_c = grid.cpu().numpy()
report["KoelLabs + base"] = {"by phone, share of the gain": {p: {"errors": k, "AUC gain": round(float(g), 4), "contribution": round(float(n * g / total), 5)} for p, (n, k, g) in sorted(phones.items(), key=lambda x: -x[1][0] * x[1][2])},
                             "errors caught more, by range of correct productions flagged": {f"{lo}-{hi}": round(float(np.mean(gain[(grid_c >= lo) & (grid_c <= hi)]) / total), 4)
                                                                                                for lo, hi in ((0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.5), (0.5, 1))}}
print("koel+base", report["KoelLabs + base"], flush=True)
rng = np.random.default_rng(2); chosen, gain_base, gain_best = {}, [], []
halves = []
for _ in range(200):
    half = np.zeros(len(french)); half[rng.permutation(len(french))[: len(french) // 2]] = 1
    halves.append(half)
halves = np.array(halves); spk_of = np.repeat(np.arange(len(french)), len(U))
cand = {a: SA[a] for a in NAMES} | {f"{a}+{b}": MEAN[a, b] for a, b in PAIRS}
st = {k: StrataGPU(np.where(SETS["reliable"], v[: len(french)], np.nan).ravel(), er.ravel(), TILE) for k, v in cand.items()}
ON = {k: s.auc([(halves, spk_of)]) for k, s in st.items()}; OTHER = {k: s.auc([(1 - halves, spk_of)]) for k, s in st.items()}
for i in range(200):
    pick = max((k for k in ON if "+" in k), key=lambda k: ON[k][i]); single = max((k for k in ON if "+" not in k), key=lambda k: ON[k][i])
    chosen[pick] = chosen.get(pick, 0) + 1
    gain_base.append(OTHER[pick][i] - OTHER["base"][i]); gain_best.append(OTHER[pick][i] - OTHER[single][i])
report["choice"] = {"splits": 200, "pairs chosen": dict(sorted(chosen.items(), key=lambda x: -x[1])),
                    "minus base": [round(float(np.mean(gain_base)), 6)] + [round(float(x), 6) for x in np.percentile(gain_base, [2.5, 97.5])],
                    "minus best single": [round(float(np.mean(gain_best)), 6)] + [round(float(x), 6) for x in np.percentile(gain_best, [2.5, 97.5])]}
print("choice", report["choice"], flush=True)

# ---- One learner error per contrast, by rule ------------------------------------------------------------------------------------------------
number = lambda s: int("".join(c for c in s if c.isdigit()))
text_words = [w.strip(".,:;") for w in PARAGRAPH.split()]
show = {r: json.loads((cache / f"{r}.decoded.json").read_text(encoding="utf8")) for r in ["base", "koel", "l-asr-s0", "app-synth"] + [x for g in ("neutral", "synth", "wide") for x in ARMS[g][:1]]
        if (cache / f"{r}.decoded.json").exists()}


VOWEL = set("aeiouɑɒɔəɛɜɪʊʌɐøœyʉɨɵæ")


@torch.no_grad()
def near_many(a, bs):
    """For display only: saa_common.align with a substitution cost of 0 for the same sound, 3 between a vowel and a consonant, 1
    otherwise (a vowel never stands for a consonant, kin sounds attract), for every b of bs. The tables on the GPU, one row for
    every b at once (gpu_bootstrap.align_many's recursion: the left neighbour unrolled by a running minimum), the walk back on the
    table as before."""
    vowel = lambda x: x[0] in VOWEL
    n, m = len(a), max(1, max(len(b) for b in bs))
    A = gpu([ids([x])[0] for x in a]); Av = gpu([vowel(x) for x in a])
    Bi = torch.full((len(bs), m), -1, dtype=torch.long, device=DEV); Bv = torch.zeros((len(bs), m), dtype=torch.bool, device=DEV)
    for k, b in enumerate(bs):
        if b:
            Bi[k, :len(b)] = gpu(ids(b)); Bv[k, :len(b)] = gpu([vowel(x) for x in b])
    j = torch.arange(m + 1, device=DEV)
    D = torch.empty((len(bs), n + 1, m + 1), dtype=torch.long, device=DEV)
    D[:, 0] = j
    for i in range(1, n + 1):
        cost = torch.where(Bi == A[i - 1], 0, torch.where(Bv != Av[i - 1], 3, 1))
        t = torch.minimum(D[:, i - 1, 1:] + 1, D[:, i - 1, :-1] + cost)
        t = torch.cat([torch.full((len(bs), 1), i, dtype=torch.long, device=DEV), t], 1)
        D[:, i] = torch.cummin(t - j, 1).values + j
    D = D.cpu().numpy()
    cost = lambda x, y: 0 if x == y else 3 if (x[0] in VOWEL) != (y[0] in VOWEL) else 1
    res = []
    for k, b in enumerate(bs):
        d, at, i, jj = D[k], [None] * n, n, len(b)
        while i and jj:
            if d[i, jj] == d[i - 1, jj - 1] + cost(a[i - 1], b[jj - 1]):
                at[i - 1] = jj - 1; i -= 1; jj -= 1
            elif d[i, jj] == d[i - 1, jj] + 1:
                i -= 1
            else:
                jj -= 1
        res.append(at)
    return res


_seqs = [heard[s] for s in french] + [segs(t[s]) for t in show.values() for s in french]  # every sequence « examples » reads, aligned at once
_near = {tuple(seq): at for seq, at in zip(_seqs, near_many(canon, _seqs))}


def stretch(sequence, word):
    """The part of a transcription aligned with one word of the reading, sounds inserted inside it included."""
    at = _near[tuple(sequence)] if tuple(sequence) in _near else near_many(canon, [sequence])[0]
    js = [at[i] for i in range(len(canon)) if unit_word[seg_unit[i]] == word and at[i] is not None]
    return "".join(sequence[min(js): max(js) + 1]) if js else ""


report["examples"] = []
for p in "θ ð h ɹ z v ŋ w".split():
    # The paragraph's first word with this contrast that a learner was heard to say with this one sound wrong and no other; the
    # first such learner in the Archive's numbering.
    for i in [i for i in place if canon[i] == broad(p)]:
        w = unit_word[seg_unit[i]]; form = [canon[j] for j in range(len(canon)) if unit_word[seg_unit[j]] == w]
        who = [s for s in sorted(french, key=number) if on_heard[s][i] is None or heard[s][on_heard[s][i]] != canon[i]]
        clean = [s for s, d in zip(who, distances([(form, segs(stretch(heard[s], w))) for s in who]) if who else []) if d == 1]
        if clean:
            s = clean[0]
            report["examples"].append({"contrast": p, "word": text_words[w], "speaker": s, "dictionary": "".join(form),
                                       "heard": stretch(heard[s], w), "learners with this error": len(who),
                                       **{r: stretch(segs(t[s]), w) for r, t in show.items()}})
            break
report["hours"] = HOURS
(results / "extra.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
