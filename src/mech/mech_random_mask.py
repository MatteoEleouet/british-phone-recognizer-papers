# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED (q0168, supervised, 2026-12-15)
"""A random mask of the same size as paper 3's local one (METHODOLOGY.md §4.63): is the local mask's gain beyond the base's a
generic effect of masking as many attention entries?

For each seed d of the dictionary-label runs (k-neutral-cl11-s<d>) and the base: free, local mask (@a3-9-16) and random mask of
draw d (@r3-9-16-<d>, logits.py). On L2-ARCTIC (24 learners) and the Archive's 972 learners, window_eval.py's AUC and its 1000
paired draws (speakers and prompts / learners and words), the same for every reading:
  random - free (base and fine-tuned), local - free;
  G_random = (ft^random - ft) - (base^random - base), G_local as windows.json's « gain of the limit, beyond the base's »;
  G_local - G_random = (ft^local - ft^random) - (base^local - base^random); ft^local - ft^random.
Check: the local readings' rows found again in windows.json (within 1e-4).

With the argument « second » (METHODOLOGY.md §4.72, paper 3's third review), two more masks in the same layers: (a) self + random
(@s3-9-16-<d>: each frame keeps itself and n_t - 1 random other keys, draw d with seed d, the base under each draw) and (b) the
shifted band (@n4-7-9-16: only 4 <= |t - s| <= 7; one base reading). Read on l2a and saa-others only (arctic_scores.py):
  G_a, G_b; G_local - G_a, G_local - G_b; ft^local - ft^a; base^a - base^random (what keeping the frame itself saves the base).
Checks: G_local found again in windows.json and base^random - base in random-mask.json (within 1e-4); arctic_scores.from_outputs
gives the base's cached L2-ARCTIC scores again from its outputs.

Usage: ./run.sh mech_random_mask.py [second]   Writes <out>/saa/random-mask.json (copied into paper_mech/results/), or with
« second » <out>/saa/random-mask-2.json.
"""
import json
import sys

SECOND = sys.argv[3:4] == ["second"]
sys.argv = sys.argv[:3]  # window_eval reads its suffixes from the arguments: none here
import numpy as np

from core_eval import out, scores
from window_eval import interval, others_scores, two_aucs

SEEDS = {0: "k-neutral-cl11-s0", 1: "k-neutral-cl11-s1", 2: "k-neutral-cl11-s2"}
LOCAL = "@a3-9-16"
auc = {}


def read(run):
    if run not in auc:
        if SECOND:
            from eval.arctic_scores import arctic_scores
            arctic = arctic_scores(run)
        else:
            arctic = scores(run)[1]
            assert arctic is not None, f"{run} has no outputs on L2-ARCTIC"
            arctic = arctic["l2a"]
        auc[run] = two_aucs(arctic, others_scores(run))
        print(run, {k: round(float(v[0]), 4) for k, v in auc[run].items()}, flush=True)
    return auc[run]


stored = json.loads((out / "saa" / "windows.json").read_text(encoding="utf8"))["3-9-16"]
if not SECOND:
    res = {"setting": "layers 9-16, k = 3; random draw d with seed d", "seeds": {}}
    for d, ft in SEEDS.items():
        rand = f"@r3-9-16-{d}"
        b, bl, br, f, fl, fr = (read(r) for r in ("base", "base" + LOCAL, "base" + rand, ft, ft + LOCAL, ft + rand))
        row = res["seeds"][ft] = {}
        for c in b:
            g_local, g_random = (fl[c] - f[c]) - (bl[c] - b[c]), (fr[c] - f[c]) - (br[c] - b[c])
            row[c] = {"base": interval(b[c]), "base, local": interval(bl[c]), "base, random": interval(br[c]),
                      "fine-tuned": interval(f[c]), "fine-tuned, local": interval(fl[c]), "fine-tuned, random": interval(fr[c]),
                      "base: random - free": interval(br[c] - b[c]), "base: local - free": interval(bl[c] - b[c]),
                      "fine-tuned: random - free": interval(fr[c] - f[c]), "fine-tuned: local - free": interval(fl[c] - f[c]),
                      "G random (beyond the base's)": interval(g_random), "G local (beyond the base's)": interval(g_local),
                      "G local - G random": interval(g_local - g_random), "fine-tuned: local - random": interval(fl[c] - fr[c]),
                      "fine-tuned random - base free": interval(fr[c] - b[c])}
            s = stored[ft][c]  # the local readings must be the published ones
            for mine, theirs in (("fine-tuned: local - free", "limited - free"), ("G local (beyond the base's)", "gain of the limit, beyond the base's")):
                assert np.allclose(row[c][mine], s[theirs], atol=1e-4), (ft, c, mine, row[c][mine], s[theirs])
            print(f"seed {d} {c:13}", " | ".join(f"{k}: {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]" for k, v in row[c].items()
                                                   if k.startswith(("G", "base: random", "fine-tuned: random", "fine-tuned: local - random"))), flush=True)
    res["checks"] = "local readings (limited - free, gain beyond the base's) found again in windows.json within 1e-4"
    (out / "saa" / "random-mask.json").write_text(json.dumps(res, indent=1), encoding="utf8")
else:
    from eval.arctic_scores import from_outputs
    cached = np.load(out / "core" / "base.npz")["l2a"]
    again = from_outputs("base", cache=False)
    assert np.array_equal(np.isnan(cached), np.isnan(again)) and np.nanmax(np.abs(cached - again)) < 1e-9, "L2-ARCTIC scores from outputs differ"
    first = json.loads((out / "saa" / "random-mask.json").read_text(encoding="utf8"))["seeds"]
    BAND = "@n4-7-9-16"
    res = {"setting": "layers 9-16; (a) self + random, n_t keys as the band |t-s| <= 3, draw d with seed d (@s3-9-16-<d>); "
                      "(b) shifted band 4 <= |t-s| <= 7 (@n4-7-9-16)", "seeds": {}}
    for d, ft in SEEDS.items():
        rand, selfr = f"@r3-9-16-{d}", f"@s3-9-16-{d}"
        b, bl, br, bs, bn = (read("base" + s) for s in ("", LOCAL, rand, selfr, BAND))
        f, fl, fs, fn = (read(ft + s) for s in ("", LOCAL, selfr, BAND))
        row = res["seeds"][ft] = {}
        for c in b:
            g_local, g_a, g_b = (fl[c] - f[c]) - (bl[c] - b[c]), (fs[c] - f[c]) - (bs[c] - b[c]), (fn[c] - f[c]) - (bn[c] - b[c])
            row[c] = {"base": interval(b[c]), "base, self + random": interval(bs[c]), "base, shifted band": interval(bn[c]),
                      "fine-tuned": interval(f[c]), "fine-tuned, self + random": interval(fs[c]), "fine-tuned, shifted band": interval(fn[c]),
                      "base: self + random - free": interval(bs[c] - b[c]), "base: shifted band - free": interval(bn[c] - b[c]),
                      "fine-tuned: self + random - free": interval(fs[c] - f[c]), "fine-tuned: shifted band - free": interval(fn[c] - f[c]),
                      "G a (self + random)": interval(g_a), "G b (shifted band)": interval(g_b), "G local": interval(g_local),
                      "G local - G a": interval(g_local - g_a), "G local - G b": interval(g_local - g_b),
                      "fine-tuned: local - self + random": interval(fl[c] - fs[c]),
                      "base: self + random - random": interval(bs[c] - br[c])}
            assert np.allclose(row[c]["G local"], stored[ft][c]["gain of the limit, beyond the base's"], atol=1e-4), (ft, c, "G local")
            assert np.allclose(interval(br[c] - b[c]), first[ft][c]["base: random - free"], atol=1e-4), (ft, c, "base random")
            print(f"seed {d} {c:13}", " | ".join(f"{k}: {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]" for k, v in row[c].items()
                                                   if k.startswith(("G", "base: self + random - random", "fine-tuned: local"))), flush=True)
    rows = res["seeds"]
    res["predictions"] = {
        "1. base^a - base^random > 0 at the point estimate, both corpora, every draw":
            all(r[c]["base: self + random - random"][0] > 0 for r in rows.values() for c in r),
        "2. G_local - G_a > 0 with its interval above zero on L2-ARCTIC for at least two of three seeds":
            sum(r["L2-ARCTIC"]["G local - G a"][1] > 0 for r in rows.values()) >= 2,
        "3. G_b < G_local at the point estimate on L2-ARCTIC for all three seeds":
            all(r["L2-ARCTIC"]["G b (shifted band)"][0] < r["L2-ARCTIC"]["G local"][0] for r in rows.values())}
    res["checks"] = ("G local found again in windows.json and base^random - base in random-mask.json within 1e-4; the base's L2-ARCTIC "
                     "scores recomputed from its outputs equal core_eval's cached ones (within 1e-9)")
    (out / "saa" / "random-mask-2.json").write_text(json.dumps(res, indent=1), encoding="utf8")
    print(json.dumps(res["predictions"], indent=1), flush=True)
