# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Every number of the paper, from the files in paper_mech/results (copied from the bench's result folder, see NUMBERS.md):
  latent-errors.json  wrong against right productions, layer by layer (latent_errors.py, METHODOLOGY.md §4.44, corrected run);
  mech-clusters.json  three sounds of the paragraph in two dimensions, base and dictionary labels (mech_clusters.py; a picture of the probe);
  mech-attention.json attention reach at learners' consonants, base and dictionary labels (mech_attention.py; exploratory);
  mech-attention-norm.json the same reach measured by norm-based contributions (mech_attention_norm.py, §4.62);
  latent.json         distances between groups of speakers, layer by layer (latent_accents.py, §4.40 and §4.41, corrected run);
  drift-kl.json       KL from the base's outputs and AUC lost, 35 fine-tuned recognizers (drift_kl.py, §4.42);
  fisher.json         diagonal Fisher of the base, overlaps and Fisher-weighted displacements (fisher.py, §4.42);
  windows.json        attention limited to a window at inference (window_eval.py, §4.43);
  swaps.json          layers put back to the base's (window_eval.py, §4.46);
  contrast.json       a score moved away from the dictionary-taught recognizer (contrast_eval.py, §4.45);
  attend.json         fine-tuning with the middle layers limited (attend_eval.py, §4.49);
  koel-start.json     the same recipe from another public encoder (koel_eval.py, §4.51);
  mute.json           removals among the contradictions (mute_eval.py, §4.52);
  all-units.json      the loss on every unit of the paragraph (all_units_eval.py, §4.47);
  silence/*.json      sounds replaced by silence, counts per speaker (silence_probe.py, §4.50);
  logs/*.jsonl        training logs: native PER on the validation set;
  synthanglish.json   a subset of two result files of the synthetic set (secondary evidence; the set is released with the preprint).
  random-mask.json    a random mask of the same size as the local one (mech_random_mask.py, §4.63);
  mech-value-zeroing.json, latent-probe.json  value zeroing (§4.65) and a trained linear probe (§4.66);
  limit-head.json     the limited runs against the output-layer-only run, paired (limit_head_eval.py; descriptive, after the numbers);
  entropy.json        maximum-entropy CTC on the dictionary-label recipe (copied from paper/results, §4.69, the companion's run).

Writes generated/values.tex (\\val{key}), generated/tab-*.tex, generated/silence.json (for the figure) and NUMBERS.md.
A prediction's outcome is computed here from the numbers, never typed. Values are rounded once, half up.
The only computation beyond rounding: the silence probe's shares and their intervals (2000 draws of speakers, fixed seed),
from the per-speaker counts that silence_probe.py writes.

Usage: python make_tables.py <paper folder>
"""
import json
import math
import random
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

paper = Path(sys.argv[1])
R, G = paper / "results" / "mech", paper / "generated"
G.mkdir(exist_ok=True)
VALUES = {}  # key -> (text, source)


def load(name):
    return json.loads((R / name).read_text(encoding="utf8"))


def put(key, text, source):
    assert key not in VALUES, key
    VALUES[key] = (text, source)


def fixed(x, digits=3):
    return str(Decimal(repr(round(x, 8))).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP))


def signed(x, digits=3):
    return ("$-$" if math.copysign(1.0, x) < 0 else "$+$") + fixed(abs(x), digits)  # -0.0 prints as $-$0.000


def iv(v, digits=3):
    return f"{fixed(v[0], digits)} [{fixed(v[1], digits)}, {fixed(v[2], digits)}]"


def div(v, digits=3):
    return f"{signed(v[0], digits)} [{signed(v[1], digits)}, {signed(v[2], digits)}]"


def pdiff(key, v, source, digits=3):
    """A difference with its interval: key (full), key.v (point), key.ci (interval)."""
    put(key, div(v, digits), source)
    put(key + ".v", signed(v[0], digits), source + " [0]")
    put(key + ".ci", f"[{signed(v[1], digits)}, {signed(v[2], digits)}]", source + " [1, 2]")


above = lambda v: v[1] > 0
below = lambda v: v[2] < 0
holds_zero = lambda v: v[1] <= 0 <= v[2]
CORPORA = {"l2a": "L2-ARCTIC", "new": "new learners"}

# ---- Attention limited at inference (windows.json) -------------------------------------------------------------------------------
W = load("windows.json")
SETTINGS = list(W)  # k-first-last
FT = "k-neutral-cl11-s0"
for s in SETTINGS:
    for c, cn in CORPORA.items():
        put(f"w.{s}.base.{c}", signed(W[s]["base"][cn]["limited - free"][0]), f"windows.json, {s} / base / {cn} / limited - free [0]")
        pdiff(f"w.{s}.ft.{c}", W[s][FT][cn]["limited - free"], f"windows.json, {s} / dictionary labels seed 0 / {cn} / limited - free")
        pdiff(f"w.{s}.beyond.{c}", W[s][FT][cn]["gain of the limit, beyond the base's"], f"windows.json, {s} / dictionary labels seed 0 / {cn} / beyond the base's")
        pdiff(f"w.{s}.vsbase.{c}", W[s][FT][cn]["limited - base, free"], f"windows.json, {s} / dictionary labels seed 0 / {cn} / limited - base, free")
SEEDS = {"d0": "k-neutral-cl11-s0", "d1": "k-neutral-cl11-s1", "d2": "k-neutral-cl11-s2", "c0": "k-synth-cl11-s0"}
SEEDNAME = {"d0": "dictionary labels, seed 0", "d1": "dictionary labels, seed 1", "d2": "dictionary labels, seed 2", "c0": "contradictions, seed 0"}
for k, run in SEEDS.items():
    for c, cn in CORPORA.items():
        e = W["3-9-16"][run][cn]
        pdiff(f"m.{k}.ft.{c}", e["limited - free"], f"windows.json, 3-9-16 / {SEEDNAME[k]} / {cn} / limited - free")
        pdiff(f"m.{k}.beyond.{c}", e["gain of the limit, beyond the base's"], f"windows.json, 3-9-16 / {SEEDNAME[k]} / {cn} / beyond the base's")
        pdiff(f"m.{k}.vsbase.{c}", e["limited - base, free"], f"windows.json, 3-9-16 / {SEEDNAME[k]} / {cn} / limited - base, free")
BEYOND = [W[s][FT][cn]["gain of the limit, beyond the base's"] for s in SETTINGS for cn in CORPORA.values()]
put("w.n", str(len(BEYOND)), "windows.json: settings x corpora, dictionary labels seed 0")
put("w.npos", str(sum(v[0] > 0 for v in BEYOND)), "windows.json: comparisons where the limit costs the fine-tuned recognizer less than the base (beyond > 0)")
put("w.nexcl", str(sum(above(v) for v in BEYOND)), "windows.json: of those, intervals above zero")
ratio = lambda c: W["3-9-16"]["k-synth-cl11-s0"][CORPORA[c]]["gain of the limit, beyond the base's"][0] / W["3-9-16"][FT][CORPORA[c]]["gain of the limit, beyond the base's"][0]
put("w.synth.ratio.l2a", fixed(ratio("l2a"), 2), "windows.json, 3-9-16: contradictions' beyond / dictionary labels' beyond, L2-ARCTIC, seed 0")
# A random mask of the same size (random-mask.json, mech_random_mask.py, METHODOLOGY.md §4.63): one draw per dictionary-label seed
RM = load("random-mask.json")["seeds"]
RMK = {"d0": "k-neutral-cl11-s0", "d1": "k-neutral-cl11-s1", "d2": "k-neutral-cl11-s2"}
for k, run in RMK.items():
    for c, cn in CORPORA.items():
        e = RM[run][cn]
        for key, field in (("grand", "G random (beyond the base's)"), ("glr", "G local - G random"), ("lr", "fine-tuned: local - random"),
                           ("bcost", "base: random - free"), ("fcost", "fine-tuned: random - free"), ("rbase", "fine-tuned random - base free")):
            pdiff(f"rm.{k}.{key}.{c}", e[field], f"random-mask.json, seeds / {run} / {cn} / {field}")
rmall = lambda field, c: [RM[r][CORPORA[c]][field] for r in RMK.values()]
put("rm.bcost.range.l2a", f"{signed(min(v[0] for v in rmall('base: random - free', 'l2a')))} to {signed(max(v[0] for v in rmall('base: random - free', 'l2a')))}", "random-mask.json: base, random - free, L2-ARCTIC, the three draws (range)")
put("rm.bcost.range.new", f"{signed(min(v[0] for v in rmall('base: random - free', 'new')))} to {signed(max(v[0] for v in rmall('base: random - free', 'new')))}", "random-mask.json: base, random - free, new learners, the three draws (range)")
put("rm.grand.range.l2a", f"{signed(min(v[0] for v in rmall('G random (beyond the base' + chr(39) + 's)', 'l2a')))} to {signed(max(v[0] for v in rmall('G random (beyond the base' + chr(39) + 's)', 'l2a')))}", "random-mask.json: G random, L2-ARCTIC, the three seeds (range)")
put("rm.glr.range.l2a", f"{signed(min(v[0] for v in rmall('G local - G random', 'l2a')))} to {signed(max(v[0] for v in rmall('G local - G random', 'l2a')))}", "random-mask.json: G local - G random, L2-ARCTIC, the three seeds (range)")
put("rm.glr.range.new", f"{signed(min(v[0] for v in rmall('G local - G random', 'new')))} to {signed(max(v[0] for v in rmall('G local - G random', 'new')))}", "random-mask.json: G local - G random, new learners, the three seeds (range)")
share = [RM[r]["L2-ARCTIC"]["G random (beyond the base's)"][0] / RM[r]["L2-ARCTIC"]["G local (beyond the base's)"][0] for r in RMK.values()]
put("rm.share.range", f"{round(100 * min(share))}--{round(100 * max(share))}\\,\\%", "random-mask.json: G random / G local, L2-ARCTIC, the three seeds (range, %)")
put("rm.glocal.range.l2a", f"{signed(min(v[0] for v in rmall('G local (beyond the base' + chr(39) + 's)', 'l2a')))} to {signed(max(v[0] for v in rmall('G local (beyond the base' + chr(39) + 's)', 'l2a')))}", "random-mask.json: G local, L2-ARCTIC, the three seeds (range)")
put("rm.lr.range.l2a", f"{signed(min(v[0] for v in rmall('fine-tuned: local - random', 'l2a')))} to {signed(max(v[0] for v in rmall('fine-tuned: local - random', 'l2a')))}", "random-mask.json: fine-tuned local - random, L2-ARCTIC (range)")
put("rm.fcost.range.l2a", f"{signed(min(v[0] for v in rmall('fine-tuned: random - free', 'l2a')))} to {signed(max(v[0] for v in rmall('fine-tuned: random - free', 'l2a')))}", "random-mask.json: fine-tuned random - free, L2-ARCTIC (range)")
rng_ = lambda field, c: f"{signed(min(v[0] for v in rmall(field, c)))} to {signed(max(v[0] for v in rmall(field, c)))}"
put("rm.rbase.range.l2a", rng_("fine-tuned random - base free", "l2a"), "random-mask.json: fine-tuned, random - base free, L2-ARCTIC (range)")
put("rm.rbase.range.new", rng_("fine-tuned random - base free", "new"), "random-mask.json: fine-tuned, random - base free, new learners (range)")
put("rm.fcost.range.new", rng_("fine-tuned: random - free", "new"), "random-mask.json: fine-tuned random - free, new learners (range)")
put("rm.lcost.range.l2a", rng_("fine-tuned: local - free", "l2a"), "random-mask.json: fine-tuned local - free, L2-ARCTIC (range)")
put("rm.grand.range.new", rng_("G random (beyond the base's)", "new"), "random-mask.json: G random, new learners, the three seeds (range)")
# Share of the fine-tuning loss (base - fine-tuned, L2-ARCTIC) that the random mask gives back to the fine-tuned run: a ratio of point estimates
recov = [RM[r]["L2-ARCTIC"]["fine-tuned: random - free"][0] / (RM[r]["L2-ARCTIC"]["base"][0] - RM[r]["L2-ARCTIC"]["fine-tuned"][0]) for r in RMK.values()]
put("rm.recov.range", f"{round(100 * min(recov))}--{round(100 * max(recov))}\\,\\%", "random-mask.json: fine-tuned (random - free) / (base - fine-tuned), L2-ARCTIC, the three seeds (range, %)")
put("rm.glr.nexcl.l2a",str(sum(above(v) for v in rmall("G local - G random", "l2a"))), "random-mask.json: seeds whose G local - G random interval is above zero, L2-ARCTIC")
put("rm.glr.nexcl.new", str(sum(above(v) for v in rmall("G local - G random", "new"))), "random-mask.json: seeds whose G local - G random interval is above zero, new learners")

# ---- Layers put back (swaps.json) --------------------------------------------------------------------------------------------------
S = load("swaps.json")
for s in S:
    for c, cn in CORPORA.items():
        e = S[s][FT][cn]
        put(f"sw.{s}.{c}", iv(e["share of the loss recovered"], 2), f"swaps.json, {s} / {cn} / share of the loss recovered")
        put(f"sw.{s}.{c}.v", fixed(e["share of the loss recovered"][0], 2), f"swaps.json, {s} / {cn} / share of the loss recovered [0]")
        pdiff(f"sw.{s}.vsbase.{c}", e["variant - base"], f"swaps.json, {s} / {cn} / variant - base")

# ---- Drift of the outputs (drift-kl.json) ------------------------------------------------------------------------------------------
K = load("drift-kl.json"); KR = K["recognizers"]
put("kl.n", str(len(KR)), "drift-kl.json, recognizers (count)")
put("kl.rho", signed(K["spearman with the auc lost"]["learners"], 2), "drift-kl.json, spearman with the auc lost / learners")
put("kl.rho.natives", signed(K["spearman with the auc lost"]["natives"], 2), "drift-kl.json, spearman with the auc lost / natives")
fam = lambda p: [v for k, v in KR.items() if k.startswith(p)]


def span(xs, digits):
    lo, hi = fixed(min(xs), digits), fixed(max(xs), digits)
    return lo if lo == hi else f"{lo} to {hi}"


for key, prefix in (("dict", "k-neutral-cl11"), ("synth", "k-synth-cl11"), ("head", "k-head-cl11"), ("wise", "wise-f1-lpft-0.25"), ("asr", "l-asr")):
    vs = fam(prefix)
    put(f"kl.{key}.kl", span([v["learners"] for v in vs], 2), f"drift-kl.json, {prefix}* / learners")
    put(f"kl.{key}.lost", span([v["auc lost"] for v in vs], 3), f"drift-kl.json, {prefix}* / auc lost")


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i]); r = [0.0] * len(xs); i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for t in range(i, j + 1):
            r[order[t]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b); ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb)); den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else 0.0


def rho_iv(names):
    """Spearman of KL (learners) with AUC lost, and a 95 % interval from 2000 resamplings of the recognizers (seed 0)."""
    kl, lost = [KR[n]["learners"] for n in names], [KR[n]["auc lost"] for n in names]
    g = random.Random(0); boots = []
    for _ in range(2000):
        idx = [g.randrange(len(names)) for _ in names]
        boots.append(spearman([kl[i] for i in idx], [lost[i] for i in idx]))
    boots.sort()
    return [spearman(kl, lost), boots[49], boots[1950]]


ALLK = sorted(KR); BASEK = [n for n in ALLK if not n.startswith("l-asr")]
put("kl.rho.all", div(rho_iv(ALLK), 2), "drift-kl.json: Spearman (learners KL, AUC lost), all recognizers, 2000 resamplings of recognizers")
put("kl.rho.baseenc", div(rho_iv(BASEK), 2), "drift-kl.json: the same, runs from the base's encoder only (l-asr-* left out)")
put("kl.n.baseenc", str(len(BASEK)), "drift-kl.json: recognizers from the base's encoder"); put("kl.n.asr", str(len(ALLK) - len(BASEK)), "drift-kl.json: l-asr-* (count)")
put("kl.n.wise", str(len(fam("wise-"))), "drift-kl.json: wise-* (count)")
put("kl.n.earlier", str(len(fam("f1-")) + len(fam("r1-")) + len(fam("d1-"))), "drift-kl.json: f1-*, r1-*, d1-* (count; earlier rounds)")
put("kl.n.earlier.head", str(sum(1 for k in KR if k.startswith(("f1-", "r1-", "d1-")) and "head" in k)), "drift-kl.json: of those, output layer trained alone (count)")
put("kl.head.lost.v", fixed(KR["k-head-cl11-s0"]["auc lost"]), "drift-kl.json, k-head-cl11-s0 / auc lost")

# ---- Fisher (fisher.json) ----------------------------------------------------------------------------------------------------------
F = load("fisher.json"); OV = F["overlap"]
lay = [g for g in OV if g.isdigit()]
put("fi.ov.min", fixed(min(OV[g]["learners and natives"] for g in lay), 2), "fisher.json, overlap / layers 1-24 / learners and natives, min")
put("fi.ov.max", fixed(max(OV[g]["learners and natives"] for g in lay), 3), "fisher.json, overlap / layers 1-24 / learners and natives, max")
put("fi.ov.other.min", fixed(min(OV[g]["learners and natives"] for g in OV if not g.isdigit()), 2), "fisher.json, overlap / non-transformer groups, min")
halves = [OV[g][h] for g in OV for h in ("learners, two halves", "natives, two halves")]
put("fi.halves.min", fixed(min(halves), 2), "fisher.json, overlap / two halves, min")
DSP = F["displacement"]
quad = lambda r: sum(x["half Fisher-weighted, learners"] for x in DSP[r].values())
put("fi.quad.dict", fixed(quad("k-neutral-cl11-s1"), 4), "fisher.json, displacement / k-neutral-cl11-s1, summed half Fisher-weighted (learners)")
put("fi.kl.dict", fixed(KR["k-neutral-cl11-s1"]["learners"], 2), "drift-kl.json, k-neutral-cl11-s1 / learners")
put("fi.quad.head", fixed(quad("k-head-cl11-s0"), 4), "fisher.json, displacement / k-head-cl11-s0, summed")
put("fi.kl.head", fixed(KR["k-head-cl11-s0"]["learners"], 3), "drift-kl.json, k-head-cl11-s0 / learners")
fac = min(KR[r]["learners"] / quad(r) for r in DSP if r in KR)
put("fi.factor", str(int(fac // 10 * 10)), "drift-kl.json / fisher.json: smallest KL / quadratic form, rounded down to tens")

# ---- Wrong against right, layer by layer (latent-errors.json) ----------------------------------------------------------------------
E = load("latent-errors.json"); LAST = 24
put("le.sounds", str(len(E["sounds"]["units"])), "latent-errors.json, sounds / units (count)")
put("le.wrong", f"{sum(E['sounds']['wrong']):,}".replace(",", "\\,"), "latent-errors.json, sounds / wrong (sum)")
put("le.right", f"{sum(E['sounds']['right']):,}".replace(",", "\\,"), "latent-errors.json, sounds / right (sum)")
b = E["base"]["oracle"]; best = max(range(25), key=lambda i: b[i][0])
put("le.base.0", iv(b[0]), "latent-errors.json, base / oracle [layer 0]")
put("le.base.best", iv(b[best]), f"latent-errors.json, base / oracle [layer {best}]"); put("le.base.bestlayer", str(best), "latent-errors.json, base: layer of largest oracle AUC")
put("le.base.last", iv(b[LAST]), "latent-errors.json, base / oracle [24]")
shuf = [x for k in E if k != "sounds" for x in E[k]["shuffled"]["oracle"]]
put("le.shuf.min", fixed(min(shuf)), "latent-errors.json, all encoders / shuffled / oracle, min"); put("le.shuf.max", fixed(max(shuf)), "latent-errors.json, shuffled oracle, max")
for k, run in (("d0", "k-neutral-cl11-s0"), ("d1", "k-neutral-cl11-s1"), ("d2", "k-neutral-cl11-s2"), ("c0", "k-synth-cl11-s0"), ("timit", "timit-xlsr"), ("us", "x-xlsr-us3-s0")):
    pdiff(f"le.{k}-base", E[run]["minus base"]["oracle"][LAST], f"latent-errors.json, {run} / minus base / oracle [24]")
pdiff("le.d0-base.nat", E["k-neutral-cl11-s0"]["minus base"]["natives"][LAST], "latent-errors.json, k-neutral-cl11-s0 / minus base / natives [24]")
put("le.base.nat.last", fixed(E["base"]["natives"][LAST][0]), "latent-errors.json, base / natives [24] [0]")
pdiff("le.c0-d0", E["k-synth-cl11-s0"]["minus k-neutral-cl11-s0"]["oracle"][LAST], "latent-errors.json, k-synth-cl11-s0 / minus k-neutral-cl11-s0 / oracle [24]")
pdiff("le.timit-us", E["timit-xlsr"]["minus x-xlsr-us3-s0"]["oracle"][LAST], "latent-errors.json, timit-xlsr / minus x-xlsr-us3-s0 / oracle [24]")
for k, run in (("d0", "k-neutral-cl11-s0"), ("c0", "k-synth-cl11-s0"), ("timit", "timit-xlsr")):
    put(f"le.{k}.last", fixed(E[run]["oracle"][LAST][0]), f"latent-errors.json, {run} / oracle [24] [0]")
first_up = next(i for i in range(25) if E["k-neutral-cl11-s0"]["minus base"]["oracle"][i][1] > 0 and all(E["k-neutral-cl11-s0"]["minus base"]["oracle"][j][1] > 0 for j in range(i, 25)))
put("le.d0.fromlayer", str(first_up), "latent-errors.json, k-neutral-cl11-s0 / minus base / oracle: first layer from which every interval is above zero")
# A trained linear probe of each layer, same protocol (latent-probe.json, latent_probe.py, METHODOLOGY.md §4.66)
LP = load("latent-probe.json"); lpb = LP["base"]["probe"]; lpd = LP["k-neutral-cl11-s0"]["minus base"]
put("lp.base.0", iv(lpb[0]), "latent-probe.json, base / probe [layer 0]"); put("lp.base.last", iv(lpb[LAST]), "latent-probe.json, base / probe [24]")
lbest = max(range(25), key=lambda i: lpb[i][0])
put("lp.base.best", iv(lpb[lbest]), f"latent-probe.json, base / probe [layer {lbest}]"); put("lp.base.bestlayer", str(lbest), "latent-probe.json, base: layer of largest probe AUC")
pdiff("lp.d0-base", lpd[LAST], "latent-probe.json, k-neutral-cl11-s0 / minus base [24]")
pdiff("lp.c0-base", LP["k-synth-cl11-s0"]["minus base"][LAST], "latent-probe.json, k-synth-cl11-s0 / minus base [24]")
lshuf = [x for k in ("base", "k-neutral-cl11-s0", "k-synth-cl11-s0") for x in LP[k]["shuffled"]]
put("lp.shuf.min", fixed(min(lshuf)), "latent-probe.json, shuffled, min"); put("lp.shuf.max", fixed(max(lshuf)), "latent-probe.json, shuffled, max")
below_from = next((i for i in range(1, 25) if all(lpd[j][2] < 0 for j in range(i, 25))), None)
put("lp.d0.belowfrom", str(below_from) if below_from is not None else "none", "latent-probe.json, k-neutral-cl11-s0 / minus base: first layer from which every interval is below zero up to 24")
above_from = next((i for i in range(1, 25) if all(lpd[j][1] > 0 for j in range(i, 25))), None)
put("lp.d0.abovefrom", str(above_from) if above_from is not None else "none", "latent-probe.json, k-neutral-cl11-s0 / minus base: first layer from which every interval is above zero up to 24")
lp_ge = sum(lpb[i][0] >= b[i][0] for i in range(8, 25))
put("lp.ge.n", str(lp_ge), "latent-probe.json and latent-errors.json, base: layers 8-24 where the probe's AUC is at least the oracle's")

# ---- A picture of the probe: three sounds in two dimensions (mech-clusters.json, mech_clusters.py) ------------------------------------
MC = load("mech-clusters.json")
put("mc.n", str(MC["setting"]["learners"]), "mech-clusters.json, setting / learners")
for layer in (0, 24):
    lin = [s["panels"][f"{m}|{layer}"]["auc, held-out line"] for s in MC["sounds"] for m in MC["setting"]["models"]]
    put(f"mc.lin{layer}", span(lin, 2), f"mech-clusters.json, every sound and encoder / layer {layer} / auc, held-out line (range)")
put("mc.lin1224", span([s["panels"][f"{m}|{l}"]["auc, held-out line"] for s in MC["sounds"] for m in MC["setting"]["models"] for l in (12, 24)], 2),
    "mech-clusters.json, every sound and encoder / layers 12 and 24 / auc, held-out line (range)")
orc = [s["panels"][f"{m}|24"]["auc, oracle"] for s in MC["sounds"] for m in MC["setting"]["models"]]
put("mc.orc24", span(orc, 2), "mech-clusters.json, every sound and encoder / layer 24 / auc, oracle (range)")

# ---- How far attention reaches from a learner's consonant (mech-attention.json, mech_attention.py; exploratory) --------------------
AT = load("mech-attention.json"); MID = range(8, 16)  # layers 9 to 16
put("att.utts", str(AT["setting"]["utterances"]), "mech-attention.json, setting / utterances")
put("att.pos", f"{AT['setting']['positions']:,}".replace(",", "\\,"), "mech-attention.json, setting / positions (consonants)")
put("att.wrong", str(AT["setting"]["wrong"]), "mech-attention.json, setting / wrong")
mid = [AT["k-neutral-cl11-s0"]["all"]["share beyond 3 frames, minus base"][l][0] for l in MID]
put("att.mid", f"{signed(min(mid))} to {signed(max(mid))}", "mech-attention.json, k-neutral-cl11-s0 / all / share beyond 3 frames, minus base, layers 9-16 (range)")
put("att.base.mid", span([AT["base"]["all"]["share beyond 3 frames"][l][0] for l in MID], 2), "mech-attention.json, base / all / share beyond 3 frames, layers 9-16 (range)")
gap = max(abs(AT[m]["wrong - right, share beyond 3 frames"][l][0]) for m in ("base", "k-neutral-cl11-s0") for l in MID)
put("att.gap", fixed(gap), "mech-attention.json, base and k-neutral-cl11-s0 / wrong - right, share beyond 3 frames, layers 9-16, largest absolute value")

# ---- What flows from far frames: norm-based attention reach (mech-attention-norm.json, mech_attention_norm.py, §4.62) -----------------
AN = load("mech-attention-norm.json"); M16 = 24  # index 24: mean over layers 9-16
for m in ("base", "k-neutral-cl11-s0"):  # check of §4.62: the raw shares reproduce mech-attention.json
    assert all(abs(AN[m]["raw share beyond 3 frames"][l][0] - AT[m]["all"]["share beyond 3 frames"][l][0]) < 0.005 for l in MID), m
assert max(AN["setting"]["rebuilt, largest relative difference"].values()) < 1e-3
mant, expo = f"{max(AN['setting']['rebuilt, largest relative difference'].values()):.0e}".split("e")
put("atn.check", f"${mant}\\times10^{{{int(expo)}}}$", "mech-attention-norm.json, setting / rebuilt, largest relative difference (one digit)")
put("atn.base.raw", iv(AN["base"]["raw share beyond 3 frames"][M16], 2), "mech-attention-norm.json, base / raw share beyond 3 frames / layers 9-16 mean")
put("atn.base.norm", iv(AN["base"]["norm share beyond 3 frames"][M16], 2), "mech-attention-norm.json, base / norm share beyond 3 frames / layers 9-16 mean")
pdiff("atn.base.norm-raw", AN["base"]["norm - raw share beyond 3 frames"][M16], "mech-attention-norm.json, base / norm - raw share beyond 3 frames / layers 9-16 mean")
pdiff("atn.d0-base", AN["k-neutral-cl11-s0"]["norm share beyond 3 frames, minus base"][M16], "mech-attention-norm.json, k-neutral-cl11-s0 / norm share beyond 3 frames, minus base / layers 9-16 mean")
pdiff("atn.d0-base.raw", AN["k-neutral-cl11-s0"]["raw share beyond 3 frames, minus base"][M16], "mech-attention-norm.json, k-neutral-cl11-s0 / raw share beyond 3 frames, minus base / layers 9-16 mean")
ngap = max(abs(AN[m]["wrong - right, norm share beyond 3 frames"][l][0]) for m in ("base", "k-neutral-cl11-s0") for l in MID)
put("atn.gap", fixed(ngap), "mech-attention-norm.json, base and k-neutral-cl11-s0 / wrong - right, norm share beyond 3 frames, layers 9-16, largest absolute value")
# Value zeroing, the whole layer (mech-value-zeroing.json, mech_value_zeroing.py, METHODOLOGY.md §4.65)
VZ = load("mech-value-zeroing.json")
put("vz.base", iv(VZ["base"]["value-zeroing share beyond 3 frames"][M16], 2), "mech-value-zeroing.json, base / value-zeroing share beyond 3 frames / layers 9-16 mean")
put("vz.base.v", fixed(VZ["base"]["value-zeroing share beyond 3 frames"][M16][0], 2), "mech-value-zeroing.json, base / value-zeroing share beyond 3 frames / layers 9-16 mean [0]")
put("vz.d0", iv(VZ["k-neutral-cl11-s0"]["value-zeroing share beyond 3 frames"][M16], 2), "mech-value-zeroing.json, k-neutral-cl11-s0 / value-zeroing share beyond 3 frames / layers 9-16 mean")
pdiff("vz.d0-base", VZ["k-neutral-cl11-s0"]["value-zeroing share beyond 3 frames, minus base"][M16], "mech-value-zeroing.json, k-neutral-cl11-s0 / value-zeroing share beyond 3 frames, minus base / layers 9-16 mean")
pdiff("vz.d0-base4", VZ["k-neutral-cl11-s0"]["value-zeroing share beyond 3 frames, minus base"][M16], "mech-value-zeroing.json, k-neutral-cl11-s0 / value-zeroing share beyond 3 frames, minus base / layers 9-16 mean (4 digits)", 4)
pdiff("vz.group.d0-base",VZ["k-neutral-cl11-s0"]["group score beyond 3 frames, minus base"][M16], "mech-value-zeroing.json, k-neutral-cl11-s0 / group score beyond 3 frames, minus base / layers 9-16 mean", 4)
put("vz.group.base", iv(VZ["base"]["group score beyond 3 frames"][M16], 4), "mech-value-zeroing.json, base / group score beyond 3 frames / layers 9-16 mean")
vgap = max(abs(VZ[m]["wrong - right, value-zeroing share beyond 3 frames"][M16][0]) for m in ("base", "k-neutral-cl11-s0"))
put("vz.gap", fixed(vgap), "mech-value-zeroing.json, base and k-neutral-cl11-s0 / wrong - right, value-zeroing share beyond 3 frames, layers 9-16 mean, larger absolute value")
vchk = max(VZ["setting"]["rebuilt, largest relative difference"].values()); mant, expo = f"{vchk:.0e}".split("e")
put("vz.check", f"${mant}\\times10^{{{int(expo)}}}$", "mech-value-zeroing.json, setting / rebuilt, largest relative difference (one digit)")

# ---- Groups of speakers (latent.json) ----------------------------------------------------------------------------------------------
L = load("latent.json"); PAIR = "english, usa - other learners"
pb = L["base"]["profile"][PAIR]["where they err"]; pbest = max(range(25), key=lambda i: pb[i][0])
put("la.base.best", iv(pb[pbest], 1), f"latent.json, base / profile / {PAIR} / where they err [{pbest}]"); put("la.base.bestlayer", str(pbest), "latent.json, base: layer of largest distance")
put("la.base.last", iv(pb[LAST], 1), f"latent.json, base / profile / {PAIR} / where they err [24]")
nm = L["k-neutral-cl11-s0"]["minus base"][PAIR]
pdiff("la.d0-base.err", nm["where they err"][LAST], f"latent.json, k-neutral-cl11-s0 / minus base / {PAIR} / where they err [24]", 2)
pdiff("la.d0-base.right", nm["where they are right"][LAST], f"latent.json, k-neutral-cl11-s0 / minus base / {PAIR} / where they are right [24]", 2)
pdiff("la.c0-d0.err", L["k-synth-cl11-s0"]["minus k-neutral-cl11-s0"][PAIR]["where they err"][LAST], f"latent.json, k-synth-cl11-s0 / minus k-neutral-cl11-s0 / {PAIR} / where they err [24]", 2)
SHARE = "last layer, share of the largest"
for k, run in (("base", "base"), ("timit", "timit-xlsr"), ("timit2", "timit-xlsr2"), ("us", "x-xlsr-us3-s0"), ("uk", "x-xlsr-cl3-s0"), ("d0", "k-neutral-cl11-s0")):
    put(f"la.share.{k}", iv(L[run][SHARE][PAIR]["where they err"], 2), f"latent.json, {run} / {SHARE} / {PAIR} / where they err")
pdiff("la.share.timit-us", L["timit-xlsr"]["minus x-xlsr-us3-s0"][SHARE][PAIR]["where they err"], f"latent.json, timit-xlsr / minus x-xlsr-us3-s0 / {SHARE} / {PAIR} / where they err", 2)
pdiff("la.share.us-uk", L["x-xlsr-us3-s0"]["minus x-xlsr-cl3-s0"][SHARE][PAIR]["where they err"], f"latent.json, x-xlsr-us3-s0 / minus x-xlsr-cl3-s0 / {SHARE} / {PAIR} / where they err", 2)
KA = L["base"]["known answers"]
put("la.halves.other", f"{signed(min(x['same group'][0] for x in KA['other learners']))} to {signed(max(x['same group'][0] for x in KA['other learners']))}", "latent.json, base / known answers / other learners / same group [0], range over layers")
put("la.halves.french", f"{signed(min(x['same group'][0] for x in KA['french']), 2)} to {signed(max(x['same group'][0] for x in KA['french']), 2)}", "latent.json, base / known answers / french / same group [0], range over layers")
PF = "english, usa - french"; pf = L["base"]["profile"]["england - french"]["reliable"]; fbest = max(range(25), key=lambda i: pf[i][0])
UE = L["base"]["units and errors"][PF][fbest]
pdiff("la.units.rho", UE, f"latent.json, base / units and errors / {PF} [{fbest}] (layer of largest distance)", 2)
put("la.units.layer", str(fbest), f"latent.json, base / profile / {PF}: layer of largest distance")
sp = L["base"]["speakers and errors"]
put("la.spk.french", signed(sp["french"][LAST], 2), "latent.json, base / speakers and errors / french [24]")
put("la.spk.other", signed(sp["other learners"][LAST], 2), "latent.json, base / speakers and errors / other learners [24]")

# ---- The same limit from another encoder (other-encoder.json, METHODOLOGY.md §4.54, one run, predictions written before) ----------
OE = load("other-encoder.json"); OM = OE["minus"]
OK_ = {"lim-free": "limited run - free run", "lim-head": "limited run - output layer only", "free-head": "free run - output layer only",
       "pair-lim": "limited run + free run - limited run", "pair-free": "limited run + free run - free run", "pair-base": "limited run + free run - base",
       "lim-base": "limited run - base", "free-base": "free run - base"}
for k, name in OK_.items():
    for c, cn in CORPORA.items():
        pdiff(f"oe.{k}.{c}", OM[name][cn], f"other-encoder.json, minus / {name} / {cn}")
for k, name in (("free", "free run"), ("lim", "limited run"), ("head", "output layer only"), ("pair", "limited run + free run")):
    for c, cn in CORPORA.items():
        put(f"oea.{k}.{c}", fixed(OE["AUC"][name][cn][0]), f"other-encoder.json, AUC / {name} / {cn} [0]")

# ---- Contrastive score (contrast.json) ---------------------------------------------------------------------------------------------
C = load("contrast.json")
for k, form in (("away", "away from the dictionary"), ("cd", "contradictions less dictionary")):
    a = C[form]["chosen"]; put(f"ct.{k}.a", f"{a:g}", f"contrast.json, {form} / chosen")
    for part, pn in (("dev", "development"), ("held", "held out"), ("new", "new learners")):
        pdiff(f"ct.{k}.{part}", C[form][f"{a:g}" if f"{a:g}" in C[form] else str(a)][pn], f"contrast.json, {form} / {a} / {pn}")
put("ct.away.worst", signed(C["away from the dictionary"]["2.0"]["new learners"][0], 2), "contrast.json, away from the dictionary / 2.0 / new learners [0]")

# ---- Training with the limit (attend.json, logs) -----------------------------------------------------------------------------------
A = load("attend.json"); AM = A["minus"]
AK = {"free-base": "free control - base", "inf-free": "control, limited at inference - free control", "lim-free": "trained with the limit - free control",
      "lim-inf": "trained with the limit - control, limited at inference", "lim-base": "trained with the limit - base", "cl-base": "contradictions, trained with the limit - base",
      "cl-lim": "contradictions, trained with the limit - trained with the limit", "cl-c": "contradictions, trained with the limit - contradictions, free"}
for k, name in AK.items():
    for c, cn in CORPORA.items():
        pdiff(f"at.{k}.{c}", AM[name][cn], f"attend.json, minus / {name} / {cn}")
AA = {"base": "base", "free": "free control", "inf": "control, limited at inference", "lim": "trained with the limit", "c": "contradictions, free", "cl": "contradictions, trained with the limit"}
for k, name in AA.items():
    for c, cn in CORPORA.items():
        put(f"auc.{k}.{c}", fixed(A["AUC"][name][cn][0]), f"attend.json, AUC / {name} / {cn} [0]")
        put(f"auc.{k}.{c}.ci", iv(A["AUC"][name][cn]), f"attend.json, AUC / {name} / {cn}")


def log(run):
    rows = [json.loads(x) for x in (R / "logs" / f"{run}.jsonl").read_text(encoding="utf8").splitlines() if x.strip()]
    return rows


best_per = lambda run: next(r["best_val_per"] for r in log(run) if "best_val_per" in r)
PER = {"oelim": "l-asr-a3m-s0", "oefree": "l-asr-s0", "plain": "k-plain-cl11-s0", "lim": "k-plain-a3m-cl11-s0", "synth": "k-synth-cl11-s0", "cl": "k-synth-a3m-cl11-s0", "dict": "k-neutral-cl11-s0", "mute": "k-mute-cl11-s0", "koel": "m-koel-a3m-cl11-s0"}
for k, run in PER.items():
    put(f"per.{k}", fixed(100 * best_per(run), 1), f"logs/{run}.jsonl, best_val_per")
put("per.base", fixed(100 * next(r["val_per"] for r in log("k-head-cl11-s0") if r.get("epoch") == 0), 1), "logs/k-head-cl11-s0.jsonl, epoch 0 (the base, before any training) / val_per")
put("per.head", fixed(100 * next(r["base_val_per"] for r in log("k-plain-cl11-s0") if "base_val_per" in r), 1), "logs/k-plain-cl11-s0.jsonl, base_val_per (its start: the output layer trained alone)")
put("per.head.lim", fixed(100 * next(r["base_val_per"] for r in log("k-plain-a3m-cl11-s0") if "base_val_per" in r), 1), "logs/k-plain-a3m-cl11-s0.jsonl, base_val_per (the same start, read with the limit)")
hours = next(r["hours"] for r in log("k-plain-cl11-s0") if r.get("split") == "asr")
put("hours", fixed(hours, 1), "logs/k-plain-cl11-s0.jsonl, split asr / hours")
put("val.hours", fixed(next(r["hours"] for r in log("k-plain-cl11-s0") if r.get("split") == "asr-val"), 1), "logs/k-plain-cl11-s0.jsonl, split asr-val / hours")
put("val.utts", str(next(r["utterances"] for r in log("k-plain-cl11-s0") if r.get("split") == "asr-val")), "logs/k-plain-cl11-s0.jsonl, split asr-val / utterances")

# ---- Another start (koel-start.json) ---------------------------------------------------------------------------------------------
KS = load("koel-start.json"); KN = {"new": "972 new learners", "fr": "43 French"}
for k, name in (("kb", "Koel Labs - base"), ("kk", "limit, from Koel Labs - limit, from the base"), ("ko", "limit, from Koel Labs - Koel Labs"), ("kbase", "limit, from Koel Labs - base")):
    for c, cn in KN.items():
        pdiff(f"ks.{k}.{c}", KS["minus"][name][cn], f"koel-start.json, minus / {name} / {cn}")

# ---- Removals (mute.json) ------------------------------------------------------------------------------------------------------------
M = load("mute.json")
for k, name in (("mc", "contradictions with removals - contradictions"), ("mb", "contradictions with removals - base")):
    for c, cn in CORPORA.items():
        pdiff(f"mu.{k}.{c}", M["minus"][name][cn], f"mute.json, minus / {name} / {cn}")

# ---- Every unit (all-units.json) -----------------------------------------------------------------------------------------------------
U = load("all-units.json")
pdiff("au.all", U["new learners"]["all"]["dictionary - base"], "all-units.json, new learners / all / dictionary - base")
pdiff("au.excl", U["new learners"]["excluded"]["dictionary - base"], "all-units.json, new learners / excluded / dictionary - base")
pdiff("au.timit.all", U["new learners"]["all"]["base + timit - base"], "all-units.json, new learners / all / base + timit - base")
put("au.n.all", str(U["units"]["all"]), "all-units.json, units / all"); put("au.n.rel", str(U["units"]["reliable"]), "all-units.json, units / reliable"); put("au.n.excl", str(U["units"]["excluded"]), "all-units.json, units / excluded")

# ---- Silence probe (silence/*.json): shares, and intervals over speakers ---------------------------------------------------------------
SIL = {"base": "base", "dict": "k-neutral-cl11-s0", "plain": "k-plain-cl11-s0", "synth": "k-synth-cl11-s0", "timit": "timit-xlsr", "us": "x-xlsr-us3-s0", "uk": "x-xlsr-cl3-s0",
       "lim": "k-plain-a3m-cl11-s0@a3-9-16", "cl": "k-synth-a3m-cl11-s0@a3-9-16", "mute": "k-mute-cl11-s0", "koel": "koel", "koellim": "m-koel-a3m-cl11-s0@a3-9-16"}
SD = {k: load(f"silence/{f}.json") for k, f in SIL.items()}
SPK = sorted(SD["base"]); assert all(sorted(v) == SPK for v in SD.values())
rng = random.Random(0); DRAWS = [[rng.choice(SPK) for _ in SPK] for _ in range(2000)]
tot = lambda d, field, s: sum(d[x][field] for x in s)
kept = lambda d, s: tot(d, "written both times", s) / tot(d, "written when heard", s)
ci = lambda xs: (sorted(xs)[49], sorted(xs)[1950])
put("si.speakers", str(len(SPK)), "silence/*.json, speakers"); put("si.sounds", f"{tot(SD['base'], 'silenced', SPK):,}".replace(",", "\\,"), "silence/base.json, silenced (sum)")
put("si.n.uk", str(sum(SD["base"][x]["group"] == "uk" for x in SPK)), "silence/base.json, group uk (count)"); put("si.n.usa", str(sum(SD["base"][x]["group"] != "uk" for x in SPK)), "silence/base.json, other groups (count)")
SUM = {}
for k, d in SD.items():
    v = kept(d, SPK); lo, hi = ci([kept(d, s) for s in DRAWS])
    SUM[k] = {"kept": [v, lo, hi], "heard": tot(d, "written when heard", SPK) / tot(d, "silenced", SPK), "silenced": tot(d, "written when silenced", SPK) / tot(d, "silenced", SPK)}
    put(f"si.{k}", iv(SUM[k]["kept"]), f"silence/{SIL[k]}.json: written both times / written when heard, 2000 draws of speakers")
    put(f"si.{k}.v", fixed(v), f"silence/{SIL[k]}.json: kept [0]")
    put(f"si.{k}.heard", fixed(SUM[k]["heard"], 2), f"silence/{SIL[k]}.json: written when heard / silenced")
    put(f"si.{k}.sil", fixed(SUM[k]["silenced"], 2), f"silence/{SIL[k]}.json: written when silenced / silenced")
SDIFF = {}
for a, bb in (("dict", "base"), ("plain", "base"), ("synth", "dict"), ("lim", "base"), ("lim", "plain"), ("koel", "base"), ("timit", "us"), ("timit", "uk")):
    xs = [kept(SD[a], s) - kept(SD[bb], s) for s in DRAWS]; v = [kept(SD[a], SPK) - kept(SD[bb], SPK), *ci(xs)]
    SDIFF[f"{a}-{bb}"] = v
    pdiff(f"si.{a}-{bb}", v, f"silence/: kept, {SIL[a]} - {SIL[bb]}, paired over the same draws")
(G / "silence.json").write_text(json.dumps(SUM, indent=1), encoding="utf8")

# ---- The private synthetic set (synthanglish.json): secondary, not reproducible ---------------------------------------------------------
SY = load("synthanglish.json")["recognizers"]
for k, name in (("base", "base"), ("dict", "dictionary labels"), ("synth", "contradictions"), ("plain", "free control"), ("lim", "trained with the limit"),
                ("cl", "contradictions, trained with the limit"), ("mute", "contradictions with removals"), ("timit", "TIMIT recognizer"),
                ("readfree", "limited run, read free"), ("two", "its two readings"), ("pair", "limited run + free run")):
    put(f"sy.{k}", iv(SY[name]["asked errors flagged"], 2), f"synthanglish.json, {name} / asked errors flagged")
put("sy.changes", str(SY["base"]["asked errors flagged"][3]), "synthanglish.json, base / asked errors flagged [3] (changed sounds)")
paired = [v["paired, all changes"][0] for v in SY.values()]
put("sy.paired.min", fixed(min(paired), 2), "synthanglish.json, paired, all changes, min"); put("sy.paired.max", fixed(max(paired), 2), "synthanglish.json, paired, max")

# ---- The synthetic bench under degradation (synth-degraded.json, synth_degraded.py, §4.56) ------------------------------------------
SDG = load("synth-degraded.json")
for c in SDG:
    pdiff(f"sd.{c}", SDG[c]["limited run - free run"], f"synth-degraded.json, {c} / limited run - free run")

# ---- Two readings and their fusion (two-readings.json, §4.53) ------------------------------------------------------------------------
TR = load("two-readings.json"); TM = TR["minus"]
TK = {"readfree-lim": "limited run, read free - limited run", "two-lim": "its two readings - limited run", "pair-lim": "limited run + free run - limited run",
      "pair-free": "limited run + free run - free run", "pair-base": "limited run + free run - base", "two-base": "its two readings - base",
      "seeds-free": "two free seeds - free run", "pair-seeds": "limited run + free run - two free seeds", "seeds-base": "two free seeds - base"}
for k, name in TK.items():
    for c, cn in CORPORA.items():
        pdiff(f"tr.{k}.{c}", TM[name][cn], f"two-readings.json, minus / {name} / {cn}")
TA = {"base": "base", "free": "free run", "lim": "limited run", "readfree": "limited run, read free", "two": "its two readings", "pair": "limited run + free run", "seeds": "two free seeds"}
for k, name in TA.items():
    for c, cn in CORPORA.items():
        put(f"tra.{k}.{c}", fixed(TR["AUC"][name][cn][0]), f"two-readings.json, AUC / {name} / {cn} [0]")
# The same pair from the seed-1 runs (two-readings-s1.json, §4.53's confirmation)
T1 = load("two-readings-s1.json"); T1M = T1["minus"]
for k, name in (("pair-base", "limited run + free run - base"), ("pair-lim", "limited run + free run - limited run"), ("pair-free", "limited run + free run - free run")):
    for c, cn in CORPORA.items():
        pdiff(f"t1.{k}.{c}", T1M[name][cn], f"two-readings-s1.json, minus / {name} / {cn}")
for k, name in (("free", "free run"), ("lim", "limited run"), ("pair", "limited run + free run")):
    for c, cn in CORPORA.items():
        put(f"t1a.{k}.{c}", fixed(T1["AUC"][name][cn][0]), f"two-readings-s1.json, AUC / {name} / {cn} [0]")
put("per.cl1", fixed(100 * best_per("k-synth-a3m-cl11-s1"), 1), "logs/k-synth-a3m-cl11-s1.jsonl, best_val_per")
# Second control: the output layer trained alone, and the base, each averaged with the free run (head-control.json)
H = load("head-control.json"); HM = H["minus"]
HK = {"head-base": "output layer only - base", "lim-head": "limited run - output layer only", "hpair-base": "output layer only + free run - base",
      "pair-hpair": "limited run + free run - output layer only + free run", "bpair-base": "base + free run - base", "pair-bpair": "limited run + free run - base + free run"}
for k, name in HK.items():
    for c, cn in CORPORA.items():
        pdiff(f"hc.{k}.{c}", HM[name][cn], f"head-control.json, minus / {name} / {cn}")
for k, name in (("head", "output layer only"), ("hpair", "output layer only + free run"), ("bpair", "base + free run")):
    for c, cn in CORPORA.items():
        put(f"hca.{k}.{c}", fixed(H["AUC"][name][cn][0]), f"head-control.json, AUC / {name} / {cn} [0]")
# The limited runs against the output-layer-only run, whose native PER they match (limit-head.json, limit_head_eval.py; descriptive, after the numbers)
LH = load("limit-head.json")["minus"]
for k, name in (("lim-head", "trained with the limit - output layer only"), ("cl-head", "contradictions, trained with the limit - output layer only")):
    for c, cn in CORPORA.items():
        pdiff(f"lh.{k}.{c}", LH[name][cn], f"limit-head.json, minus / {name} / {cn}")
assert all(abs(LH["contradictions, trained with the limit - output layer only"][cn][i] - HM[HK["lim-head"]][cn][i]) < 1e-4 for cn in CORPORA.values() for i in range(3)), "limit-head.json does not reproduce head-control.json"
# Maximum-entropy CTC on the dictionary-label recipe (entropy.json, copied from paper/results, METHODOLOGY.md §4.69, the companion's run)
EN = load("entropy.json")["minus"]
for k, cn in (("new", "new learners"), ("l2a", "L2-ARCTIC (24)")):
    pdiff(f"en.ent-dict.{k}", EN[cn]["paper's score"]["entropy - dictionary"], f"entropy.json, minus / {cn} / paper's score / entropy - dictionary (3 seeds)")
    pdiff(f"en.ent-base.{k}", EN[cn]["paper's score"]["entropy - base"], f"entropy.json, minus / {cn} / paper's score / entropy - base")
put("sy.head", iv(SY["output layer only"]["asked errors flagged"], 2), "synthanglish.json, output layer only / asked errors flagged")
TROWS = [("Base", "tra.base"), ("Free run (contradictions)", "tra.free"), ("Limited run (contradictions and limit)", "tra.lim"), ("Output layer trained alone", "hca.head"),
         ("Limited run, read without its limit", "tra.readfree")]
FROWS = [("Limited run + free run", "tra.pair"), ("\\quad the same, seed 1", "t1a.pair"), ("Output layer alone + free run", "hca.hpair"), ("Base + free run", "hca.bpair"),
         ("Its two readings", "tra.two"), ("Two free runs (seeds 0, 1)", "tra.seeds")]
DROWS = [("Limited + free $-$ base", "tr.pair-base"), ("\\quad the same, seed 1", "t1.pair-base"), ("Limited + free $-$ limited run", "tr.pair-lim"),
         ("Two readings $-$ base", "tr.two-base"), ("Two free runs $-$ one free run", "tr.seeds-free"), ("Limited + free $-$ two free runs", "tr.pair-seeds"),
         ("Output layer alone + free $-$ base", "hc.hpair-base"), ("Base + free $-$ base", "hc.bpair-base"),
         ("Limited + free $-$ output layer alone + free", "hc.pair-hpair"), ("Limited + free $-$ base + free", "hc.pair-bpair")]
(G / "tab-fusion.tex").write_text("\n".join([
    r"\begin{tabular}{@{}lrr@{}}", r"\toprule", r"System & L2-ARCTIC & 972 learners \\", r"\midrule",
    *[f"{lab} & \\val{{{k}.l2a}} & \\val{{{k}.new}}" + r" \\" for lab, k in TROWS], r"\midrule",
    r"\multicolumn{3}{@{}l}{\emph{Means of two scores}} \\",
    *[f"{lab} & \\val{{{k}.l2a}} & \\val{{{k}.new}}" + r" \\" for lab, k in FROWS], r"\midrule",
    r"\multicolumn{3}{@{}l}{\emph{Paired differences}} \\",
    *[f"{lab} & \\val{{{k}.l2a}} & \\val{{{k}.new}}" + r" \\" for lab, k in DROWS],
    r"\bottomrule", r"\end{tabular}", ""]), encoding="utf8")

# ---- Predictions recorded before each measurement (outcomes computed) ------------------------------------------------------------------
HELD = lambda ok: "held" if ok else r"\textbf{failed}"
P = {}
P["p42a"] = K["spearman with the auc lost"]["learners"] >= 0.5
P["p42b"] = min(OV[g]["learners and natives"] for g in lay) > 0.9
P["p42check"] = fac <= 3
w17 = W["12-17-24"]
P["p43a"] = all(abs(w17["base"][cn]["limited - free"][0]) < 0.01 for cn in CORPORA.values())
P["p43b"] = above(w17[FT]["new learners"]["gain of the limit, beyond the base's"])
conf = lambda run: all(above(W["3-9-16"][run][cn]["gain of the limit, beyond the base's"]) for cn in CORPORA.values()) and abs(W["3-9-16"][run]["L2-ARCTIC"]["limited - base, free"][0]) <= 0.01
P["p43cd"] = conf("k-neutral-cl11-s1") and conf("k-neutral-cl11-s2")
P["p43cc"] = all(above(W["3-9-16"]["k-synth-cl11-s0"][cn]["gain of the limit, beyond the base's"]) for cn in CORPORA.values())
P["p44a"] = all(x[0] > 0.5 for x in b) and 13 <= best <= 24
P["p44b"] = below(E["k-neutral-cl11-s0"]["minus base"]["oracle"][LAST])
P["p44c"] = above(E["k-synth-cl11-s0"]["minus k-neutral-cl11-s0"]["oracle"][LAST])
OUT_AUC = {"base": W["3-9-16"]["base"]["L2-ARCTIC"]["free"][0], "dict": W["3-9-16"][FT]["L2-ARCTIC"]["free"][0], "synth": W["3-9-16"]["k-synth-cl11-s0"]["L2-ARCTIC"]["free"][0]}
out_order = sorted(OUT_AUC, key=OUT_AUC.get)
lat_order = sorted(("base", "dict", "synth"), key=lambda k: {"base": b[LAST][0], "dict": E["k-neutral-cl11-s0"]["oracle"][LAST][0], "synth": E["k-synth-cl11-s0"]["oracle"][LAST][0]}[k])
P["p44d"] = out_order == lat_order
dev = lambda f: C[f][f"{C[f]['chosen']:g}"]
P["p45"] = all(dev(f)["development"][0] >= 0.005 and above(dev(f)["held out"]) and above(dev(f)["new learners"]) for f in ("away from the dictionary", "contradictions less dictionary"))
P["p46a"] = all(S["25-25h"][FT][cn]["share of the loss recovered"][0] < 1 / 3 for cn in CORPORA.values())
P["p46b"] = all(S["17-24h"][FT][cn]["share of the loss recovered"][0] > 0.5 and S["1-8"][FT][cn]["share of the loss recovered"][0] < 0.2 for cn in CORPORA.values())
P["p46c"] = not any(above(S[s][FT][cn]["variant - base"]) for s in S for cn in CORPORA.values())
P["p49a"] = best_per("k-plain-a3m-cl11-s0") < 0.09
P["p49b"] = AM[AK["lim-free"]]["new learners"][0] >= 0.015 and above(AM[AK["lim-free"]]["new learners"])
P["p49c"] = abs(AM[AK["lim-base"]]["L2-ARCTIC"][0]) <= 0.01
P["p49d"] = not above(AM[AK["lim-base"]]["new learners"])
P["p49e"] = all(not below(AM[AK["cl-base"]][cn]) for cn in CORPORA.values())
P["p49f"] = best_per("k-synth-a3m-cl11-s0") < 0.13
P["p50a"] = above(SDIFF["dict-base"])
P["p50b"] = SDIFF["synth-dict"][2] < 0
P["p50c"] = below(SDIFF["timit-us"]) and below(SDIFF["timit-uk"])
P["p51a"] = above(KS["minus"]["Koel Labs - base"]["972 new learners"])
P["p51b"] = above(KS["minus"]["limit, from Koel Labs - limit, from the base"]["972 new learners"])
P["p51c"] = KS["minus"]["limit, from Koel Labs - Koel Labs"]["972 new learners"][0] > -0.02
P["p51d"] = abs(best_per("m-koel-a3m-cl11-s0") - best_per("k-plain-a3m-cl11-s0")) <= 0.015
P["p51e"] = SDIFF["koel-base"][2] < 0
P["p52a"] = best_per("k-mute-cl11-s0") < 0.08
P["p52b"] = above(M["minus"]["contradictions with removals - contradictions"]["L2-ARCTIC"])
P["p52c"] = not below(M["minus"]["contradictions with removals - contradictions"]["new learners"])
P["p52d"] = SY["contradictions with removals"]["asked errors flagged"][1] > SY["contradictions"]["asked errors flagged"][2]
P["p53a"] = below(TM[TK["readfree-lim"]]["L2-ARCTIC"])
P["p53b"] = all(not below(TM[TK["pair-lim"]][cn]) for cn in CORPORA.values())
P["p53c"] = SY["limited run + free run"]["asked errors flagged"][1] > SY["contradictions"]["asked errors flagged"][2]  # the private-set half only
P["p53ctl"] = all(TM[TK["seeds-free"]][cn][0] < TM[TK["pair-free"]][cn][0] and above(TM[TK["pair-seeds"]][cn]) for cn in CORPORA.values())
P["p53s1"] = all(T1M["limited run + free run - base"][cn][0] > 0 and above(T1M["limited run + free run - limited run"][cn]) and above(T1M["limited run + free run - free run"][cn]) for cn in CORPORA.values())
P["p53head"] = SY["contradictions, trained with the limit"]["asked errors flagged"][1] > SY["output layer only"]["asked errors flagged"][2] or any(above(HM[HK["pair-hpair"]][cn]) for cn in CORPORA.values())
P["p54a"] = above(OM["limited run - free run"]["L2-ARCTIC"])
P["p54b"] = not below(OM["limited run - free run"]["new learners"])
P["p54c"] = all(above(OM[n][cn]) for n in ("limited run + free run - limited run", "limited run + free run - free run") for cn in CORPORA.values())
P["p54d"] = best_per("l-asr-a3m-s0") > best_per("l-asr-s0")
put("p54c.part", "above the free half on both corpora and the limited half on the new learners, not the limited half on L2-ARCTIC"
    if all(above(OM["limited run + free run - free run"][cn]) for cn in CORPORA.values()) and above(OM["limited run + free run - limited run"]["new learners"])
    and not above(OM["limited run + free run - limited run"]["L2-ARCTIC"]) else "see the result file", "other-encoder.json: which halves the pair is above")
la3 = L["k-neutral-cl11-s0"]["minus base"][PAIR]
pf = L["base"]["profile"]["england - french"]["reliable"]; top = max(range(len(pf)), key=lambda i: pf[i][0])
near = [n for _, n in sorted((v, n) for v, n in zip(L["base"]["map"][top][L["base"]["group names"].index("french")], L["base"]["group names"]) if n != "french")[:4]]
P["p40a"] = any(x[1] > 0 for x in pf) and 8 <= top <= 20 and len({"spanish", "portuguese", "italian"} & set(near)) >= 2
put("p40a.top", str(top), "latent.json, base / profile / england - french / reliable: layer of largest distance")
put("p40a.near", ", ".join(n.capitalize() for n in near[:3]), "latent.json, base / map at that layer: the three groups nearest to French")
P["p40b"] = UE[0] >= 0.3
P["p40c"] = below(la3["where they err"][LAST])
P["p40d"] = above(L["k-synth-cl11-s0"]["minus k-neutral-cl11-s0"][PAIR]["where they err"][LAST])
P["p40e"] = above(L["timit-xlsr"]["minus x-xlsr-us3-s0"][SHARE][PAIR]["where they err"])
P["p47a"] = below(U["new learners"]["all"]["dictionary - base"])
P["p47b"] = above(U["new learners"]["excluded"]["dictionary - base"])
P["p47c"] = above(U["new learners"]["all"]["base + timit - base"])
P["p56a"] = abs(SDG["clean"]["limited run - free run"][0] - 0.21) < 0.01
P["p56b"] = sum(SDG[c]["limited run - free run"][0] <= 0.10 for c in ("phone", "room", "babble")) >= 2
P["p63a"] = all(v[0] < -0.02 and below(v) for c in CORPORA for v in rmall("base: random - free", c))
P["p63b"] = all(above(v) for v in rmall("G local - G random", "l2a"))
P["p63c"] = all(above(v) for c in CORPORA for v in rmall("fine-tuned: local - random", c))
P["p63d"] = sum(v[0] > 0 for v in rmall("G random (beyond the base's)", "l2a")) >= 2
P["p66a"] = lp_ge == 17
P["p66b"] = all(0.47 <= x <= 0.53 for x in lshuf)
P["p66c"] = below(lpd[LAST]) and not any(below(lpd[i]) for i in range(1, 9))
P["p66d"] = below_from is not None and 9 <= below_from <= 24
P["p65a"] = VZ["k-neutral-cl11-s0"]["value-zeroing share beyond 3 frames, minus base"][M16][0] >= 0.01 and above(VZ["k-neutral-cl11-s0"]["value-zeroing share beyond 3 frames, minus base"][M16])
P["p65b"] = above(VZ["k-neutral-cl11-s0"]["group score beyond 3 frames, minus base"][M16])
P["p65c"] = vgap <= 0.01
P["p62a"] =below(AN["base"]["norm - raw share beyond 3 frames"][M16])
P["p62b"] = AN["k-neutral-cl11-s0"]["norm share beyond 3 frames, minus base"][M16][0] >= 0.01 and above(AN["k-neutral-cl11-s0"]["norm share beyond 3 frames, minus base"][M16])
P["p62c"] = ngap <= 0.01
P["p56c"] = all(SDG[c]["base"][0] < min(SDG[c]["free run"][0], SDG[c]["limited run"][0]) for c in SDG)
put("sd.base.range", span([SDG[c]["base"][0] for c in SDG], 2), "synth-degraded.json, every condition / base (range)")
put("sd.runs.min", fixed(min(min(SDG[c]["free run"][0], SDG[c]["limited run"][0]) for c in SDG), 2), "synth-degraded.json, every condition / lowest of the two runs")
NOT_READ = ["p42c"]  # §4.42 prediction C: the Fisher-weighted displacement, not read because the approximation check failed (rule written before)
put("p42c", "not read", "§4.42: the quadratic form is not read when the approximation check fails")
put("pred.notread", str(len(NOT_READ)), "count of predictions not read by a rule written before")
for k, ok in P.items():
    put(k, HELD(ok), "computed from the values of the predictions table")
put("p40c.also", "also where they are right" if below(la3["where they are right"][LAST]) else "not where they are right", "latent.json: is the same fall established where learners are right?")
put("pred.n", str(len(P)), "count of predictions"); put("pred.failed", str(sum(not v for v in P.values())), "count of failed predictions")
# What the text says about each interval; the build stops if the numbers no longer say it.
CLAIMS = [(AN["k-neutral-cl11-s0"]["norm share beyond 3 frames, minus base"][M16], "below"), (AN["base"]["norm - raw share beyond 3 frames"][M16], "below"), (AM[AK["lim-free"]]["new learners"], "above"), (AM[AK["lim-base"]]["new learners"], "below"), (AM[AK["lim-base"]]["L2-ARCTIC"], "zero"),
          (AM[AK["cl-base"]]["L2-ARCTIC"], "zero"), (AM[AK["cl-base"]]["new learners"], "zero"), (AM[AK["inf-free"]]["new learners"], "zero"), (AM[AK["inf-free"]]["L2-ARCTIC"], "above"),
          (W["3-9-16"]["k-synth-cl11-s0"]["new learners"]["gain of the limit, beyond the base's"], "zero"), (E["k-neutral-cl11-s0"]["minus base"]["oracle"][LAST], "above"),
          (E["timit-xlsr"]["minus x-xlsr-us3-s0"]["oracle"][LAST], "zero"), (M["minus"]["contradictions with removals - contradictions"]["new learners"], "below"),
          (KS["minus"]["Koel Labs - base"]["972 new learners"], "zero"), (S["25-25h"][FT]["L2-ARCTIC"]["share of the loss recovered"], "above"), (S["25-25h"][FT]["new learners"]["share of the loss recovered"], "zero")]
CLAIMS += [(TM[TK["pair-base"]][cn], "above") for cn in CORPORA.values()] + [(TM[TK["two-base"]][cn], "zero") for cn in CORPORA.values()]
CLAIMS += [(TM[TK["pair-seeds"]][cn], "above") for cn in CORPORA.values()] + [(TM[TK["seeds-free"]]["L2-ARCTIC"], "zero")]
CLAIMS += [(T1M["limited run + free run - base"][cn], "above") for cn in CORPORA.values()]
CLAIMS += [(HM[HK["pair-hpair"]]["L2-ARCTIC"], "above"), (HM[HK["pair-hpair"]]["new learners"], "zero"), (HM[HK["pair-bpair"]]["L2-ARCTIC"], "above"),
           (HM[HK["pair-bpair"]]["new learners"], "zero"), (HM[HK["bpair-base"]]["new learners"], "above"), (HM[HK["bpair-base"]]["L2-ARCTIC"], "zero"),
           (HM[HK["hpair-base"]]["L2-ARCTIC"], "zero"), (HM[HK["hpair-base"]]["new learners"], "zero"), (HM[HK["lim-head"]]["L2-ARCTIC"], "above"),
           (HM[HK["lim-head"]]["new learners"], "zero")]
assert SY["contradictions, trained with the limit"]["asked errors flagged"][1] > SY["output layer only"]["asked errors flagged"][2], "!! the text says the private-set intervals are apart"
CLAIMS += [(OM["limited run - free run"]["L2-ARCTIC"], "above"), (OM["limited run - free run"]["new learners"], "zero"),
           (OM["limited run + free run - limited run"]["L2-ARCTIC"], "zero")] + [(OM[n][cn], "zero") for n in ("limited run - base", "limited run + free run - base") for cn in CORPORA.values()]
CLAIMS += [(OM["limited run + free run - free run"][cn], "above") for cn in CORPORA.values()]
CLAIMS += [(LH["trained with the limit - output layer only"]["L2-ARCTIC"], "zero"), (LH["contradictions, trained with the limit - output layer only"]["L2-ARCTIC"], "above"),
           (LH["contradictions, trained with the limit - output layer only"]["new learners"], "zero"), (EN["new learners"]["paper's score"]["entropy - dictionary"], "below"),
           (AM[AK["lim-inf"]]["L2-ARCTIC"], "zero")]
for v, what in CLAIMS:
    assert {"above": above, "below": below, "zero": holds_zero}[what](v), f"!! the text says {v} is {what}"

# ---- Tables --------------------------------------------------------------------------------------------------------------------------
V = lambda key: r"\val{" + key + "}"
WNAME = {"12-17-24": "17--24, $k=12$", "12-9-16": "9--16, $k=12$", "12-1-8": "1--8, $k=12$", "12-1-24": "1--24, $k=12$", "3-17-24": "17--24, $k=3$", "3-9-16": "9--16, $k=3$", "3-1-8": "1--8, $k=3$", "3-1-24": "1--24, $k=3$"}
(G / "tab-windows.tex").write_text("\n".join([
    r"\begin{tabular}{@{}lrrllrrll@{}}", r"\toprule",
    r" & \multicolumn{4}{c}{L2-ARCTIC} & \multicolumn{4}{c}{972 learners} \\", r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
    r"Layers limited & Base & FT & Beyond the base's & FT $-$ untouched base & Base & FT & Beyond the base's & FT $-$ untouched base \\", r"\midrule",
    *[f"{WNAME[s]} & {V(f'w.{s}.base.l2a')} & {V(f'w.{s}.ft.l2a.v')} & {V(f'w.{s}.beyond.l2a')} & {V(f'w.{s}.vsbase.l2a' if s == '3-9-16' else f'w.{s}.vsbase.l2a.v')} & {V(f'w.{s}.base.new')} & {V(f'w.{s}.ft.new.v')} & {V(f'w.{s}.beyond.new')} & {V(f'w.{s}.vsbase.new.v')}" + r" \\" for s in SETTINGS],
    r"\midrule", r"\multicolumn{9}{@{}l}{\emph{Layers 9--16, $k=3$, other runs}} \\",
    *[f"{SEEDNAME[k]} & & {V(f'm.{k}.ft.l2a.v')} & {V(f'm.{k}.beyond.l2a')} & {V(f'm.{k}.vsbase.l2a')} & & {V(f'm.{k}.ft.new.v')} & {V(f'm.{k}.beyond.new')} & {V(f'm.{k}.vsbase.new.v')}" + r" \\" for k in ("d1", "d2", "c0")],
    r"\bottomrule", r"\end{tabular}", ""]), encoding="utf8")
SWNAME = {"25-25h": "Output layer and final normalisation", "17-24": "Layers 17--24 (fine-tuned output layer kept)", "17-24h": "Layers 17--24 and output layer", "9-16": "Layers 9--16", "1-8": "Layers 1--8"}
(G / "tab-swaps.tex").write_text("\n".join([
    r"\begin{tabular}{@{}lll@{}}", r"\toprule", r"Taken from the base & L2-ARCTIC & 972 learners \\", r"\midrule",
    *[f"{SWNAME[s]} & {V(f'sw.{s}.l2a')} & {V(f'sw.{s}.new')}" + r" \\" for s in S], r"\bottomrule", r"\end{tabular}", ""]), encoding="utf8")
ROWS = [("No-splice control $-$ base", "free-base"), ("Control limited at inference $-$ no-splice control", "inf-free"), ("Trained with the limit $-$ no-splice control", "lim-free"),
        ("Trained with the limit $-$ control limited at inference", "lim-inf"), ("Trained with the limit $-$ base", "lim-base"),
        ("Contradictions and limit $-$ base", "cl-base"), ("Contradictions and limit $-$ limit alone", "cl-lim"), ("Contradictions and limit $-$ contradictions without it", "cl-c")]
(G / "tab-attend.tex").write_text("\n".join([
    r"\begin{tabular}{@{}lll@{}}", r"\toprule", r"Difference of AUC & L2-ARCTIC & 972 learners \\", r"\midrule",
    *[f"{lab} & {V(f'at.{k}.l2a')} & {V(f'at.{k}.new')}" + r" \\" for lab, k in ROWS], r"\bottomrule", r"\end{tabular}", ""]), encoding="utf8")
SROWS = [("Base", "base"), ("Dictionary labels", "dict"), ("No-splice control", "plain"), ("Contradictions", "synth"), ("Trained with the limit", "lim"),
         ("Contradictions and limit", "cl"), ("Contradictions with removals$^\\ast$", "mute"),
         ("TIMIT recognizer (hand labels)", "timit"), ("Its encoder, American dictionary labels", "us"), ("Its encoder, British dictionary labels", "uk"),
         ("Koel Labs' recognizer", "koel"), ("The limit, from Koel Labs' encoder", "koellim")]
(G / "tab-silence.tex").write_text("\n".join([
    r"\begin{tabular}{@{}lrrl@{}}", r"\toprule", r"Recognizer & Written, heard & Written, silenced & Kept \\", r"\midrule",
    *[f"{lab} & {V(f'si.{k}.heard')} & {V(f'si.{k}.sil')} & {V(f'si.{k}')}" + r" \\" for lab, k in SROWS], r"\bottomrule", r"\end{tabular}", ""]), encoding="utf8")

# Absolute values of signed scalars, for sentences that already say the direction (« loses 0.031 »).
for k, (v, src) in list(VALUES.items()):
    m = re.fullmatch(r"\$[-+]\$([0-9.]+)", v)
    if m:
        VALUES[k + ".abs"] = (m.group(1), src + " (absolute value)")

