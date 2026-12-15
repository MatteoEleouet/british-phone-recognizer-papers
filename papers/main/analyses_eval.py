# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED (2026-12-15, supervised run q0159, 58 s, not stopped by the watchdog): AUCs (StrataGPU), alignments (align_many), shares and curves on CUDA.
"""Descriptive analyses added for the merged paper (paper_main), from the scores and greedy outputs already cached by
paper/second_opinion.py; no recognizer is run. Writes paper_main/results/analyses.json, read by make_tables.py and
make_figures.py. Every analysis here was chosen after all the results it describes were known: it is exploratory.

1. « classes »: the phone-stratified AUC of the base, the dictionary-label fine-tuning (three seeds) and the contradictions
   (three seeds), alone, and of the base with the TIMIT recognizer, restricted to phone classes (θ, ð, h, ɹ, other consonants,
   vowels) and, on the Archive, to error types (an error is a substitution when the transcription aligns another sound with the
   unit, a deletion when it aligns none; the correct productions of each phone are kept whole). 95 % intervals over the 2000
   draws of second_opinion.py's test sets (speakers x words or prompts, seeds resampled).
2. « written »: at the 972 new learners' errors (reliable places), the share where the greedy output writes the dictionary phone,
   the phone heard, or something else, per recognizer and per class; the 3 x 3 cross-table of base against the dictionary-label
   fine-tuning (seed 0) and against the TIMIT recognizer; and eight errors drawn at random (seed 0) among the single-segment
   substitutions, with what each recognizer wrote there.
3. « natives »: an operating curve that needs no annotated learner: a single threshold per recognizer set so that a given share
   of the 14 England natives' correct productions (reliable units) is flagged, and the shares of the new learners' errors and
   of their correct productions above it. 95 % intervals over 1000 draws of natives and of learners (seed 0); three-seed arms are the mean of the seeds' curves.

On the GPU: the AUCs of every draw (gpu_bootstrap.StrataGPU through second_opinion.stratified), the alignments (align_many), the
shares over draws (second_opinion.written_shares), the thresholds and the curves (torch on CUDA).

Usage: RESULTS_DIR=<papers/main/results> CACHE_DIR=<papers/v1/data/scores> ./gpuq.sh submit -- papers/main/analyses_eval.py /results /cache
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/src/papers/v1")
import second_opinion as so  # noqa: E402  (reads /data /out /results /cache from argv; its test sets and draws, seed 0)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from core_eval import SETS, en, england, french, unit_w  # noqa: E402
from gpu_bootstrap import align_many  # noqa: E402
from saa_common import PARAGRAPH, segs  # noqa: E402

DEV = "cuda"
results = so.results


def refuse(*_a, **_k):  # every run is cached; nothing may be scored (or written into the cache) here
    raise SystemExit("a run is missing from the cache; analyses_eval.py reads cached scores only")


so.scored = refuse
SEEDS = range(3)
ARMS = {"base": ["base"], "dictionary labels": [f"k-neutral-cl11-s{s}" for s in SEEDS], "contradictions": [f"k-synth-cl11-s{s}" for s in SEEDS],
        "TIMIT recognizer": ["timit-xlsr"], "head": ["h3-tf"], "American control": ["x-xlsr-us3-s0"],
        "TIMIT audio, dictionary labels": ["x-xlsr-timitdict-s0"], "TIMIT audio, hand labels": ["x-xlsr-timithand-s0"]}
S, TEXT = {}, {}
for r in dict.fromkeys(x for v in ARMS.values() for x in v):
    S[r], TEXT[r] = so.load(r)
q = so.q
VOWELS = set("aeiouyɑɒɔəɛɜɪʊʌæɐɘɞøœɤɯɨʉ")


def klass(p):
    if p in ("θ", "ð", "h"):
        return p
    if p in ("ɹ", "r", "ɻ"):
        return "ɹ"
    return "vowels" if any(c in VOWELS for c in p) else "other consonants"


CLASSES = ["θ", "ð", "h", "ɹ", "other consonants", "vowels"]
report = {"note": "exploratory, chosen after every result it describes was known"}

# ---- 1. Phone classes and error types -------------------------------------------------------------------------------------
new = so.new; heard = [segs(so.others[s]["transcript"]) for s in new]; at_heard = align_many(so.canon, heard)
n_units = len(so.units)
segs_of = [[i for i, u in enumerate(so.seg_unit) if u == k] for k in range(n_units)]
deleted = np.array([[all(h[i] is None for i in segs_of[k]) for k in range(n_units)] for h in at_heard])  # no transcribed sound aligned with the unit
keep_new = np.tile(SETS["reliable"] & (unit_w >= 0), len(new))
CORPORA = {"new learners": ("others, reliable", "saa-others"), "L2-ARCTIC": ("L2-ARCTIC, all", "l2a")}
report["classes"] = {}
for name, (test, corpus) in CORPORA.items():
    T = so.TESTS[test]; err, phone = T["err"], T["phone"]
    cls = np.array([klass(p) for p in phone])
    kinds = {"all errors": np.ones(len(err), bool)}
    if corpus == "saa-others":
        assert keep_new.sum() == len(err), (keep_new.sum(), len(err))
        dl = deleted.ravel()[keep_new]
        kinds |= {"substitutions": ~err | ~dl, "deletions": ~err | dl}
    score = {r: T["pick"](S[r][corpus])[:, 0] for v in ARMS.values() for r in v}
    score["base+timit-xlsr"] = so.averaged([score["base"], score["timit-xlsr"]])
    entry = report["classes"][name] = {"phones": sorted(set(phone)), "class of each phone": {p: klass(p) for p in sorted(set(phone))}}
    for c in ["all"] + CLASSES:
        for kind, kmask in kinds.items():
            m = kmask & (np.ones(len(err), bool) if c == "all" else cls == c)
            if not (m & err).any():
                continue
            fac = [(cnt, idx[m]) for cnt, idx in T["factors"]]
            A = {}
            for a, runs in (("base", ["base"]), ("dictionary labels", ARMS["dictionary labels"]), ("contradictions", ARMS["contradictions"]),
                            ("base + TIMIT recognizer", ["base+timit-xlsr"])):
                A[a] = so.arm([so.stratified(score[r][m], err[m], T["code"][m], fac) for r in runs])
            entry[f"{c} | {kind}"] = {"units": int(m.sum()), "errors": int((m & err).sum()), "AUC": {a: q(v) for a, v in A.items()},
                                     "minus": {"dictionary labels - base": q(A["dictionary labels"] - A["base"]),
                                               "contradictions - dictionary labels": q(A["contradictions"] - A["dictionary labels"]),
                                               "contradictions - base": q(A["contradictions"] - A["base"]),
                                               "base + TIMIT recognizer - base": q(A["base + TIMIT recognizer"] - A["base"])}}
            print(name, c, kind, entry[f"{c} | {kind}"]["minus"]["dictionary labels - base"], flush=True)

# ---- 2. What is written at the new learners' errors ---------------------------------------------------------------------------
places = so.PLACES["reliable"]
d = [(np.ones(len(new)), np.ones(so.nw))] + [(so.count(len(new)), so.count(so.nw)) for _ in range(so.DRAWS)]
transcripts = [so.others[s]["transcript"] for s in new]
X = {r: so.written_many(transcripts, [TEXT[r][s] for s in new], at_heard) for v in ARMS.values() for r in v if r != "h3-tf"}
seg_class = [klass(c) for c in so.canon]
report["written"] = {}
for a, runs in ARMS.items():
    if a == "head":
        continue
    for c in ["all"] + CLASSES:
        pl = [i for i in places if c == "all" or seg_class[i] == c]
        if not pl:
            continue
        v = so.arm([so.written_shares(X[r], d, pl) for r in runs])  # draws x (dictionary phone, phone heard)
        other = 1 - v[:, 0] - v[:, 1]
        base = so.written_shares(X["base"], d, pl)
        report["written"].setdefault(c, {})[a] = {"dictionary phone": q(v[:, 0]), "phone heard": q(v[:, 1]), "something else": q(other),
                                                  "dictionary phone, minus base": q(v[:, 0] - base[:, 0]), "phone heard, minus base": q(v[:, 1] - base[:, 1])}


def written_at(run):
    """Per learner and segment: None where no error, else D (dictionary phone written), H (phone heard written) or O."""
    read = [segs(TEXT[run][s]) for s in new]; at_read = align_many(so.canon, read)
    out = []
    for h, hs, r, rs in zip(at_heard, heard, at_read, read):
        row = []
        for i, c in enumerate(so.canon):
            wrong = h[i] is None or hs[h[i]] != c
            if not wrong:
                row.append(None); continue
            sym = rs[r[i]] if r[i] is not None else ""
            same = (h[i] is None and r[i] is None) or (h[i] is not None and r[i] is not None and hs[h[i]] == sym)
            row.append(("D" if sym == c else "H" if same else "O", sym))
        out.append(row)
    return out


W = {r: written_at(r) for r in ("base", "k-neutral-cl11-s0", "k-synth-cl11-s0", "timit-xlsr")}
cross = {}
for other_run, label in (("k-neutral-cl11-s0", "dictionary labels, seed 0"), ("timit-xlsr", "TIMIT recognizer")):
    tab = {f"{x} -> {y}": 0 for x in "DHO" for y in "DHO"}
    for p in range(len(new)):
        for i in places:
            if W["base"][p][i] is not None:
                tab[f"{W['base'][p][i][0]} -> {W[other_run][p][i][0]}"] += 1
    cross[f"base -> {label}"] = tab
report["written, cross-table (counts of errors, reliable places)"] = cross
words = PARAGRAPH.split()
single = [i for i in places if so.seg_unit.count(so.seg_unit[i]) == 1]
cands = [(p, i) for p in range(len(new)) for i in single if W["base"][p][i] is not None and at_heard[p][i] is not None]
rng = np.random.default_rng(0)
picked = sorted(rng.choice(len(cands), 8, replace=False).tolist())
report["examples (eight single-segment substitutions drawn at random, seed 0)"] = [
    {"word": words[so.unit_word[so.seg_unit[i]]].strip(".,:;"), "first language": so.others[new[p]].get("l1", ""), "dictionary": so.canon[i],
     "heard": heard[p][at_heard[p][i]], **{lab: W[r][p][i][1] or "-" for r, lab in (("base", "base"), ("k-neutral-cl11-s0", "dictionary labels, seed 0"),
                                                                                    ("k-synth-cl11-s0", "contradictions, seed 0"), ("timit-xlsr", "TIMIT recognizer"))}}
    for p, i in (cands[j] for j in picked)]
report["examples, pool"] = len(cands)

# ---- 3. Operating curve with thresholds from natives ----------------------------------------------------------------------------
RATES = [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3]
T = so.TESTS["others, reliable"]
rel = SETS["reliable"] & (unit_w >= 0)
nat_rows = slice(len(french), len(french) + len(england))
nat_ok = (~en.astype(bool)) & rel[None, :]  # natives' correct productions of reliable units
nspk = np.repeat(np.arange(len(england)), len(so.units)).reshape(len(england), -1)[nat_ok]
lspk_all = np.repeat(np.arange(len(new)), len(so.units))[keep_new]
g = torch.Generator(device="cpu").manual_seed(0)
B = 1000
wn = torch.stack([torch.ones(len(england))] + [torch.bincount(torch.randint(0, len(england), (len(england),), generator=g), minlength=len(england)).float() for _ in range(B)]).double().to(DEV)
wl = torch.stack([torch.ones(len(new))] + [torch.bincount(torch.randint(0, len(new), (len(new),), generator=g), minlength=len(new)).float() for _ in range(B)]).double().to(DEV)


def natives_curve(runs):
    """Per draw and rate: (share of the learners' errors flagged, share of the learners' correct productions flagged), the threshold
    set on the natives' correct productions; three-seed arms average the seeds' curves."""
    curves = []
    for r in runs:
        parts = r.split("+")
        nat = so.averaged([S[x]["saa"][nat_rows][:, :, 0][nat_ok] for x in parts])
        lrn = so.averaged([T["pick"](S[x]["saa-others"])[:, 0] for x in parts])
        nk = ~np.isnan(nat)
        sn, order = torch.sort(torch.as_tensor(nat[nk], device=DEV))
        wnn = wn[:, torch.as_tensor(nspk[nk], device=DEV)[order]]
        cw = torch.cumsum(wnn, 1) / wnn.sum(1, keepdim=True)
        both = []
        for sel in (T["err"], ~T["err"]):
            lk = sel & ~np.isnan(lrn)
            sl = torch.as_tensor(lrn[lk], device=DEV); wll = wl[:, torch.as_tensor(lspk_all[lk], device=DEV)]
            rows = []
            for rate in RATES:
                pos = torch.searchsorted(cw, torch.full((cw.shape[0], 1), 1 - rate, device=DEV, dtype=torch.float64)).clamp(max=len(sn) - 1)
                thr = sn[pos]  # draws x 1: the smallest score with at least 1 - rate of the natives' weight at or below it
                rows.append(((wll * (sl[None] > thr).double()).sum(1) / wll.sum(1)))
            both.append(torch.stack(rows, 1))
        curves.append(torch.stack(both))
    return torch.stack(curves).mean(0).cpu().numpy()  # (errors, correct) x draws x rates


report["natives"] = {"rates (share of natives' correct productions flagged)": RATES, "natives": len(england),
                     "native productions": int(nat_ok.sum()), "learner errors": int(T["err"].sum()), "learner correct productions": int((~T["err"]).sum()),
                     "threshold": "one per recognizer, on the natives' correct productions of reliable units; the share flagged of the learners' errors, and of their correct productions"}
c0 = natives_curve(["base"])
for a, runs in (("base", ["base"]), ("dictionary labels", ARMS["dictionary labels"]), ("contradictions", ARMS["contradictions"]),
                ("base + TIMIT recognizer", ["base+timit-xlsr"]), ("base + head", ["base+h3-tf"])):
    if not all("saa" in S[x] for r in runs for x in r.split("+")):
        report["natives"][a] = "not scored on the natives"; continue
    c = natives_curve(runs)
    for i, what in enumerate(("errors flagged", "correct productions flagged")):
        report["natives"].setdefault(what, {})[a] = [q(c[i, :, j]) for j in range(len(RATES))]
        if a != "base":
            report["natives"][what][f"{a} - base"] = [q(c[i, :, j] - c0[i, :, j]) for j in range(len(RATES))]
(results / "analyses.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
print(json.dumps({k: v for k, v in report.items() if k in ("natives", "written, cross-table (counts of errors, reliable places)")}, ensure_ascii=False)[:6000])
