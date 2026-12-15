# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised runs (gpuq --verify, q0158 and q0173, 2026-12-15) completed under the watchdog; alignments, counts and per-event outcomes on CUDA (f1_gpu.py).
"""Where the usual F1's gains from padding come from, the six test speakers one by one, and the padding sweep with MCC and the
insertion rate, and the padded base under other alignments: a descriptive re-analysis of outputs already scored. Nothing is decoded, tuned or drawn anew:
the outputs are rebuilt as f1_key.py rebuilds them (f1_public.py's outputs, the padded ones from the same seeds).

1. Anatomy of the usual rule. For every annotated event, the outcome the usual rule gives it, with the reason:
     said correctly    TA, or FR
     substitution      TR with the heard phone (correct diagnosis); TR because no output phone is aligned with the heard phone;
                       TR through an aligned phone that is neither canonical nor heard (wrong diagnosis), split by whether that
                       phone was added by the padding; FA
     deletion          TR (no output phone at the canonical place: correct diagnosis); TR through another phone; FA
     insertion         TR with the inserted phone; TR through another phone; FA
   and A, the output phones aligned with no heard phone (never counted by the usual rule). Their sums must give back f1_gpu's
   usual TR, FR, FA and A for every output. For padding (one random phone after each phone, mean of 5 draws, minus the output),
   the change of the usual F1 is walked step by step: the TRs gained or lost on substitutions, then deletions, then insertions,
   then the change of FR; the A added phones, counted as FRs, then give the intermediate F1.
2. Per speaker: usual, intermediate, strict, places-only and heard-phone F1, MCC over places and the insertion rate of each output,
   the counts of the speaker's 150 recordings summed.
3. Padding sweep: base and released hypotheses with one random phone after each phone with probability p (0, 0.25, 0.5, 1; 5 draws,
   random.Random(i)), and the base with 2 and 4 phones (random.Random(100 n + i)): the five F1s, MCC over places and the insertion
   rate. The F1s must equal f1-public.json's padding entries.

Usage: OUT_DIR=paper_f1/results ./gpuq.sh submit --mem 4 --name f1-anatomy -- paper_f1/f1_anatomy.py
Writes <out>/f1-anatomy.json.
"""
import json
import random
import sys
from pathlib import Path

data, out = Path(sys.argv[1]), Path(sys.argv[2])
paper = Path(__file__).resolve().parent
sys.argv = [sys.argv[0], str(data), "/tmp"]  # f1_protocol and f1_public read their folders at import
sys.path.insert(0, str(paper.parents[1])); sys.path.insert(0, str(paper.parents[1] / "src" / "core")); sys.path.insert(0, str(paper.parents[1] / "src" / "f1")); sys.path.insert(0, str(paper))
import numpy as np
import pyarrow.parquet as pq
import torch

import f1_gpu as G
import f1_protocol
import f1_public as fp

DEV = G.DEV
assert f1_protocol.TIES == "pair first" and f1_protocol.MATCH == 1
R = paper / "results"
Q = json.loads((R / "f1-public.json").read_text(encoding="utf8"))
FC = json.loads((R / "f1-controls.json").read_text(encoding="utf8"))
HY = json.loads((R / "f1-hypotheses.json").read_text(encoding="utf8"))
LIMITS = json.loads((R / "f1-protocol.json").read_text(encoding="utf8"))["limits"]
COLS = ["speaker_id", "utterance_id", "transcript", "native_language", "manual_events"]
train, test = (pq.read_table(data / "l2arctic-manual" / f"{s}.parquet", columns=COLS).to_pylist() for s in ("train", "test"))
truth = {fp.key(r): fp.events(r) for r in test}; files = sorted(truth)
theirs, _ = fp.released(fp.SOURCE.read_text(encoding="utf8"))
ids = G.Ids()


def padded(hyp, n, p, rng):
    """fp.pad's output and, for each phone, whether the padding added it (the same calls to rng, in the same order)."""
    out_, mask = [], []
    for ph in hyp:
        out_.append(ph); mask.append(False)
        if rng.random() < p:
            for _ in range(n):
                out_.append(rng.choice(f1_protocol.PHONES)); mask.append(True)
    return out_, mask


# ---- The outputs, rebuilt as f1_key.py rebuilds them -------------------------------------------------------------------------------
by = f1_protocol.readers(train)
tally = f1_protocol.text_tallies(test, by)
prior = fp.phone_prior([fp.events(r) for r in train], Q["phone prior"]["limit"])
OTH = HY["other public recognizers, greedy decoding mapped to the 39 phones"]
PADDED = HY["padded (draw i uses random.Random(i), or random.Random(100 n + i) for n phones after every phone)"]
ref = lambda ev: [c for c, _ in ev if c]
TA, TB, HUP = "vitouphy/wav2vec2-xls-r-300m-timit-phoneme", "jimregan/wav2vec2-xls-r-300m-phoneme-timit", "huper29/huper_recognizer"
H = {"released": {k: theirs[k][1] for k in files}, "base": HY["base recognizer"], "retrieval": HY["retrieval re-implemented"],
     "TIMIT A": OTH[TA], "TIMIT B": OTH[TB], "HuPER": OTH[HUP],
     "other learners' errors": {fp.key(r): f1_protocol.text_only(t, LIMITS[0][1], LIMITS[0][0]) for r, t in zip(test, tally)},
     "phone prior": {k: prior(truth[k]) for k in files}, "all 39 phones at each place": {k: f1_protocol.PHONES * len(ref(truth[k])) for k in files},
     "empty output": {k: [] for k in files}, "retrieval, other sentences only": HY["retrieval re-implemented, other sentences only"]}
MASK = {n: {k: [False] * len(h[k]) for k in files} for n, h in H.items()}
DRAWN = {}  # name -> list of (hyp dict, mask dict), one per draw
for s in ("base", "released"):
    for p in fp.PADDING[1:]:
        ds = []
        for i in range(fp.REPEATS):
            pairs = {k: padded(H[s][k], 1, p, random.Random(i)) for k in files}
            ds.append(({k: v[0] for k, v in pairs.items()}, {k: v[1] for k, v in pairs.items()}))
        DRAWN[f"{s}, p={p:g}"] = ds
for n in (2, 4):
    ds = []
    for i in range(fp.REPEATS):
        rng = random.Random(100 * n + i); pairs = {k: padded(H["base"][k], n, 1.0, rng) for k in files}
        ds.append(({k: v[0] for k, v in pairs.items()}, {k: v[1] for k, v in pairs.items()}))
    DRAWN[f"base, {n} phones"] = ds
for i in range(fp.REPEATS):  # the masked padding is fp.pad's, and the stored 4-phone draws
    assert all(DRAWN["base, 4 phones"][i][0][k] == PADDED["base, 4 random phones added"][i][k] for k in files)
for i in range(fp.REPEATS):
    assert all(DRAWN["base, p=1"][i][0][k] == fp.pad(H["base"][k], 1, 1.0, random.Random(i)) for k in files[:50])

# ---- The anatomy of the usual rule, per file, on the GPU -------------------------------------------------------------------------
ANAT = ["correct: TA", "correct: FR", "substitution: TR, heard phone", "substitution: TR, heard phone unpaired",
        "substitution: TR, other phone, original", "substitution: TR, other phone, added by padding", "substitution: FA",
        "deletion: TR, no phone at the place", "deletion: TR, other phone", "deletion: FA",
        "insertion: TR, inserted phone", "insertion: TR, other phone", "insertion: FA", "A: output phones aligned with no heard phone"]


def anatomy_block(jobs, masks):
    ev = [[(-1 if c is None else ids[c], -1 if p is None else ids[p]) for c, p in e] for e, _ in jobs]
    R_, lr = G._pad([[c for c, _ in e if c >= 0] for e in ev], -2)
    Hh, lh = G._pad([[p for _, p in e if p >= 0] for e in ev], -2)
    Y, ly = G._pad([[ids[x] for x in h] for _, h in jobs], -1)
    M, _ = G._pad([[int(x) for x in m] for m in masks], 0)
    rA, _, _, _, _ = G.align(R_, lr, Y, ly)
    hA, hB, _, _, _ = G.align(Hh, lh, Y, ly)
    E = []
    for e in ev:
        k = i = 0; rows = []
        for c, p in e:
            rows.append((c, p, k if p >= 0 else 0, i if c >= 0 else 0)); k += p >= 0; i += c >= 0
        E.append(rows)
    L = max([len(e) for e in E] + [1])
    T = np.full((len(E), L, 4), -1, dtype=np.int64); T[:, :, 2:] = 0
    for f, rows in enumerate(E):
        if rows:
            T[f, :len(rows)] = rows
    T = torch.from_numpy(T).to(DEV); C, Pp, K, I = T.unbind(-1)
    Yp = torch.cat([Y, torch.full((len(jobs), 1), -1, dtype=Y.dtype, device=DEV)], 1)
    Mp = torch.cat([M, torch.zeros((len(jobs), 1), dtype=M.dtype, device=DEV)], 1)
    at = lambda X, j: torch.gather(X, 1, torch.where(j >= 0, j, X.shape[1] - 1))
    jh, jr = torch.gather(hA, 1, K.clamp(max=hA.shape[1] - 1)), torch.gather(rA, 1, I.clamp(max=rA.shape[1] - 1))
    hasc, hasp = C >= 0, Pp >= 0
    corr, sub, ins, dele = hasc & hasp & (C == Pp), hasc & hasp & (C != Pp), ~hasc & hasp, hasc & ~hasp
    same = hasp & (jh >= 0) & (at(Yp, jh) == Pp)
    ok = hasc & (jr >= 0) & (at(Yp, jr) == C)
    other = (jh >= 0) & ~same & (at(Yp, jh) != C)
    addedh = (jh >= 0) & (at(Mp, jh) == 1)
    n = lambda x: x.long().sum(1)
    cols = [n(corr & same), n(corr & ~same), n(sub & same), n(sub & (jh < 0)), n(sub & other & ~addedh), n(sub & other & addedh),
            n(sub & ~same & (jh >= 0) & ~other), n(dele & (jr < 0)), n(dele & (jr >= 0) & ~ok), n(dele & ok),
            n(ins & same), n(ins & (jh >= 0) & ~same), n(ins & (jh < 0)), n(hB == -1)]
    return torch.stack(cols, 1).double()


def anatomy(jobs, masks, cells=6e7, most=4096):
    size = [(len(e) + 1) * (len(h) + 1) for e, h in jobs]
    order = sorted(range(len(jobs)), key=lambda k: size[k])
    res = torch.zeros((len(jobs), len(ANAT)), dtype=torch.float64, device=DEV)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and stop - start < most and (stop - start + 1) * size[order[stop]] <= cells:
            stop += 1
        idx = order[start:stop]
        res[torch.tensor(idx, device=DEV)] = anatomy_block([jobs[k] for k in idx], [masks[k] for k in idx])
        start = stop
    return res


jobs, masks, where = [], [], {}
for n, h in H.items():
    where[n] = len(jobs); jobs += [(truth[k], list(h[k])) for k in files]; masks += [MASK[n][k] for k in files]
for n, ds in DRAWN.items():
    for i, (h, m) in enumerate(ds):
        where[f"{n} #{i}"] = len(jobs); jobs += [(truth[k], list(h[k])) for k in files]; masks += [m[k] for k in files]
counts = G.judged(jobs, ids)
anat = anatomy(jobs, masks)
print(len(jobs), "files scored on", torch.cuda.get_device_name(0), flush=True)
take = lambda X, n: X[where[n]:where[n] + len(files)]
CM = {n: take(counts, n) for n in H} | {n: torch.stack([take(counts, f"{n} #{i}") for i in range(len(ds))]).mean(0) for n, ds in DRAWN.items()}
AM = {n: take(anat, n) for n in H} | {n: torch.stack([take(anat, f"{n} #{i}") for i in range(len(ds))]).mean(0) for n, ds in DRAWN.items()}
CM["base, p=0"], AM["base, p=0"], CM["released, p=0"], AM["released, p=0"] = CM["base"], AM["base"], CM["released"], AM["released"]

# The anatomy gives back the scorer's usual counts and A for every output, file by file.
a, c = anat, counts
uTR = a[:, 2] + a[:, 3] + a[:, 4] + a[:, 5] + a[:, 7] + a[:, 8] + a[:, 10] + a[:, 11]
assert torch.equal(uTR, c[:, 0]) and torch.equal(a[:, 1], c[:, 1]) and torch.equal(a[:, 6] + a[:, 9] + a[:, 12], c[:, 2])
assert torch.equal(a[:, 13], c[:, 4] - c[:, 1]) and torch.equal(a[:, 2] + a[:, 7] + a[:, 10], c[:, 15])
print("checks hold: the anatomy gives back the usual TR, FR, FA, A and correct diagnoses of every file", flush=True)

CORRECT = torch.tensor([float(sum(bool(x) and x == p for x, p in truth[k])) for k in files], dtype=torch.float64, device=DEV)
SPEAKER = [k.split("_", 1)[0] for k in files]; SPEAKERS = sorted(set(SPEAKER))
sp_index = torch.tensor([SPEAKERS.index(s) for s in SPEAKER], device=DEV)
RULE5 = ("usual", "intermediate", "strict", "places only", "heard phone")


def summary(cv, correct):
    """Five F1s, MCC over places, insertion rate, PER and the usual counts, from one summed count vector."""
    m = G.measures(cv)
    tp, fp_, fn = cv[9], cv[10], cv[11]; tn = correct - fp_
    den = torch.sqrt((tp + fp_) * (tp + fn) * (tn + fp_) * (tn + fn))
    mcc = (tp * tn - fp_ * fn) / den if float(den) > 0 else torch.zeros((), dtype=torch.float64, device=DEV)
    res = {f"{r} F1": round(float(m[f"{r} F1"]), 6) for r in (*RULE5, "strict with diagnosis")}
    res |= {"MCC over places": round(float(mcc), 6), "insertion rate": round(float((cv[4] - cv[1]) / cv[19]), 6),
            "phone error rate": round(float(m["phone error rate"]), 6)}
    return res


# Stored scores found again (f1-public.json's padding and outputs; f1-controls.json's MCC).
for s in ("base", "released"):
    for p in fp.PADDING:
        got = summary(CM[f"{s}, p={p:g}"].sum(0), CORRECT.sum())
        for r in RULE5:
            assert abs(got[f"{r} F1"] - Q["padding"][s][repr(float(p)) if p else "0"][r][0]) < 1.5e-6, (s, p, r)
for n, stored in (("base", "base"), ("released", "released"), ("retrieval", "retrieval"), ("base, p=1", "base, 1 random phone after each phone")):
    assert abs(summary(CM[n].sum(0), CORRECT.sum())["MCC over places"] - FC["outputs"][stored]["MCC over places"][0]) < 1.5e-6, n
print("checks hold: padding F1s of f1-public.json and MCC of f1-controls.json found again", flush=True)

res = {"checks": "anatomy sums equal the scorer's usual TR, FR, FA, A and correct diagnoses file by file; padding F1s and MCC found again",
       "corpus": {"substitutions": int(sum(bool(c) and bool(p) and c != p for e in truth.values() for c, p in e)),
                  "deletions": int(sum(bool(c) and not p for e in truth.values() for c, p in e)),
                  "insertions": int(sum(bool(p) and not c for e in truth.values() for c, p in e)), "correct": int(CORRECT.sum())},
       "anatomy fields": ANAT, "anatomy": {}, "padding walk": {}, "sweep": {}, "speakers": SPEAKERS, "by speaker": {}}
E = res["corpus"]["substitutions"] + res["corpus"]["deletions"] + res["corpus"]["insertions"]
ANAT_OUT = ["base", "base, p=1", "base, 4 phones", "released", "released, p=1", "retrieval", "all 39 phones at each place", "empty output",
            "other learners' errors", "TIMIT A", "TIMIT B", "HuPER"]
for n in ANAT_OUT:
    res["anatomy"][n] = [round(float(x), 6) for x in AM[n].sum(0)]
# The walk from an output to its padded version under the usual F1 = 2 TR / (E + TR + FR), in this order.
GROUPS = [("substitutions", [2, 3, 4, 5]), ("deletions", [7, 8]), ("insertions", [10, 11])]
f1 = lambda tr, fr: 2 * tr / (E + tr + fr)
for s, padn in (("base", "base, p=1"), ("released", "released, p=1"), ("base", "base, 4 phones")):
    x, y = AM[s].sum(0), AM[padn].sum(0)
    tr = float(sum(x[j] for _, js in GROUPS for j in js)); fr = float(x[1]); steps = [["start", round(f1(tr, fr), 6), 0.0, 0.0]]
    for g, js in GROUPS:
        d = float(sum(y[j] - x[j] for j in js)); before = f1(tr, fr); tr += d; steps.append([f"TR on {g}", round(f1(tr, fr), 6), round(d, 6), round(f1(tr, fr) - before, 6)])
    d = float(y[1] - x[1]); before = f1(tr, fr); fr += d; steps.append(["FR on correct phones", round(f1(tr, fr), 6), round(d, 6), round(f1(tr, fr) - before, 6)])
    assert abs(f1(tr, fr) - summary(CM[padn].sum(0), CORRECT.sum())["usual F1"]) < 1e-6
    A = float(y[13]); before = f1(tr, fr); steps.append(["A counted as FR (intermediate)", round(f1(tr, fr + A), 6), round(A, 6), round(f1(tr, fr + A) - before, 6)])
    assert abs(f1(tr, fr + A) - summary(CM[padn].sum(0), CORRECT.sum())["intermediate F1"]) < 1e-6
    sub_new = float(sum(y[j] - x[j] for j in (4, 5))); via_added = float(y[5] - x[5])
    res["padding walk"][f"{padn} - {s}"] = {"steps": steps, "substitution TRs through another phone, change": round(sub_new, 6),
                                            "of which through a phone the padding added": round(via_added, 6),
                                            "substitution FAs, change": round(float(y[6] - x[6]), 6), "heard-phone TRs on substitutions, change": round(float(y[2] - x[2]), 6)}
    print(padn, "-", s, steps, flush=True)
for n in ["base, p=0", "base, p=0.25", "base, p=0.5", "base, p=1", "base, 2 phones", "base, 4 phones",
          "released, p=0", "released, p=0.25", "released, p=0.5", "released, p=1"]:
    res["sweep"][n] = summary(CM[n].sum(0), CORRECT.sum())
SPK_OUT = ["base", "base, p=1", "released", "released, p=1", "retrieval", "TIMIT A", "TIMIT B", "HuPER", "other learners' errors", "phone prior", "base, 4 phones", "retrieval, other sentences only"]
corr_sp = torch.zeros(len(SPEAKERS), dtype=torch.float64, device=DEV).index_add_(0, sp_index, CORRECT)
for n in SPK_OUT:
    by_sp = torch.zeros((len(SPEAKERS), counts.shape[1]), dtype=torch.float64, device=DEV).index_add_(0, sp_index, CM[n])
    res["by speaker"][n] = {sp: summary(by_sp[i], corr_sp[i]) for i, sp in enumerate(SPEAKERS)}
    res["by speaker"][n]["pooled"] = summary(CM[n].sum(0), CORRECT.sum())
# 4. The usual F1 of the padded base and of all 39 phones under the other alignments of f1-public.json (its "alignments"), with
# f1_public.run on the GPU; under the paper's alignment they must give back the stored scores.
res["alignments"] = {}
ALIGN_OUT = {"base, 1 random phone after each phone": [d[0] for d in DRAWN["base, p=1"]], "all 39 phones at each place": [H["all 39 phones at each place"]]}
for ties, match in (("pair first", 1), ("gap first", 1), ("pair first", 0), ("gap first", 0)):
    res["alignments"][f"{ties}, match {match}"] = {}
    for n, hs in ALIGN_OUT.items():
        m = torch.stack([fp.run(truth, h, files, ties, match) for h in hs]).sum(0) / len(hs)
        res["alignments"][f"{ties}, match {match}"][n] = round(fp.pooled(m)["usual"][0], 6)
assert abs(res["alignments"]["pair first, match 1"]["base, 1 random phone after each phone"] - Q["padding"]["base"]["1.0"]["usual"][0]) < 1.5e-6
assert abs(res["alignments"]["pair first, match 1"]["all 39 phones at each place"] - Q["outputs"]["all 39 phones at each place"]["usual"][0]) < 1.5e-6
print("alignments", res["alignments"], flush=True)
(out / "f1-anatomy.json").write_text(json.dumps(res, indent=1), encoding="utf8")
print("written", out / "f1-anatomy.json", flush=True)
