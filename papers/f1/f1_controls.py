# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised first run (GPU_VERIFY=1, 2026-12-14) completed under the watchdog; alignments, counts, resamplings on CUDA (f1_gpu.py).
"""The referee's two controls of paper 2 (METHODOLOGY.md §4.64), with the scorer ported to CUDA (f1_gpu.py).

Check first: every output of f1-public.json (outputs; padding at p = 1 of the base and of the released hypotheses) rebuilt as
f1_public.py builds it and scored on the GPU must give the stored five F1s, DER and PER within 1e-6, and the stored paired
difference released - base (every measure, point and interval) must be found again from the rebuilt resamplings.

(a) Controlled degradation of the oracle (the annotators' heard phones of each test recording): substitutions, insertions and
deletions at rates 0.05, 0.1, 0.2, 0.4, one draw each (random.Random(1000 kind + level), kind 0 substitutions, 1 insertions,
2 deletions), scored under the six rules, with intervals and paired differences against the oracle and the previous level.
(b) The new rule, strict with diagnosis, on every output of the paper's tables, with intervals and paired differences.

Usage: ./run.sh paper_f1/f1_controls.py   Writes /out/saa/f1-controls.json (copied into paper_f1/results/).
"""
import json
import random
import sys
from pathlib import Path

data, out = Path(sys.argv[1]), Path(sys.argv[2])
paper = Path(__file__).resolve().parent
sys.argv = [sys.argv[0], str(data), "/tmp"]  # f1_protocol and f1_public read their folders at import
sys.path.insert(0, str(paper.parents[1])); sys.path.insert(0, str(paper.parents[1] / "src" / "core")); sys.path.insert(0, str(paper.parents[1] / "src" / "f1")); sys.path.insert(0, str(paper))
import pyarrow.parquet as pq
import torch

import f1_gpu as G
import f1_protocol
import f1_public as fp

assert f1_protocol.TIES == "pair first" and f1_protocol.MATCH == 1
Q = json.loads((paper / "results" / "f1-public.json").read_text(encoding="utf8"))
HY = json.loads((paper / "results" / "f1-hypotheses.json").read_text(encoding="utf8"))
LIMITS = json.loads((paper / "results" / "f1-protocol.json").read_text(encoding="utf8"))["limits"]
COLS = ["speaker_id", "utterance_id", "transcript", "native_language", "manual_events"]
train, test = (pq.read_table(data / "l2arctic-manual" / f"{s}.parquet", columns=COLS).to_pylist() for s in ("train", "test"))
truth = {fp.key(r): fp.events(r) for r in test}; files = sorted(truth)
theirs, _ = fp.released(fp.SOURCE.read_text(encoding="utf8"))
ids = G.Ids()

# ---- The outputs of f1_public.py, rebuilt -------------------------------------------------------------------------------------------
by = f1_protocol.readers(train)
tally = f1_protocol.text_tallies(test, by)  # the other readers' alignments, on the GPU (f1_protocol.nw)
prior = fp.phone_prior([fp.events(r) for r in train], Q["phone prior"]["limit"])
OTH = HY["other public recognizers, greedy decoding mapped to the 39 phones"]
PADDED = HY["padded (draw i uses random.Random(i), or random.Random(100 n + i) for n phones after every phone)"]
ref = lambda ev: [c for c, _ in ev if c]
H = {"released": {k: theirs[k][1] for k in files}, "base": HY["base recognizer"], "base, second choice added": HY["base recognizer, second choice added"],
     "canonical phones copied": {k: ref(truth[k]) for k in files}, "all 39 phones at each place": {k: f1_protocol.PHONES * len(ref(truth[k])) for k in files},
     "empty output": {k: [] for k in files},
     "other learners' errors": {fp.key(r): f1_protocol.text_only(t, LIMITS[0][1], LIMITS[0][0]) for r, t in zip(test, tally)},
     "other learners' errors, first language": {fp.key(r): f1_protocol.text_only(t, LIMITS[1][1], LIMITS[1][0]) for r, t in zip(test, tally)},
     "phone prior": {k: prior(truth[k]) for k in files}, "retrieval": HY["retrieval re-implemented"],
     "retrieval, other sentences only": HY["retrieval re-implemented, other sentences only"], **OTH}
DRAWN = {f"base, {n} random phones added": PADDED[f"base, {n} random phones added"] for n in (1, 2, 4)}
DRAWN["base, 1 random phone after each phone"] = [{k: fp.pad(H["base"][k], 1, 1.0, random.Random(i)) for k in files} for i in range(fp.REPEATS)]
DRAWN["released, 1 random phone after each phone"] = [{k: fp.pad(H["released"][k], 1, 1.0, random.Random(i)) for k in files} for i in range(fp.REPEATS)]
STORED = {**{n: Q["outputs"][n] for n in H}, **{f"base, {n} random phones added": Q["outputs"][f"base, {n} random phones added"] for n in (1, 2, 4)},
          "base, 1 random phone after each phone": Q["padding"]["base"]["1.0"], "released, 1 random phone after each phone": Q["padding"]["released"]["1.0"]}

# ---- (a) The oracle and its degradations ----------------------------------------------------------------------------------------------
RATES, KINDS = (0.05, 0.1, 0.2, 0.4), ("substitutions", "insertions", "deletions")
oracle = {k: [p for _, p in truth[k] if p] for k in files}


def degrade(kind, rate, rng):
    res = {}
    for k in files:
        h = oracle[k]
        if kind == "substitutions":
            res[k] = [rng.choice([x for x in f1_protocol.PHONES if x != ph]) if rng.random() < rate else ph for ph in h]
        elif kind == "insertions":
            res[k] = [x for ph in h for x in [ph] + ([rng.choice(f1_protocol.PHONES)] if rng.random() < rate else [])]
        else:
            res[k] = [ph for ph in h if rng.random() >= rate]
    return res


H["oracle (annotators' heard phones)"] = oracle
for t, kind in enumerate(KINDS):
    for lvl, rate in enumerate(RATES):
        H[f"oracle, {kind} {rate}"] = degrade(kind, rate, random.Random(1000 * t + lvl))

# ---- Scoring: every output's count vectors in one batch on the GPU -------------------------------------------------------------------
jobs, where = [], {}
for n, h in list(H.items()) + [(f"{n} #{i}", d) for n, ds in DRAWN.items() for i, d in enumerate(ds)]:
    where[n] = len(jobs); jobs += [(truth[k], list(h[k])) for k in files]
counts = G.judged(jobs, ids)
M = {n: counts[where[n]:where[n] + len(files)] for n in H}
M |= {n: torch.stack([counts[where[f"{n} #{i}"]:where[f"{n} #{i}"] + len(files)] for i in range(len(ds))]).mean(0) for n, ds in DRAWN.items()}
print(len(jobs), "files scored on", torch.cuda.get_device_name(0), flush=True)

FIVE = ("usual", "intermediate", "strict", "places only", "heard phone")
for n, q in STORED.items():  # the stored scores found again
    s = G.measures(M[n].sum(0))
    for r in FIVE:
        assert abs(float(s[f"{r} F1"]) - q[r][0]) < 1.5e-6, (n, r, float(s[f"{r} F1"]), q[r][0])
    for f in ("diagnosis error rate", "phone error rate"):
        assert abs(float(s[f]) - q[f]) < 1.5e-6, (n, f)
    assert float(s["strict with diagnosis F1"]) <= float(s["strict F1"]) + 1e-12, n
W = G.weights(files, fp.DRAWS)
# Matthews correlation over canonical places (the places-only counts; true acceptances = correct places - false rejections).
CORRECT = torch.tensor([float(sum(bool(c) and c == p for c, p in truth[k])) for k in files], dtype=torch.float64, device=G.DEV)


def mcc(c, correct):
    tp, fp_, fn = c[..., 9], c[..., 10], c[..., 11]; tn = correct - fp_
    den = torch.sqrt((tp + fp_) * (tp + fn) * (tn + fp_) * (tn + fn))
    return torch.where(den > 0, (tp * tn - fp_ * fn) / torch.where(den > 0, den, torch.ones_like(den)), torch.zeros_like(den))


FLAT = [f"{r} F1" for r in G.RULES] + ["diagnosis error rate", "phone error rate", "MCC over places"]
point = {n: torch.stack([G.measures(m.sum(0))[f] for f in FLAT[:-1]] + [mcc(m.sum(0), CORRECT.sum())]) for n, m in M.items()}
draws = {n: torch.round(torch.stack([G.measures(W @ m)[f] for f in FLAT[:-1]] + [mcc(W @ m, W @ CORRECT)], 1) * 1e6) / 1e6 for n, m in M.items()}  # f1_public.scores rounds each draw's scores to six decimals


def paired(a, b):
    return {f: G.interval(point[a][i] - point[b][i], draws[a][:, i] - draws[b][:, i]) for i, f in enumerate(FLAT)}


stored = Q["paired differences"]["released - base"]
mine = paired("released", "base")
for f, v in stored.items():  # the resamplings are f1_public.py's
    assert all(abs(x - y) < 2e-6 for x, y in zip(mine[f], v)), (f, mine[f], v)
print("checks hold: stored scores and the stored paired difference released - base found again", flush=True)

res = {"rules": list(G.RULES), "measures": FLAT,
       "checks": "every stored output of f1-public.json (five F1s, DER, PER) and the paired difference released - base found again on the GPU",
       "corpus": {"ERR tokens in the oracle": sum(p == "ERR" for k in files for p in oracle[k]), "heard phones": sum(map(len, oracle.values()))},
       "outputs": {n: {f: G.interval(point[n][i], draws[n][:, i]) for i, f in enumerate(FLAT)} for n in M},
       "precision and recall, strict with diagnosis": {n: [round(float(G.measures(M[n].sum(0))[f"strict with diagnosis {x}"]), 6) for x in ("precision", "recall")] for n in M}}
TB, TA, HU = "jimregan/wav2vec2-xls-r-300m-phoneme-timit", "vitouphy/wav2vec2-xls-r-300m-timit-phoneme", "huper29/huper_recognizer"
PAIRS = [("retrieval", "released"), ("released", "base"), ("released", "other learners' errors"), ("retrieval", "base"), ("other learners' errors", "base"),
         ("base, 1 random phone after each phone", "base"), ("base, 2 random phones added", "base"), ("base, 4 random phones added", "base"),
         ("released, 1 random phone after each phone", "released"), (TB, TA)]
res["paired differences"] = {f"{a} - {b}": paired(a, b) for a, b in PAIRS}
res["degradation"] = {}
for kind in KINDS:
    names = ["oracle (annotators' heard phones)"] + [f"oracle, {kind} {r}" for r in RATES]
    rows = res["degradation"][kind] = {"rates": [0, *RATES], "level - oracle": {}, "level - previous": {}, "falls monotonically": {}}
    for a, b in zip(names[1:], names):
        rows["level - oracle"][a] = paired(a, names[0]); rows["level - previous"][a] = paired(a, b)
    for i, f in enumerate(FLAT[:len(G.RULES)]):
        pts = [float(point[n][i]) for n in names]
        rows["falls monotonically"][f] = {"point": all(x < y for x, y in zip(pts[1:], pts)),
                                          "interval of 0.4 - oracle below zero": rows["level - oracle"][names[-1]][f][2] < 0}
    print(kind, {f: [round(100 * float(point[n][i]), 1) for n in names] for i, f in enumerate(FLAT[:len(G.RULES)])}, flush=True)
for n in ("released", "base", "retrieval", "other learners' errors", "all 39 phones at each place", "empty output", "oracle (annotators' heard phones)"):
    print(f"{n:40s}", " | ".join(f"{f[:-3]} {100 * float(point[n][i]):5.1f}" for i, f in enumerate(FLAT[:len(G.RULES)])), flush=True)
for p, d in res["paired differences"].items():
    print(f"{p:55s} strict with diagnosis", [round(100 * x, 1) for x in d["strict with diagnosis F1"]], flush=True)
(out / "saa").mkdir(exist_ok=True)
(out / "saa" / "f1-controls.json").write_text(json.dumps(res, indent=1), encoding="utf8")
