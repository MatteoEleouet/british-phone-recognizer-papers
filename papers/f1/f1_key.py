# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised first run (gpuq --verify, q0117, 2026-12-14) completed under the watchdog; alignments, counts, 10 000 resamplings on CUDA (f1_gpu.py).
"""The key paired differences of paper 2 with 10 000 joint resamplings instead of 1000 (third review): a descriptive
re-analysis of the outputs already scored, nothing new decoded or tuned.

Outputs rebuilt as f1_controls.py rebuilds them (f1_public.py's outputs, the padded ones from the same seeds), scored on the GPU
(f1_gpu.py). Checks first: every point score equals f1-controls.json's (six F1s, DER, PER, MCC over places), and the first 1000
of the 10 000 draws (numpy's generator, seed 0, the same integers in the same order) give back f1-controls.json's paired
difference released - base, point and interval, for every measure.

Measures: the six F1s, DER, PER, MCC over canonical places, the insertion rate of the output (phones aligned with no heard phone,
per heard phone), and two normalized expected costs over canonical places (Ferrer, arXiv:2209.05355): NEC_b = miss rate + false
rejection rate (equal weights; 1 for any output that accepts every place or rejects every place) and NEC_2 = miss rate + 2 x
false rejection rate (the weights of Vidal, Riera and Ferrer, arXiv:2307.16324, pooled over phones; 1 for an output that accepts
every place). Intervals: 95 % percentiles, and the percentiles at the Bonferroni level 1 - 0.05 / m for the family of the m
(pair, measure) entries of the paper's key table (KEY below).

Usage: ./gpuq.sh submit --mem 4 --name f1-key -- paper_f1/f1_key.py   Writes /out/saa/f1-key.json (copied into paper_f1/results/).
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

DRAWS = 10000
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

# ---- The outputs, rebuilt as f1_controls.py rebuilds them --------------------------------------------------------------------------
by = f1_protocol.readers(train)
tally = f1_protocol.text_tallies(test, by)
prior = fp.phone_prior([fp.events(r) for r in train], Q["phone prior"]["limit"])
OTH = HY["other public recognizers, greedy decoding mapped to the 39 phones"]
PADDED = HY["padded (draw i uses random.Random(i), or random.Random(100 n + i) for n phones after every phone)"]
ref = lambda ev: [c for c, _ in ev if c]
TB, TA = "jimregan/wav2vec2-xls-r-300m-phoneme-timit", "vitouphy/wav2vec2-xls-r-300m-timit-phoneme"
H = {"released": {k: theirs[k][1] for k in files}, "base": HY["base recognizer"],
     "all 39 phones at each place": {k: f1_protocol.PHONES * len(ref(truth[k])) for k in files}, "empty output": {k: [] for k in files},
     "other learners' errors": {fp.key(r): f1_protocol.text_only(t, LIMITS[0][1], LIMITS[0][0]) for r, t in zip(test, tally)},
     "phone prior": {k: prior(truth[k]) for k in files}, "retrieval": HY["retrieval re-implemented"],
     "retrieval, other sentences only": HY["retrieval re-implemented, other sentences only"], TB: OTH[TB], TA: OTH[TA],
     "oracle (annotators' heard phones)": {k: [p for _, p in truth[k] if p] for k in files}}
DRAWN = {"base, 4 random phones added": PADDED["base, 4 random phones added"]}
DRAWN["base, 1 random phone after each phone"] = [{k: fp.pad(H["base"][k], 1, 1.0, random.Random(i)) for k in files} for i in range(fp.REPEATS)]
DRAWN["released, 1 random phone after each phone"] = [{k: fp.pad(H["released"][k], 1, 1.0, random.Random(i)) for k in files} for i in range(fp.REPEATS)]

jobs, where = [], {}
for n, h in list(H.items()) + [(f"{n} #{i}", d) for n, ds in DRAWN.items() for i, d in enumerate(ds)]:
    where[n] = len(jobs); jobs += [(truth[k], list(h[k])) for k in files]
counts = G.judged(jobs, ids)
M = {n: counts[where[n]:where[n] + len(files)] for n in H}
M |= {n: torch.stack([counts[where[f"{n} #{i}"]:where[f"{n} #{i}"] + len(files)] for i in range(len(ds))]).mean(0) for n, ds in DRAWN.items()}
print(len(jobs), "files scored on", torch.cuda.get_device_name(0), flush=True)

CORRECT = torch.tensor([float(sum(bool(c) and c == p for c, p in truth[k])) for k in files], dtype=torch.float64, device=G.DEV)


def extra(c, correct):
    """MCC over places, insertion rate, NEC_b and NEC_2 over places, from summed count vectors (any leading shape)."""
    tp, fp_, fn = c[..., 9], c[..., 10], c[..., 11]; tn = correct - fp_
    den = torch.sqrt((tp + fp_) * (tp + fn) * (tn + fp_) * (tn + fn))
    mcc = torch.where(den > 0, (tp * tn - fp_ * fn) / torch.where(den > 0, den, torch.ones_like(den)), torch.zeros_like(den))
    miss, frr = fn / (tp + fn), fp_ / correct
    return [mcc, (c[..., 4] - c[..., 1]) / c[..., 19], miss + frr, miss + 2 * frr]


FLAT = [f"{r} F1" for r in G.RULES] + ["diagnosis error rate", "phone error rate"]
MORE = ["MCC over places", "insertion rate", "NEC_b over places", "NEC_2 over places"]
ALL = FLAT + MORE
measure = lambda c, correct: torch.stack([G.measures(c)[f] for f in FLAT] + extra(c, correct), -1)
point = {n: measure(m.sum(0), CORRECT.sum()) for n, m in M.items()}
for n, m in point.items():  # the stored scores found again
    stored = FC["outputs"][n]
    for f in FLAT + ["MCC over places"]:
        assert abs(float(m[ALL.index(f)]) - stored[f][0]) < 1.5e-6, (n, f, float(m[ALL.index(f)]), stored[f][0])
W = G.weights(files, DRAWS)
draws = {n: torch.round(measure(W @ m, W @ CORRECT) * 1e6) / 1e6 for n, m in M.items()}  # each draw's scores to six decimals, as f1_public.py


def paired(a, b, rows=slice(None), levels=(0.025, 0.975)):
    d = {}
    for i, f in enumerate(ALL):
        x = draws[a][rows, i] - draws[b][rows, i]
        q = torch.quantile(x, torch.tensor(levels, dtype=x.dtype, device=G.DEV))
        d[f] = [round(float(point[a][i] - point[b][i]), 6)] + [round(float(v), 6) for v in q]
    return d


first = paired("released", "base", slice(0, 1000))
for f, v in FC["paired differences"]["released - base"].items():  # the first 1000 draws are f1_public.py's
    assert all(abs(x - y) < 2e-6 for x, y in zip(first[f], v)), (f, first[f], v)
print("checks hold: stored scores found again; the first 1000 draws give back the stored released - base", flush=True)

PAIRS = [("base, 1 random phone after each phone", "base"), ("base, 4 random phones added", "base"),
         ("released, 1 random phone after each phone", "released"), ("released", "other learners' errors"), ("released", "phone prior"),
         ("base", "other learners' errors"), ("base", "phone prior"), ("retrieval", "released"), ("released", "base"),
         ("retrieval", "retrieval, other sentences only"), (TB, TA), ("all 39 phones at each place", "empty output")]
KEY_PAIRS, KEY_MEASURES = PAIRS[:9], ["usual F1", "heard phone F1", "places only F1", "strict F1", "strict with diagnosis F1", "MCC over places"]
m = len(KEY_PAIRS) * len(KEY_MEASURES); alpha = 0.05 / m
res = {"draws": DRAWS, "measures": ALL, "family": {"pairs": [f"{a} - {b}" for a, b in KEY_PAIRS], "measures": KEY_MEASURES, "m": m,
                                                   "Bonferroni level": 1 - alpha},
       "checks": "point scores of f1-controls.json found again; the first 1000 draws give back its paired difference released - base",
       "outputs": {}, "paired differences": {}, "paired differences, Bonferroni": {}}
for n in M:
    res["outputs"][n] = {f: [round(float(point[n][i]), 6)] + [round(float(v), 6) for v in torch.quantile(draws[n][:, i], torch.tensor([0.025, 0.975], dtype=torch.float64, device=G.DEV))]
                         for i, f in enumerate(ALL)}
for a, b in PAIRS:
    res["paired differences"][f"{a} - {b}"] = paired(a, b)
    res["paired differences, Bonferroni"][f"{a} - {b}"] = paired(a, b, levels=(alpha / 2, 1 - alpha / 2))
for p, d in res["paired differences"].items():
    print(f"{p:60s}", " | ".join(f"{f.split(' F1')[0][:8]} {100 * d[f][0]:+.1f} [{100 * d[f][1]:+.1f}, {100 * d[f][2]:+.1f}]" for f in KEY_MEASURES[:5]),
          f"| MCC {d['MCC over places'][0]:+.2f} [{d['MCC over places'][1]:+.2f}, {d['MCC over places'][2]:+.2f}]", flush=True)
(out / "saa").mkdir(exist_ok=True)
(out / "saa" / "f1-key.json").write_text(json.dumps(res, indent=1), encoding="utf8")
