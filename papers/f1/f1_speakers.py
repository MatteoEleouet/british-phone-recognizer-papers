# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED (measure.sh, 2026-12-14): alignments and counts (f1_public.run) and per-speaker sums on CUDA; f1-speakers.json reproduced.
"""Per-speaker scores of the key comparisons, with the scorer of f1_public.py: each output's counts are summed over the 150
recordings of each of the six test speakers and scored under every rule. A pooled bootstrap over six speakers is optimistic; this
shows the six speakers one by one, and counts the speakers whose difference changes sign between the usual and the strict rule.

Comparisons: retrieval - released, released - base, TIMIT B - TIMIT A, and one random phone after each phone (mean of the 5 draws of
f1_public.py, random.Random(i)) minus the unpadded output, for the base and for the released hypotheses.

On the GPU: every alignment and count of the scorer (f1_public.run, i.e. f1_protocol.counts: the Needleman-Wunsch tables and the
walk back of f1_protocol.align for many pairs at once, then judge's rules over every event), and the per-speaker sums. The
pooled scores of every output must equal the stored ones.

Usage: ./run.sh paper_f1/f1_speakers.py   Writes /out/saa/f1-speakers.json (copied into paper_f1/results/).
"""
import json
import random
import sys
from pathlib import Path

data, out = Path(sys.argv[1]), Path(sys.argv[2])
paper = Path(__file__).resolve().parent
sys.argv = [sys.argv[0], str(data), "/tmp"]  # f1_protocol and f1_public read their folders at import
sys.path.insert(0, str(paper.parents[1])); sys.path.insert(0, str(paper.parents[1] / "src" / "core")); sys.path.insert(0, str(paper.parents[1] / "src" / "f1"))
import pyarrow.parquet as pq
import torch

import f1_public as fp

DEV = "cuda"
Q = json.loads((paper / "results" / "f1-public.json").read_text(encoding="utf8"))
HY = json.loads((paper / "results" / "f1-hypotheses.json").read_text(encoding="utf8"))
test = pq.read_table(data / "l2arctic-manual" / "test.parquet", columns=["speaker_id", "utterance_id", "manual_events"]).to_pylist()
truth = {fp.key(r): fp.events(r) for r in test}; files = sorted(truth)
theirs, _ = fp.released(fp.SOURCE.read_text(encoding="utf8"))
OTH = HY["other public recognizers, greedy decoding mapped to the 39 phones"]
TA, TB = "vitouphy/wav2vec2-xls-r-300m-timit-phoneme", "jimregan/wav2vec2-xls-r-300m-phoneme-timit"
H = {"released": {k: theirs[k][1] for k in files}, "base": HY["base recognizer"], "retrieval": HY["retrieval re-implemented"], "TIMIT A": OTH[TA], "TIMIT B": OTH[TB]}
for n in ("base", "released"):
    for i in range(fp.REPEATS):
        H[f"{n}, padded, draw {i}"] = {k: fp.pad(H[n][k], 1, 1.0, random.Random(i)) for k in files}

speaker = [k.split("_", 1)[0] for k in files]; SPEAKERS = sorted(set(speaker))
sp_index = torch.tensor([SPEAKERS.index(s) for s in speaker], device=DEV)
counts = lambda h: fp.run(truth, h, files)  # every alignment and count on the GPU (f1_protocol.counts)
M = {n: counts(h) for n, h in H.items() if ", padded, draw" not in n}
for n in ("base", "released"):
    M[f"{n}, 1 random phone after each phone"] = torch.stack([counts(H[f"{n}, padded, draw {i}"]) for i in range(fp.REPEATS)]).mean(0)
STORED = {"released": Q["outputs"]["released"], "base": Q["outputs"]["base"], "retrieval": Q["outputs"]["retrieval"],
          "base, 1 random phone after each phone": Q["padding"]["base"]["1.0"], "released, 1 random phone after each phone": Q["padding"]["released"]["1.0"]}
for n, q in STORED.items():  # the scorer finds the stored pooled scores again
    s = fp.scores(M[n].sum(0).tolist())
    assert all(abs(s[r][0] - q[r][0]) < 1e-6 for r in fp.RULES), n

by_speaker = {n: torch.zeros((len(SPEAKERS), m.shape[1]), dtype=torch.float64, device=DEV).index_add_(0, sp_index, m).tolist() for n, m in M.items()}
per = {n: {sp: fp.flat(fp.scores(c[i])) for i, sp in enumerate(SPEAKERS)} for n, c in by_speaker.items()}
PAIRS = [("retrieval", "released"), ("released", "base"), ("TIMIT B", "TIMIT A"),
         ("base, 1 random phone after each phone", "base"), ("released, 1 random phone after each phone", "released")]
U, S = fp.FLAT.index("usual F1"), fp.FLAT.index("strict F1")
res = {"speakers": SPEAKERS, "measures": fp.FLAT, "outputs": {n: {sp: [round(x, 6) for x in v] for sp, v in d.items()} for n, d in per.items()},
       "differences": {}, "checks": "pooled scores of every output found again"}
for a, b in PAIRS:
    d = {sp: [round(x - y, 6) for x, y in zip(per[a][sp], per[b][sp])] for sp in SPEAKERS}
    res["differences"][f"{a} - {b}"] = {"by speaker": d,
                                        "speakers with usual > 0": sum(v[U] > 0 for v in d.values()), "speakers with strict > 0": sum(v[S] > 0 for v in d.values()),
                                        "speakers whose sign differs between usual and strict": sum((v[U] > 0) != (v[S] > 0) for v in d.values())}
    print(f"{a} - {b}", {sp: [round(100 * v[U], 1), round(100 * v[S], 1)] for sp, v in d.items()}, flush=True)
(out / "saa").mkdir(exist_ok=True)
(out / "saa" / "f1-speakers.json").write_text(json.dumps(res, indent=1), encoding="utf8")
