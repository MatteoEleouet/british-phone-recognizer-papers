# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED (measure.sh, 2026-12-14): alignments, counts, the added-phone split and the resamplings on CUDA; f1-revision.json reproduced.
"""Further measurements with the scorer of f1_public.py and the same 1000 joint resamplings of speakers and sentences
(rebuilt from the same seed; checked against a stored paired difference first). On the GPU: every alignment and count
(f1_protocol.counts), the split of added phones below, the scores of every resampling and their percentiles (f1_public.py's).

1. Added phones split. The intermediate rule adds one false rejection per output phone that the heard-output alignment (alpha)
   pairs with no heard phone (A). Some of these sit at a canonical place the learner deleted: the canonical-output alignment
   (beta) pairs them with that canonical phone, and the usual walk has already judged the deletion with them (a false acceptance
   when the phone is the canonical one). A = A_del (paired by beta with a deleted canonical phone) + A_add (the rest); the
   intermediate F1 is also given with A_add alone. The rule itself is unchanged.
2. Paired differences: phone prior - base (the prior rebuilt as f1_public.py builds it, its scores checked against the stored
   ones); one random phone after each phone - unpadded, for the base, the released hypotheses and the four other public
   recognizers (the draws of f1_public.py's padding at p = 1, rebuilt from their seeds); two and four random phones after
   each phone of the base (the stored draws) - base; TIMIT B - TIMIT A, TIMIT B - HuPER.

Usage: ./run.sh paper_f1/f1_revision.py   Reads paper_f1/results/f1-public.json and f1-hypotheses.json; writes
/out/saa/f1-revision.json (copied into paper_f1/results/).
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

import f1_protocol
import f1_public as fp

Q = json.loads((paper / "results" / "f1-public.json").read_text(encoding="utf8"))
HY = json.loads((paper / "results" / "f1-hypotheses.json").read_text(encoding="utf8"))
test = pq.read_table(data / "l2arctic-manual" / "test.parquet", columns=["speaker_id", "utterance_id", "manual_events"]).to_pylist()
train = pq.read_table(data / "l2arctic-manual" / "train.parquet", columns=["speaker_id", "utterance_id", "manual_events"]).to_pylist()
truth = {fp.key(r): fp.events(r) for r in test}; files = sorted(truth)
theirs, _ = fp.released(fp.SOURCE.read_text(encoding="utf8"))
OTH = HY["other public recognizers, greedy decoding mapped to the 39 phones"]
H = {"released": {k: theirs[k][1] for k in files}, "base": HY["base recognizer"], "retrieval": HY["retrieval re-implemented"], **OTH}
prior = fp.phone_prior([fp.events(r) for r in train], Q["phone prior"]["limit"])
H["phone prior"] = {k: prior(truth[k]) for k in files}


@torch.no_grad()
def split(hyp):
    """A, A_del and how many of A_del give the deleted canonical phone, summed over the files, on the GPU: the output phones that
    alpha pairs with no heard phone; among them those that beta pairs with a canonical phone the learner deleted."""
    a = f1_protocol.Aligned([(truth[k], hyp[k]) for k in files]); nR = len(a.R) - 1
    lone = a.bgapH >= 0
    paired = a.amapR[:nR] >= 0; where = torch.arange(nR, device=a.R.device)
    at = torch.full((len(a.Y),), -1, dtype=torch.long, device=a.R.device)  # the canonical place beta pairs each output phone with
    at[(a.oY[a.r_job] + a.amapR[:nR])[paired]] = where[paired]
    deleted = torch.zeros(nR + 1, dtype=torch.bool, device=a.R.device); deleted[a.r_at[a.has_c & ~a.has_p]] = True
    at = at[:-1]; dl = lone & (at >= 0) & deleted[at.clamp(min=0)]
    dc = dl & (a.Y[:-1] == a.R[at.clamp(min=0)])
    return int(lone.sum()), int(dl.sum()), int(dc.sum())


res = {}
M = {n: fp.run(truth, h, files) for n, h in H.items()}
for n, m in M.items():  # the scorer finds the stored scores again
    s = fp.pooled(m)
    assert all(abs(s[r][0] - Q["outputs"][n][r][0]) < 1e-6 for r in fp.RULES), n
res["added phones"] = {}
for n in ("released", "retrieval", "base", *OTH):
    a, d, dc = split(H[n])
    c = M[n].sum(0).cpu().numpy(); tr, fr, fa = c[0:3]
    assert abs((c[4] - fr) - a) < 0.5, n  # the intermediate rule's extra false rejections are A
    f1 = lambda extra: 2 * tr / (2 * tr + fr + extra + fa)
    res["added phones"][n] = {"A": a, "A at deleted canonical places": d, "of which the deleted canonical phone": dc, "A, the rest": a - d,
                              "usual F1": f1(0), "intermediate F1": f1(a), "intermediate F1, the rest only": f1(a - d)}
    print(n, res["added phones"][n], flush=True)
padded = {}
for n in ("base", "released", *OTH):
    padded[n] = fp.mean_of([fp.run(truth, {k: fp.pad(H[n][k], 1, 1.0, random.Random(i)) for k in files}, files) for i in range(fp.REPEATS)])
    s = fp.pooled(padded[n])
    assert all(abs(s[r][0] - Q["padding"][n]["1.0"][r][0]) < 1e-6 for r in fp.RULES), n
PADDED = HY["padded (draw i uses random.Random(i), or random.Random(100 n + i) for n phones after every phone)"]
for n in (2, 4):  # n random phones after every phone of the base, the stored draws
    name = f"base, {n} random phones added"
    padded[name] = fp.mean_of([fp.run(truth, h, files) for h in PADDED[name]])
    s = fp.pooled(padded[name])
    assert all(abs(s[r][0] - Q["outputs"][name][r][0]) < 1e-6 for r in fp.RULES), name

# The resamplings of f1_public.py, rebuilt; one stored paired difference is found again before anything is read.
W = fp.resamplings(files)


def paired(a, b):
    pa, pb = fp.flat(fp.pooled(a)), fp.flat(fp.pooled(b))
    return dict(zip(fp.FLAT, fp.iv([x - y for x, y in zip(pa, pb)], fp.flat_all(W @ a) - fp.flat_all(W @ b))))


check = paired(M["released"], M["base"])
assert all(abs(check[f][i] - Q["paired differences"]["released - base"][f][i]) < 1e-6 for f in fp.FLAT for i in range(3)), "the resamplings differ"
TA, TB, HU = "vitouphy/wav2vec2-xls-r-300m-timit-phoneme", "jimregan/wav2vec2-xls-r-300m-phoneme-timit", "huper29/huper_recognizer"
res["paired differences"] = {"phone prior - base": paired(M["phone prior"], M["base"]), f"{TB} - {TA}": paired(M[TB], M[TA]), f"{TB} - {HU}": paired(M[TB], M[HU])}
for n in padded:
    if n.startswith("base, "):
        res["paired differences"][f"{n} - base"] = paired(padded[n], M["base"])
    else:
        res["paired differences"][f"{n}, 1 random phone after each phone - {n}"] = paired(padded[n], M[n])
for p, d in res["paired differences"].items():
    print(p, {f: [round(100 * x, 1) for x in v] for f, v in d.items()}, flush=True)
res["checks"] = "scores of every output and padding found again; paired difference released - base found again from the rebuilt resamplings"
(out / "saa").mkdir(exist_ok=True)
(out / "saa" / "f1-revision.json").write_text(json.dumps(res, indent=1), encoding="utf8")
