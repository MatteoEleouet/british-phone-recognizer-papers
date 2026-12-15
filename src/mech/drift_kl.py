# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised run (GPU_VERIFY=1) finished unstopped 2026-12-14 (10-11 % CPU, GPU busy); KL, decoding, edit distances and AUCs on CUDA; output checked against the saved JSON (GPU_PORT.md).
"""How far each fine-tuned recognizer's outputs moved from the base's, on learners and on natives, against what it lost
in detection (METHODOLOGY.md §4.42, prediction A). No training, no Fisher: outputs already stored.

For every recognizer that shares the base's outputs (same vocabulary, read on whole utterances, trained without
L2-ARCTIC speech) and has scores cached by core_eval.py: the mean over frames of KL(base || recognizer) on L2-ARCTIC
utterances (learners), on the Archive's French learners and on its natives of the United Kingdom, and the loss of
phone-stratified AUC on L2-ARCTIC (base - recognizer). On the GPU: the frame KL (float64 log posteriors, gpu_score.log_post) and
the AUCs (gpu_bootstrap.StrataGPU, every weight 1).

Usage (run.sh): python drift_kl.py /data /out
Writes <out>/saa/drift-kl.json.
"""
import json
import random
import re
import sys

import numpy as np
import torch

from core_eval import L2A, french, l_err, l_ph, out, speakers
from gpu_bootstrap import StrataGPU
from gpu_score import log_post, raw_logits
from logits_store import has_logits

UTTERANCES = 400
TRAINED_ON_NATIVES = ("k-", "l-asr", "f1-", "d1-", "d2-", "r1-", "wise-")  # rounds without learners' speech in training
READ_OTHERWISE = re.compile(r"-w\d+|-b\d+|broad|@|\+")  # read through a window, with merged outputs, or a fusion
logits = out / "logits"
sample = random.Random(0).sample(sorted({u for u, _, _ in L2A}), UTTERANCES)
natives = sorted(s for s, v in speakers.items() if "uk" in v["groups"])
FILES = {"learners": [("l2a", u) for u in sample], "french": [("saa", s) for s in french], "natives": [("saa", s) for s in natives]}
BASE = {(corpus, uid): None for files in FILES.values() for corpus, uid in files}


@torch.no_grad()
def kl_from_base(run):
    """Mean frame KL(base || run) on each set, or None when an output is missing or of another shape."""
    result = {}
    for name, files in FILES.items():
        total = torch.zeros((), dtype=torch.float64, device="cuda"); frames = 0
        for corpus, uid in files:
            path = logits / run / corpus / f"{uid}.bin"
            if not has_logits(path):
                return None
            if BASE[corpus, uid] is None:
                BASE[corpus, uid] = log_post(raw_logits(logits / "base" / corpus / f"{uid}.bin"))
            p, q = BASE[corpus, uid], log_post(raw_logits(path))
            if p.shape != q.shape:
                return None
            total += (p.exp() * (p - q)).sum()
            frames += len(p)
        result[name] = float(total) / frames
    return result


def auc(run):
    score = np.load(out / "core" / f"{run}.npz")["l2a"]
    return float(StrataGPU(score, l_err, l_ph).auc([(np.ones((1, len(score))), np.arange(len(score)))])[0])


def spearman(a, b):
    rank = lambda v: torch.argsort(torch.argsort(torch.as_tensor(v, dtype=torch.float64, device="cuda"), stable=True), stable=True).double()
    return float(torch.corrcoef(torch.stack([rank(a), rank(b)]))[0, 1])


if __name__ == "__main__":
    runs = sorted(d.name for d in logits.iterdir() if d.name.startswith(TRAINED_ON_NATIVES) and not READ_OTHERWISE.search(d.name)
                  and not (d / "vocab.json").exists() and (out / "core" / f"{d.name}.npz").exists())
    drift = {run: kl for run in runs for kl in [kl_from_base(run)] if kl}
    base = auc("base")
    rows = {run: kl | {"auc lost": base - auc(run)} for run, kl in drift.items()}
    lost = [r["auc lost"] for r in rows.values()]
    report = {"recognizers": rows, "base auc": base,
              "spearman with the auc lost": {name: spearman([r[name] for r in rows.values()], lost) for name in FILES}}
    (out / "saa" / "drift-kl.json").write_text(json.dumps(report, indent=1), encoding="utf8")
    print(len(rows), "recognizers; Spearman of KL with the AUC lost on L2-ARCTIC:", {k: round(v, 3) for k, v in report["spearman with the auc lost"].items()})
    for run, r in sorted(rows.items(), key=lambda x: x[1]["learners"]):
        print(f"{run:34} KL learners {r['learners']:.3f}  french {r['french']:.3f}  natives {r['natives']:.3f}  AUC lost {r['auc lost']:+.3f}")
