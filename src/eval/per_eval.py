# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED (2026-12-14, supervised run: CPU 9 %, GPU busy; per_eval-morning.json reproduced exactly).
"""The reported phone error rate (METHODOLOGY.md §6.1): greedy CTC decoding of each recognizer's full-precision outputs
(logits.py) on the « asr-val » speakers, against the British labels, with a speaker-level bootstrap (Bisani & Ney
2004) of the difference with the base model.

On the GPU: the greedy decoding (argmax), the edit distances (gpu_score.edit_distances) and every draw's sums. The draws are the
same numpy draws as before (seed 0, rng.choice of the speakers, in the same order), as counts.

Usage (run.sh): python per_eval.py /data /out base <run> <run> ...
Writes <out>/asr/per_eval.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from gpu_score import DEV, edit_distances, raw_logits
from logits_store import has_logits

data, out, models = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
labels = [l for l in json.loads((out / "asr" / "labels.json").read_text(encoding="utf8")) if l["split"] == "asr-val"]
BLANK = 0  # the base vocabulary's <pad>; every run keeps it


@torch.no_grad()
def greedy(path):
    """Greedy CTC decoding: the argmax of every frame, repeats merged, blanks dropped."""
    best = torch.as_tensor(np.asarray(raw_logits(path)), device=DEV).argmax(-1)
    keep = (best != BLANK) & torch.cat([torch.ones(1, dtype=torch.bool, device=DEV), best[1:] != best[:-1]])
    return best[keep].cpu().tolist()


def per_utterance(model):
    """(speaker, edit distance, reference length) of every utterance the recognizer has outputs for."""
    have = [lab for lab in labels if has_logits(out / "logits" / model / Path(lab["wav"]).with_suffix(".bin"))]
    hyps = [greedy(out / "logits" / model / Path(lab["wav"]).with_suffix(".bin")) for lab in have]
    dist = edit_distances(hyps, [lab["ids"] for lab in have]) if have else []
    return [(lab["id"].split("_")[0] + "_" + lab["id"].split("_")[1], int(e), len(lab["ids"])) for lab, e in zip(have, dist)]


results = {m: per_utterance(m) for m in models}
speakers = sorted({s for s, _, _ in results[models[0]]})
rng = np.random.default_rng(0)
out_json = {}
for m in models:
    rows = results[m]
    per = sum(e for _, e, _ in rows) / sum(n for _, _, n in rows)
    entry = {"utterances": len(rows), "per": round(per, 5)}
    if m != models[0] and len(rows) == len(results[models[0]]):
        by = {s: [0, 0, 0] for s in speakers}  # errors model, errors base, phones
        for (s, e, n), (_, e0, _) in zip(rows, results[models[0]]):
            by[s][0] += e; by[s][1] += e0; by[s][2] += n
        at = {s: k for k, s in enumerate(speakers)}
        picks = [rng.choice(speakers, len(speakers)) for _ in range(2000)]
        counts = torch.tensor(np.array([np.bincount([at[s] for s in p], minlength=len(speakers)) for p in picks]), dtype=torch.float64, device=DEV)
        sums = counts @ torch.tensor([by[s] for s in speakers], dtype=torch.float64, device=DEV)  # draws x (errors, base errors, phones)
        diffs = torch.sort((sums[:, 0] - sums[:, 1]) / sums[:, 2]).values.cpu().numpy()
        entry["diff_vs_first_5_50_95"] = [round(float(diffs[int(q * 1999)]), 5) for q in (0.05, 0.5, 0.95)]
    out_json[m] = entry
    print(f"{m:28} PER {per:.4f}  ({len(rows)} utterances)", entry.get("diff_vs_first_5_50_95", ""), flush=True)
(out / "asr" / "per_eval.json").write_text(json.dumps(out_json, indent=1))
