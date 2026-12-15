# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED
"""A picture of the wrong-against-right probe (paper_mech, Figure in the appendix): learners' productions of a few sounds
of the Archive's paragraph, at a few layers, in the base and in the dictionary-label run (seed 0), in two dimensions.

Same frames, learners, labels and folds as latent_errors.py (speaker mean removed, 128 components, FOLDS folds of
learners drawn with FOLD_SEED). Per sound, layer and encoder:
  x: each production's held-out position along the direction from the right centroid to the wrong one, in the space
     whitened by the pooled covariance of wrong and right (shrunk by 0.1), the direction, centroid and whitening fitted on
     the other folds (a linear probe; no production places the line it is read on);
  y: its position on the first principal component of the whitened productions, once that direction (fitted on all) is
     removed (descriptive, unsupervised in what is left);
  numbers: the AUC of x (wrong against right) and the AUC of latent_errors.py's oracle score at this sound alone.
Sounds, chosen by a rule fixed before any of this was computed: for each of /θ/, /ð/, /h/ (French-typical contrasts),
the unit of the paragraph among latent_errors.py's sounds with the largest smaller side (min of wrong and right).
At most SHOWN productions of each side are kept for the plot (drawn with seed 0); the AUCs use every production.
Every fit, projection and AUC runs on the GPU in float64 (latent_common, latent_errors).

Usage (run.sh): python mech_clusters.py /data /out
Writes <out>/saa/mech-clusters.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from latent_common import DEV, archive, error_rates, index, membership, speaker_order
from latent_errors import FOLD_SEED, FOLDS, centroid, oracle, to_units
from saa_common import PARAGRAPH, broad, paragraph_reading

MODELS = ["base", "k-neutral-cl11-s0"]
LAYERS = [0, 6, 12, 18, 24]
PHONES = ["θ", "ð", "h"]
SHOWN = 250


def auc(score, wrong):
    """Probability that a wrong production scores above a right one (ties half): average ranks, as before."""
    ordered = score.sort().values
    ranks = (torch.searchsorted(ordered, score, right=False) + torch.searchsorted(ordered, score, right=True) + 1).double() / 2
    n1, n0 = int(wrong.sum()), int((~wrong).sum())
    return float((ranks[wrong].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def held_out_line(points, wrong, fold):
    """x of the docstring: per fold, the projection on the unit direction from the right to the wrong centroid in the
    whitened space of the other folds, measured from their right centroid. points productions x 1 x size (one sound)."""
    x = torch.empty(len(points), dtype=torch.float64, device=DEV)
    for f in torch.unique(fold).tolist():
        train, test = (fold != f)[:, None], fold == f
        w = to_units(points, [train & wrong, train & ~wrong])[0]
        right, bad = centroid(points, train & ~wrong)[0], centroid(points, train & wrong)[0]
        d = (bad - right) @ w
        x[test] = ((points[test, 0] - right) @ w) @ (d / torch.linalg.norm(d))
    return x


def second_axis(points, wrong):
    """y of the docstring: the first principal component of the whitened productions orthogonal to the full-sample line."""
    w = to_units(points, [wrong, ~wrong])[0]  # pooled covariance of wrong and right, over every production
    z = (points[:, 0] - points[:, 0].mean(0)) @ w
    d = z[wrong[:, 0]].mean(0) - z[~wrong[:, 0]].mean(0)
    d = d / torch.linalg.norm(d)
    z = z - torch.outer(z @ d, d)
    _, _, vt = torch.linalg.svd(z, full_matrices=False)
    return z @ vt[0]


def main(data, out):
    reading = archive(data, out)
    units, unit_word, _, _ = paragraph_reading(data)
    words = [w.strip(".,:;") for w in PARAGRAPH.split()]
    order = speaker_order(out, MODELS)
    disjoint, pooled = membership(reading, order)
    learners = np.concatenate([disjoint["french"], pooled["other learners"]])
    heard, _ = error_rates(reading, order)
    fold_all = np.random.default_rng(FOLD_SEED).permutation(len(learners)) % FOLDS
    sounds = json.loads((out / "saa" / "latent-errors.json").read_text(encoding="utf8"))["sounds"]
    chosen = []
    for phone in PHONES:
        cands = [(min(w, r), u, w, r) for u, w, r in zip(sounds["units"], sounds["wrong"], sounds["right"]) if broad(units[u]) == phone]
        if not cands:
            print(phone, "has no sound with enough of each side", flush=True)
            continue
        _, u, w, r = max(cands)
        chosen.append(u)
        print(phone, "unit", u, "word", words[unit_word[u]], "wrong", w, "right", r, flush=True)
    result = {"setting": {"layers": LAYERS, "models": MODELS, "shown per side": SHOWN, "learners": len(learners)}, "sounds": []}
    frames = {}
    for model in MODELS:
        with np.load(out / "latent" / f"{model}.npz") as z:
            frames[model] = (torch.from_numpy(z["frames"][:, chosen][:, :, LAYERS]).to(DEV).float(), torch.from_numpy(z["means"][:, LAYERS]).to(DEV).float())
        print(model, "read", flush=True)
    rng = np.random.default_rng(0)
    at = index(learners)
    for j, u in enumerate(chosen):
        placed = ~torch.isnan(frames[MODELS[0]][0][at, j, 0, 0])
        placed_host = placed.cpu().numpy()  # which learners have this sound placed: index bookkeeping for the shown sample
        wrong_host = heard[learners, u][placed_host]
        wrong = index(wrong_host)
        fold = index(fold_all[placed_host])
        keep = np.concatenate([rng.permutation(np.where(wrong_host)[0])[:SHOWN], rng.permutation(np.where(~wrong_host)[0])[:SHOWN]])
        shown = index(keep)
        entry = {"unit": int(u), "phone": units[u], "word": words[unit_word[u]], "wrong": int(wrong_host.sum()), "right": int((~wrong_host).sum()),
                 "shown wrong": [bool(v) for v in wrong_host[keep]], "panels": {}}
        for model in MODELS:
            f, m = frames[model]
            for i, layer in enumerate(LAYERS):
                points = (f[at, j, i] - m[at, i])[placed].double()[:, None]  # productions x 1 sound x size
                assert not torch.isnan(points).any(), (model, u, layer)
                x, y = held_out_line(points, wrong[:, None], fold), second_axis(points, wrong[:, None])
                score = oracle(points, wrong[:, None], fold, torch.ones_like(wrong[:, None]))[:, 0]
                entry["panels"][f"{model}|{layer}"] = {
                    "auc, held-out line": round(auc(x, wrong), 4), "auc, oracle": round(auc(score, wrong), 4),
                    "x": torch.round(x[shown], decimals=3).tolist(), "y": torch.round(y[shown], decimals=3).tolist(),
                    "right centre": [round(float(x[~wrong].mean()), 3), round(float(y[~wrong].mean()), 3)],
                    "wrong centre": [round(float(x[wrong].mean()), 3), round(float(y[wrong].mean()), 3)]}
                print(units[u], model, layer, entry["panels"][f"{model}|{layer}"]["auc, held-out line"], entry["panels"][f"{model}|{layer}"]["auc, oracle"], flush=True)
        result["sounds"].append(entry)
    (out / "saa" / "mech-clusters.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
    print("written", out / "saa" / "mech-clusters.json", flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main(Path(sys.argv[1]), Path(sys.argv[2]))
