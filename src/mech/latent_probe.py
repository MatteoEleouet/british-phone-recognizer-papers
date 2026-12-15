# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised first run (GPU_VERIFY=1, 2026-12-14) completed under the watchdog; probes, AUCs and draws on CUDA.
"""A trained linear probe of each layer under latent_errors.py's protocol (METHODOLOGY.md §4.66): where does a linear read-out
stop separating the learners heard wrong from those heard right?

latent_errors.py's data, groups and resamplings (shared_context: the learners, the sounds with at least 20 wrong and 20 right
learners, five folds of learners, speaker and sound draws, shuffled labels). Per layer and encoder, one logistic regression over
all sounds (weights shared, one bias per sound), trained on four folds and scored on the fifth: features (frame minus the
speaker's mean, as latent_errors.py) standardised on the training folds, classes weighted to balance, L2 penalty 1e-3 on the mean
loss, L-BFGS (100 iterations, strong Wolfe line search), full batch, float32, on the GPU. One setting, no search. Score: the
held-out logit; AUC of wrong against right within each sound, weighted by pairs, under the speaker and sound draws (the oracle's
stratum_weighted_auc). Known answer: the same with shuffled labels (expected one half).

Usage (run.sh): python latent_probe.py /data /out base k-neutral-cl11-s0 k-synth-cl11-s0   Writes <out>/saa/latent-probe.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import latent_errors as le
from gpu_bootstrap import stratum_weighted_auc
from latent_common import DEV, archive, error_rates, index, interval, membership, over_layers, sample, speaker_order

PENALTY, ITERATIONS = 1e-3, 100


def probe(x, labels, fold, placed):
    """Held-out logits (learners x sounds, NaN where not placed) of the linear probe trained on the other folds."""
    n_learners, n_sounds, size = x.shape
    sound = torch.arange(n_sounds, device=DEV)[None].expand(n_learners, n_sounds)
    score = torch.full(labels.shape, torch.nan, dtype=torch.float64, device=DEV)
    for f in torch.unique(fold).tolist():
        train, test = (fold != f)[:, None] & placed, (fold == f)[:, None] & placed
        X, y, s = x[train], labels[train].float(), sound[train]
        mu, sd = X.mean(0), X.std(0).clamp(min=1e-6)
        X = (X - mu) / sd
        pos = y.sum()
        weight = torch.where(y > 0, len(y) / (2 * pos), len(y) / (2 * (len(y) - pos)))
        w = torch.zeros(size, device=DEV, requires_grad=True)
        b = torch.zeros(n_sounds, device=DEV, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=ITERATIONS, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            z = X @ w + b[s]
            loss = (weight * torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")).mean() + PENALTY / 2 * (w * w).sum()
            loss.backward()
            return loss
        with torch.enable_grad():
            opt.step(closure)
        with torch.no_grad():
            z = ((x[test] - mu) / sd) @ w + b[sound[test]]
            score[test] = z.double()
    return score


def layer_probe(model, layer, frames, means):
    c = le.CONTEXT
    learners, sounds, wrong, shuffled = c["learners"], c["sounds"], c["wrong"], c["shuffled"]
    x_all = torch.as_tensor(frames, device=DEV)[:, sounds].float() - torch.as_tensor(means, device=DEV).float()[:, None]
    x = x_all[learners]
    placed = ~torch.isnan(x[..., 0])
    x = torch.nan_to_num(x)
    n_learners, n_sounds = wrong.shape
    sound = torch.arange(n_sounds, device=DEV).repeat(n_learners)
    owner = torch.arange(n_learners, device=DEV).repeat_interleave(n_sounds)
    auc = lambda score, labels, factors, sound_counts: stratum_weighted_auc(score.ravel(), labels.ravel(), sound, factors, sound_counts)
    samples = {"probe": auc(probe(x, wrong, c["fold"], placed), wrong, [(c["speaker draws"], owner)], c["sound draws"])}
    known = {"probe": float(auc(probe(x, shuffled, c["fold"], placed), shuffled, [(sample(n_learners), owner)], sample(n_sounds))[0])}
    return samples, known


def main(out, models, reading):
    order = speaker_order(out, models)
    disjoint, pooled = membership(reading, order)
    learners = np.concatenate([disjoint["french"], pooled["other learners"]])
    natives = np.concatenate([pooled["uk"], disjoint["english, usa"]])
    heard, _ = error_rates(reading, order)
    with np.load(out / "latent" / f"{models[0]}.npz") as z:
        first = torch.from_numpy(z["frames"][:, :, 0, 0]).to(DEV)
    placed = (~torch.isnan(first[index(learners)])).cpu().numpy()
    wrong_n, right_n = (heard[learners] & placed).sum(0), (~heard[learners] & placed).sum(0)
    sounds = np.array([u for u in reading.reliable if wrong_n[u] >= le.ENOUGH and right_n[u] >= le.ENOUGH])
    del placed, first
    print(len(sounds), "sounds;", int(wrong_n[sounds].sum()), "wrong and", int(right_n[sounds].sum()), "right productions", flush=True)
    le.share(le.shared_context(learners, natives, heard, sounds))
    measured, _ = over_layers(layer_probe, models, out)
    layers = max(layer for _, layer in measured) + 1
    kept, result = {}, {}
    for model in models:
        kept[model] = torch.stack([measured[model, l][0]["probe"].double() for l in range(layers)])  # layers x draws
        result[model] = {"probe": [interval(v) for v in kept[model]], "shuffled": [round(measured[model, l][1]["probe"], 4) for l in range(layers)]}
        print(model, "probe AUC at layers 0, 6, 12, 18, 24:", [result[model]["probe"][l][0] for l in (0, 6, 12, 18, 24) if l < layers],
              "| shuffled:", [result[model]["shuffled"][l] for l in (0, 12, 24) if l < layers], flush=True)
    for model in models[1:]:
        result[model]["minus " + models[0]] = [interval(v) for v in kept[model] - kept[models[0]]]
    result["setting"] = {"penalty": PENALTY, "iterations": ITERATIONS, "sounds": len(sounds), "folds": le.FOLDS,
                         "note": "index: layer 0 (encoder input) to 24; AUC within each sound, weighted by pairs, as latent-errors.json's oracle"}
    (out / "saa").mkdir(exist_ok=True)
    (out / "saa" / "latent-probe.json").write_text(json.dumps(result), encoding="utf8")
    print("written", out / "saa" / "latent-probe.json", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[2]), sys.argv[3:], archive(Path(sys.argv[1]), Path(sys.argv[2])))
