# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED
"""Where the error is visible inside an encoder (METHODOLOGY.md §4.44): at each sound of the Archive's paragraph, the
learners heard to say it otherwise against those heard to say it as the dictionary does, layer by layer.

Reads latent_frames.py's files; the transcriptions only form the groups. Per layer, over the sounds with at least ENOUGH
learners on each side:
  (a) « distance »: latent_common's distance between the centroid of the wrong productions and that of the right ones,
      whitened by their pooled within-group covariance at that sound and cross-fitted over two halves of the learners of
      each side (drawn once, the same for every encoder);
  (b) « oracle »: each production's squared distance to the centroid of the right ones, the centroid and the whitening
      (pooled covariance of wrong and right) estimated on the other folds of learners (FOLDS, drawn once); AUC of wrong
      against right within each sound, weighted by pairs. « natives »: the squared distance to the centroid of the
      Archive's natives, whitened by the learners' total covariance at that sound: it uses no learner's label.
Covariances are shrunk towards a sphere (SHRINK). « shuffled »: (a) and (b) with wrong and right drawn at random at each
sound (expected: 0 and one half). Resampling learners and sounds: a sound drawn k times counts k times (its pairs are
not counted k squared times).

On the GPU, every sound of a layer at once: a learner's membership of a group at a sound (wrong or right, fold, half) is a
mask learners x sounds, and the covariances, whitenings, centroids and resamplings are batched over the sounds.

Usage (run.sh): python latent_errors.py /data /out base [other encoders, compared with the first]
Writes <out>/saa/latent-errors.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from gpu_bootstrap import stratum_weighted_auc
from latent_common import (DEV, archive, compared, corrected, counts, error_rates, finished, gpu, halves, index, interval, load,
                           membership, over_layers, pooled_covariance, sample, speaker_order, whitening)

ENOUGH, FOLDS, FOLD_SEED, HALF_SEED = 20, 5, 6, 7


def to_units(x, groups):
    """Whitening by the pooled covariance of the groups (masks learners x sounds), at every sound: sounds x size x size."""
    return whitening(pooled_covariance(x, groups))


def centroid(x, mask):
    """Mean of the points of x (learners x sounds x size) in mask (learners x sounds), per sound; float32 as numpy's mean."""
    return torch.where(mask[..., None], x, 0).sum(0) / mask.sum(0)[:, None]


def oracle(x, wrong, fold, placed):
    """Each production's squared distance to the centroid of the right productions, the centroid and the whitening estimated
    on the other folds: no production helps to place the reference it is measured against. learners x sounds, float64,
    NaN where a sound is not placed."""
    score = torch.full(wrong.shape, torch.nan, dtype=torch.float64, device=DEV)
    for f in torch.unique(fold).tolist():
        train, test = (fold != f)[:, None] & placed, (fold == f)[:, None] & placed
        w = to_units(x, [train & wrong, train & ~wrong])
        d = torch.einsum("lsd,sde->lse", (x - centroid(x, train & ~wrong)).double(), w)
        score = torch.where(test, (d ** 2).sum(-1), score)
    return score


def to_natives(x, home, placed):
    """Each production's squared distance to the natives' centroid, whitened by the learners' total covariance (no label)."""
    w = to_units(x, [placed])
    d = torch.einsum("lsd,sde->lse", (x - torch.nanmean(home, 0)).double(), w)
    return torch.where(placed, (d ** 2).sum(-1), torch.nan)


def masked_moments(z, mask, lines):
    """latent_common.moments of the points of z (learners x sounds x size) in mask (learners x sounds) under lines of counts
    (lines x learners): the group may differ from sound to sound."""
    m = mask.float()
    filled = torch.where(mask[..., None], z, 0)
    return finished(lines @ m, lines ** 2 @ m, torch.einsum("ql,lsd->qsd", lines, filled), lines ** 2 @ (filled ** 2).sum(-1))


def wrong_right(x, wrong, half, placed, lines):
    """The cross-fitted distance between the centroids of the wrong and of the right productions under lines of counts
    (lines x learners): the whitening from one half, the centroids and noise terms from the other, both ways averaged.
    lines x sounds."""
    ways = []
    for h in (0, 1):
        mine, held = (half == h) & placed, (half == 1 - h) & placed
        z = torch.einsum("lsd,sde->lse", x, to_units(x, [mine & wrong, mine & ~wrong]).float())
        ways.append(corrected(masked_moments(z, held & wrong, lines), masked_moments(z, held & ~wrong, lines)))
    return (ways[0] + ways[1]) / 2


def share(context):
    global CONTEXT
    CONTEXT = context


def layer_report(model, layer, frames, means):
    """Measures (a) and (b) at one layer of one encoder, under every resampling, and their known answers. frames speakers x
    units x size, means speakers x size (CUDA, float16 as stored)."""
    c = CONTEXT
    learners, sounds, wrong, shuffled = c["learners"], c["sounds"], c["wrong"], c["shuffled"]
    x_all = torch.as_tensor(frames, device=DEV)[:, sounds].float() - torch.as_tensor(means, device=DEV).float()[:, None]
    x, home = x_all[learners], x_all[c["natives"]]
    placed = ~torch.isnan(x[..., 0])
    lines = c["speaker draws"]
    oracle_score = oracle(x, wrong, c["fold"], placed)
    native = to_natives(x, home, placed)
    distance = wrong_right(x, wrong, c["half"], placed, lines)
    mixed = oracle(x, shuffled, c["fold"], placed)
    mixed_distance = wrong_right(x, shuffled, c["shuffled half"], placed, sample(len(learners)))[0]
    n_learners, n_sounds = wrong.shape
    sound = torch.arange(n_sounds, device=DEV).repeat(n_learners)  # learners x sounds, raveled
    owner = torch.arange(n_learners, device=DEV).repeat_interleave(n_sounds)
    auc = lambda score, labels, factors, sound_counts: stratum_weighted_auc(score.ravel(), labels.ravel(), sound, factors, sound_counts)
    w = torch.where(torch.isnan(distance), 0, c["sound draws"])
    samples = {"oracle": auc(oracle_score, wrong, [(lines, owner)], c["sound draws"]),
               "natives": auc(native, wrong, [(lines, owner)], c["sound draws"]),
               "distance": (torch.nan_to_num(distance) * w).sum(1) / w.sum(1)}
    known = {"oracle": float(auc(mixed, shuffled, [(sample(n_learners), owner)], sample(n_sounds))[0]),
             "distance": float(torch.nanmean(mixed_distance))}
    return samples, known


def shared_context(learners, natives, heard, sounds):
    """What every layer of every encoder shares: groups, resamplings, shuffled labels, folds and halves (drawn on the host
    with numpy's generators, as before, then moved to the GPU)."""
    rng = np.random.default_rng(0)
    speaker_draws, sound_draws = counts(rng, len(learners)), counts(rng, len(sounds))
    wrong = heard[learners][:, sounds]  # learners x sounds
    shuffled = np.array([rng.permutation(wrong[:, k]) for k in range(len(sounds))]).T  # the same numbers of wrong and right
    split = lambda labels, seed: np.array([halves([np.where(line)[0], np.where(~line)[0]], len(line), np.random.default_rng((seed, k)))
                                           for k, line in enumerate(labels.T)]).T  # per sound, half of the wrong and half of the right
    fold = np.random.default_rng(FOLD_SEED).permutation(len(learners)) % FOLDS
    return {"learners": index(learners), "natives": index(natives), "sounds": index(sounds), "wrong": index(wrong), "shuffled": index(shuffled),
            "fold": index(fold),
            "half": index(split(wrong, HALF_SEED)), "shuffled half": index(split(shuffled, HALF_SEED)),
            "speaker draws": gpu(speaker_draws), "sound draws": gpu(sound_draws)}


def main(out, models, reading):
    """Reads every encoder's file and writes <out>/saa/latent-errors.json (the keys of earlier encoders kept)."""
    order = speaker_order(out, models)
    disjoint, pooled = membership(reading, order)
    learners = np.concatenate([disjoint["french"], pooled["other learners"]])
    natives = np.concatenate([pooled["uk"], disjoint["english, usa"]])
    heard, _ = error_rates(reading, order)
    with np.load(out / "latent" / f"{models[0]}.npz") as z:
        first = torch.from_numpy(z["frames"][:, :, 0, 0]).to(DEV)  # which sounds are placed (the same in every layer)
    placed = (~torch.isnan(first[index(learners)])).cpu().numpy()
    wrong_n, right_n = (heard[learners] & placed).sum(0), (~heard[learners] & placed).sum(0)  # counts of labels
    sounds = np.array([u for u in reading.reliable if wrong_n[u] >= ENOUGH and right_n[u] >= ENOUGH])
    del placed, first
    print(len(sounds), "sounds of", len(reading.reliable), "reliable ones;", int(wrong_n[sounds].sum()), "wrong and", int(right_n[sounds].sum()), "right productions", flush=True)
    share(shared_context(learners, natives, heard, sounds))
    with torch.no_grad():
        measured, _ = over_layers(layer_report, models, out)
    layers = max(layer for _, layer in measured) + 1
    kept, result = {}, {}
    for model in models:
        entries = [measured[model, layer] for layer in range(layers)]
        kept[model] = {name: torch.stack([samples[name].double() for samples, _ in entries]) for name in ("oracle", "natives", "distance")}  # layers x draws
        result[model] = {name: [interval(v) for v in values] for name, values in kept[model].items()}
        result[model]["shuffled"] = {name: [round(known[name], 4) for _, known in entries] for name in ("oracle", "distance")}
        print(model, "oracle AUC at layers 0, 6, 12, 18, 24:", [result[model]["oracle"][l][0] for l in (0, 6, 12, 18, 24) if l < layers],
              "| shuffled:", [result[model]["shuffled"]["oracle"][l] for l in (0, 12, 24) if l < layers], flush=True)
    for model, others in compared(models).items():
        for other in others:
            result[model]["minus " + other] = {name: [interval(v) for v in values - kept[other][name]] for name, values in kept[model].items()}
    result["sounds"] = {"units": sounds.tolist(), "wrong": wrong_n[sounds].tolist(), "right": right_n[sounds].tolist()}
    target = out / "saa" / "latent-errors.json"
    previous = json.loads(target.read_text(encoding="utf8")) if target.exists() else {}
    target.write_text(json.dumps(previous | result, ensure_ascii=False), encoding="utf8")
    print("written", target, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[2]), sys.argv[3:], archive(Path(sys.argv[1]), Path(sys.argv[2])))
