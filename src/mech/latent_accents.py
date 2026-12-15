# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED
"""Accent groups inside an encoder (METHODOLOGY.md §4.40): how far apart the natives of England, the French learners
and the learners of other first languages lie, sound by sound and layer by layer, and how fine-tuning moves them.

Reads latent_frames.py's files. At one sound and one layer, a speaker is one point (the speaker's mean frame removed).
The distance between two groups is the squared distance between their centroids in units of the spread inside the
groups, with the part that sampling noise alone would give subtracted:

    d2(A, B) = |m_A - m_B|^2 - v_A / n_A - v_B / n_B        (after whitening by the pooled within-group covariance)

where v is the summed variance of the group's points. The within-group covariance is pooled over the disjoint groups and
shrunk towards a sphere (SHRINK). It is cross-fitted (latent_common): estimated on one half of the speakers of every
group, the centroids and v on the other half, the two ways averaged; so d2 is zero on average for two samples of one
population, and can be negative. The whitening is kept fixed while speakers and sounds are resampled; the pairs with the
14 natives of England also get a delete-one-speaker jackknife standard error (near zero the bootstrap of a squared norm
is too wide). Known answers: two random halves of one group (expected 0), and the same halves after a shift of squared
length one under the spread of the other groups is planted in the raw points of one of them (« moved by one », expected
about 1: it says how far the estimated whitening's unit is from the population's); the shrinkage's effect on England -
French is given for the first encoder.

Every layer is computed on the GPU (latent_common), one after the other; the resamplings, halves and splits are drawn on
the host with the same numpy generators as before, and applied as lines of counts.

Usage (run.sh): python latent_accents.py /data /out base [other encoders, compared with the first]
Writes <out>/saa/latent.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from latent_common import (DEV, DRAWS, archive, compared, corrected, counts, differences, error_rates, gpu, halves, index,
                           interval, jackknife_se, left_out_between, membership, moments, over_layers, over_units,
                           pooled_covariance, prepared, resampled_between, sample, speaker_order, whiten, whitening)

OFTEN, RARELY, SPLITS, HALF_SEED = 0.2, 0.05, 20, 4
SHRINKS = (0.01, 0.1, 0.3)  # sensitivity of England - French to the shrinkage, first encoder
PAIRS = (("england", "french"), ("england", "other learners"), ("uk", "french"), ("english, usa", "french"), ("english, usa", "other learners"))
JACKKNIFED = ("england", "uk")  # the pairs whose first group holds the 14 natives of England
KNOWN = ("french", "other learners", "english, usa")  # the groups the measure is checked on


def shared_context(disjoint, groups, heard, n_errors, reliable, first):
    """What every layer of every encoder shares: groups, halves, resamplings, sets of units (the same for all encoders,
    so differences between encoders are taken within a draw). Drawn on the host with numpy's generators, then moved to
    the GPU."""
    size, n_units = len(heard), heard.shape[1]
    rng = np.random.default_rng(0)
    draws = {}
    for a, b in PAIRS:  # per pair: how many times each speaker of the two groups and each reliable unit is drawn
        picked = np.zeros((DRAWS + 1, n_units), np.float32)
        picked[:, reliable] = counts(rng, len(reliable))
        draws[a, b] = (gpu(counts(rng, len(groups[a]))), gpu(counts(rng, len(groups[b]))), gpu(picked))
    on = np.zeros(n_units, bool)
    on[reliable] = True
    sets = {}
    for a, b in PAIRS:
        rate = heard[groups[b]].mean(0)
        sets[a, b] = {"reliable": on, "where they err": on & (rate >= OFTEN), "where they are right": on & (rate < RARELY)}
    taken, strata = np.zeros(size, bool), []
    for rows in groups.values():  # each speaker's stratum: the first group that holds it (the disjoint ones come first)
        strata.append(rows[~taken[rows]])
        taken[rows] = True
    strata.append(np.where(~taken)[0])
    splits = {}
    for group in KNOWN:
        rng = np.random.default_rng(1)
        n = len(groups[group])
        splits[group] = np.zeros((SPLITS, n), bool)
        for line in splits[group]:
            line[rng.permutation(n)[:n // 2]] = True
    halves_draws = {group: (gpu(counts(np.random.default_rng(2), len(groups[group][::2]))), gpu(counts(np.random.default_rng(3), len(groups[group][1::2]))))
                    for group in ("french", "other learners")}
    return {"disjoint": disjoint, "groups": groups, "heard": heard, "n_errors": n_errors, "reliable": reliable, "first": first,
            "draws": draws, "sets": {key: {name: gpu(inside) for name, inside in value.items()} for key, value in sets.items()},
            "half": halves(strata, size, np.random.default_rng(HALF_SEED)), "splits": splits, "halves draws": halves_draws}


def share(context):
    global CONTEXT
    CONTEXT = context


def to_centroid(z, rows, reference):
    """Each speaker's mean squared distance to the centroid of a disjoint group over the reliable units."""
    centroid = torch.nanmean(z[index(reference)], 0)
    return torch.nanmean(((z[index(rows)] - centroid) ** 2).sum(-1)[:, index(CONTEXT["reliable"])], 1)


def cosines(raw):
    """The published measure (Törö, Suni, Šimko 2026, arXiv:2612.05214): each dimension z-scored over the speakers, then the
    cosine distance between the two groups' centroids; here at each reliable unit (all at once), averaged over them. No
    speaker's mean removed, no account of the spread inside the groups nor of their sizes."""
    groups = CONTEXT["groups"]
    pairs = {f"{a} - {b}": (groups[a], groups[b]) for a, b in PAIRS} | {"french halves": (groups["french"][::2], groups["french"][1::2])}
    x = raw[:, index(CONTEXT["reliable"])]  # speakers x reliable units x size
    centre = torch.nanmean(x, 0)
    scored = (x - centre) / torch.nanmean((x - centre) ** 2, 0).sqrt()  # numpy's nanstd: ddof 0
    result = {}
    for key, (rows_a, rows_b) in pairs.items():
        a, b = torch.nanmean(scored[index(rows_a)], 0), torch.nanmean(scored[index(rows_b)], 0)
        distance = 1 - (a * b).sum(-1) / ((a * a).sum(-1) * (b * b).sum(-1)).sqrt()
        result[key] = round(float(torch.nanmean(distance.double())), 4)
    return result


def spearman(a, b, weights=None):
    """Spearman correlation with average ranks for ties, for each line of a (lines x items, or one line) against b
    (items, or lines x items). With weights (a unit drawn k times by a resampling, lines x items), each item counts k
    times, ranks included: the same as repeating it k times and ranking the repeated values. Items where a or b is NaN
    or the weight 0 are left out; fewer than three left gives NaN. float64; one value per line."""
    a = torch.as_tensor(a, device=DEV).double()
    a = a[None] if a.dim() == 1 else a
    b = torch.as_tensor(b, device=DEV).double().expand_as(a)
    w = torch.ones_like(a) if weights is None else torch.as_tensor(weights, device=DEV).double().expand_as(a)
    keep = ~(torch.isnan(a) | torch.isnan(b)) & (w > 0)
    w = torch.where(keep, w, 0)

    def ranks(v):
        """Average ranks of values each counted w times: mass of the smaller values plus half the mass of the equal ones."""
        v = torch.where(keep, v, torch.inf)
        ordered, order = v.sort(1)
        mass = torch.cat([torch.zeros_like(w[:, :1]), w.gather(1, order).cumsum(1)], 1)
        below = mass.gather(1, torch.searchsorted(ordered, v, right=False))
        upto = mass.gather(1, torch.searchsorted(ordered, v, right=True))
        return below + (upto - below + 1) / 2

    share = w / w.sum(1, keepdim=True)
    ra, rb = ranks(a), ranks(b)
    ra, rb = ra - (share * ra).sum(1, keepdim=True), rb - (share * rb).sum(1, keepdim=True)
    ra, rb = torch.where(keep, ra, 0), torch.where(keep, rb, 0)
    rho = (share * ra * rb).sum(1) / ((share * ra * ra).sum(1) * (share * rb * rb).sum(1)).sqrt()
    return torch.where(keep.sum(1) >= 3, rho, torch.nan)


def planted_shift(x, group):
    """Per unit, a shift of squared Mahalanobis length one under the pooled within-group covariance of the disjoint groups
    that share no speaker with the group (its own spread is not used): along a direction drawn from that covariance,
    the same draw for every encoder. units x size, in the raw space (float64)."""
    disjoint, rows = CONTEXT["disjoint"], CONTEXT["groups"][group]
    others = [r for r in disjoint.values() if not np.intersect1d(r, rows).size]
    values, vectors = torch.linalg.eigh(pooled_covariance(x, others))
    draw = gpu(np.random.default_rng(5).standard_normal(x.shape[1:]), torch.float64)
    direction = torch.einsum("ude,ue->ud", vectors, values.clamp(min=0).sqrt() * draw)
    return direction / torch.linalg.norm(draw, dim=1, keepdim=True)


def half_report(x, h, shifts, sensitivity):
    """Everything distance-like with the whitening from half h of the speakers and the points of the other half:
    lines x units per key, averaged over the two halves by layer_report."""
    c = CONTEXT
    groups, disjoint, half = c["groups"], c["disjoint"], c["half"]
    held = lambda rows: rows[half[rows] == 1 - h]

    def between(z, rows_a, rows_b, lines_a=None, lines_b=None, shift=0):
        """resampled_between the held-out speakers of two sets of rows; lines: counts over each whole set (None: as it is)."""
        keep_a, keep_b = half[rows_a] == 1 - h, half[rows_b] == 1 - h
        lines_a = sample(len(rows_a)) if lines_a is None else gpu(lines_a)
        lines_b = sample(len(rows_b)) if lines_b is None else gpu(lines_b)
        return resampled_between(z[index(rows_a[keep_a])], z[index(rows_b[keep_b])], lines_a[:, index(keep_a)], lines_b[:, index(keep_b)], shift)

    cov = pooled_covariance(x, [rows[half[rows] == h] for rows in disjoint.values()])
    w = whitening(cov)
    z = whiten(x, w)
    result = {}
    for a, b in PAIRS:
        counts_a, counts_b, _ = c["draws"][a, b]
        result["pair", a, b] = between(z, groups[a], groups[b], counts_a, counts_b)
        if a in JACKKNIFED:
            result["deleted", a, b] = left_out_between(z[index(held(groups[a]))], z[index(held(groups[b]))])
    names = list(disjoint)
    whole = [moments(prepared(z[index(held(rows))]), sample(len(held(rows)))) for rows in disjoint.values()]
    result["map"] = torch.stack([torch.stack([corrected(whole[i], whole[j])[0] for j in range(len(names))]) for i in range(len(names))])
    for group in KNOWN:  # the SPLITS splits as lines of counts 0 or 1 over the group's rows
        rows, split = groups[group], c["splits"][group]
        shift = torch.einsum("ud,ude->ue", shifts[group], w)  # the raw shift seen through this half's whitening
        result["same", group] = between(z, rows, rows, split.astype(np.float32), (~split).astype(np.float32))
        result["moved", group] = between(z, rows, rows, split.astype(np.float32), (~split).astype(np.float32), shift=shift)
    for group, (counts_one, counts_two) in c["halves draws"].items():
        result["halves", group] = between(z, groups[group][::2], groups[group][1::2], counts_one, counts_two)
    for learners in ("french", "other learners"):
        result["far", learners] = to_centroid(z, held(groups[learners]), groups["england"])
    if sensitivity:  # only the two groups' held-out speakers are whitened again
        (a, b), (counts_a, counts_b, _) = (groups["england"], groups["french"]), c["draws"]["england", "french"]
        for shrink in SHRINKS:
            ws = whitening(cov, shrink)
            result["shrink", shrink] = resampled_between(whiten(x[index(held(a))], ws), whiten(x[index(held(b))], ws),
                                                         counts_a[:, index(half[a] == 1 - h)], counts_b[:, index(half[b] == 1 - h)])
    return result


def layer_report(model, layer, frames, means):
    """Everything measured at one layer of one encoder: frames speakers x units x size (CUDA, float16 as stored, NaN where
    a sound is not placed), means speakers x size. Returns the layer's entry, the resamplings of each profile (to compare
    encoders draw by draw) and the jackknife's deletions."""
    c = CONTEXT
    groups, half, reliable = c["groups"], c["half"], c["reliable"]
    on = index(reliable)
    raw = torch.as_tensor(frames, device=DEV).float()
    entry = {"cosine": cosines(raw), "profile": {}, "by unit": {}, "units and errors": {}, "known answers": {}, "speakers and errors": {}}
    x = raw - torch.as_tensor(means, device=DEV).float()[:, None]
    del raw
    shifts = {group: planted_shift(x, group) for group in KNOWN}
    parts = [half_report(x, h, shifts, model == c["first"]) for h in (0, 1)]
    del x
    both = lambda key: (parts[0][key] + parts[1][key]) / 2  # the two ways of cross-fitting, averaged
    for group in KNOWN:
        same, moved = (torch.nanmean(both((name, group))[:, on], 1) for name in ("same", "moved"))
        entry["known answers"][group] = {"same group": [round(float(same.mean()), 4), round(float(same.std(unbiased=False)), 4)],
                                         "moved by one": [round(float(moved.mean()), 4), round(float(moved.std(unbiased=False)), 4)]}
    for group in c["halves draws"]:
        entry["known answers"][group]["halves, interval"] = interval(over_units(both(("halves", group)), c["draws"]["england", "french"][2]))
    mapped = torch.nanmean(both("map")[:, :, on], 2).tolist()
    entry["map"] = [[round(v, 3) if a != b else 0.0 for b, v in enumerate(line)] for a, line in enumerate(mapped)]
    samples, deleted = {}, {}
    for a, b in PAIRS:
        key = f"{a} - {b}"
        _, _, picked = c["draws"][a, b]
        per_unit = both(("pair", a, b))  # draws x units
        rate = gpu(c["heard"][groups[b]].mean(0), torch.float64)
        entry["profile"][key] = {}
        for name, inside in c["sets"][a, b].items():
            samples[key, name] = over_units(per_unit, picked * inside)
            entry["profile"][key][name] = interval(samples[key, name])
            if a in JACKKNIFED:  # a speaker left out changes the half that holds it; the other half stays as it is
                deleted[key, name] = [torch.cat([over_units(((parts[h]["deleted", a, b][side] + parts[1 - h]["pair", a, b][:1]) / 2).double(), inside[None])
                                                 for h in (0, 1)]) for side in (0, 1)]
                entry["profile"][key][name + ", jackknife se"] = jackknife_se(deleted[key, name])
        entry["by unit"][key] = [None if np.isnan(v) else round(v, 3) for v in per_unit[0].tolist()]
        entry["units and errors"][key] = interval(spearman(per_unit, rate, picked))
    for learners in ("french", "other learners"):
        rows = groups[learners]
        far = torch.empty(len(rows), dtype=torch.float32, device=DEV)
        for h in (0, 1):  # each learner seen through the whitening of the half that does not hold it
            far[index(half[rows] == 1 - h)] = parts[h]["far", learners]
        entry["speakers and errors"][learners] = round(float(spearman(far, c["n_errors"][rows].astype(float))[0]), 3)
    if model == c["first"]:  # the picked units are the reliable ones
        entry["shrink"] = {str(shrink): interval(over_units(both(("shrink", shrink)), c["draws"]["england", "french"][2])) for shrink in SHRINKS}
    return entry, samples, deleted


def kept_share(kept, layers, model, pair, name):
    """The distance at the last layer as a share of the encoder's largest over its layers, in every resampling: the
    largest layer is chosen again within each draw (choosing it on the estimate would select on noise). NaN where the
    largest is not positive."""
    stack = torch.stack([kept[model][pair, name, layer] for layer in range(layers)])  # layers x draws
    largest = torch.where(torch.isnan(stack), -torch.inf, stack).max(0).values
    return torch.where(largest > 0, stack[-1] / largest, torch.nan)


def encoder_report(entries, fields, disjoint, groups, heard, units, reliable):
    """One encoder's layers gathered into lists over layers, under the keys of the JSON file."""
    report = {"variance kept": [round(float(v), 3) for v in fields["kept"]], "groups": {g: len(r) for g, r in groups.items()}, "group names": list(disjoint),
              "map": [e["map"] for e in entries],
              "sounds": {"units": units, "reliable": reliable.tolist(), "error rate": {b: [round(float(v), 3) for v in heard[groups[b]].mean(0)] for _, b in PAIRS}}}
    for part in ("known answers", "cosine", "by unit", "units and errors", "speakers and errors"):
        report[part] = {key: [e[part][key] for e in entries] for key in entries[0][part]}
    report["profile"] = {key: {name: [e["profile"][key][name] for e in entries] for name in names} for key, names in entries[0]["profile"].items()}
    if "shrink" in entries[0]:
        report["shrink, england - french, reliable"] = {shrink: [e["shrink"][shrink] for e in entries] for shrink in entries[0]["shrink"]}
    return report


def comparison(kept, deleted, layers, model, other):
    """An encoder less another, draw by draw (intervals) and deletion by deletion (jackknife standard errors)."""
    minus = {"last layer, share of the largest": {}}
    for (pair, name, layer), value in differences(kept[model], kept[other]).items():
        minus.setdefault(pair, {}).setdefault(name, []).append(value)
        if layer == 0:
            minus["last layer, share of the largest"].setdefault(pair, {})[name] = interval(kept_share(kept, layers, model, pair, name) - kept_share(kept, layers, other, pair, name))
    for (pair, name, layer), values in deleted[model].items():
        minus[pair].setdefault(name + ", jackknife se", []).append(jackknife_se([a - b for a, b in zip(values, deleted[other][pair, name, layer])]))
    return minus


def main(out, models, reading):
    """Reads every encoder's file and writes <out>/saa/latent.json (the keys of earlier encoders kept)."""
    order = speaker_order(out, models)
    disjoint, pooled = membership(reading, order)
    groups = disjoint | pooled
    heard, n_errors = error_rates(reading, order)
    share(shared_context(disjoint, groups, heard, n_errors, reading.reliable, models[0]))
    with torch.no_grad():
        measured, fields = over_layers(layer_report, models, out)
    layers = max(layer for _, layer in measured) + 1
    result, kept, deleted = {}, {}, {}
    for model in models:
        entries = [measured[model, layer] for layer in range(layers)]
        result[model] = encoder_report([e for e, _, _ in entries], fields[model], disjoint, groups, heard, reading.units, reading.reliable)
        kept[model] = {(pair, name, layer): values for layer, (_, samples, _) in enumerate(entries) for (pair, name), values in samples.items()}
        deleted[model] = {(pair, name, layer): values for layer, (_, _, gone) in enumerate(entries) for (pair, name), values in gone.items()}
        for layer in (0, 6, 12, 18, 24):
            if layer < layers:
                print(model, "layer", layer, "same group (french):", result[model]["known answers"]["french"][layer]["same group"],
                      "moved by one:", result[model]["known answers"]["french"][layer]["moved by one"], flush=True)
    for model, others in compared(models).items():
        for other in others:
            result[model]["minus " + other] = comparison(kept, deleted, layers, model, other)
        share_of = result[model]["last layer, share of the largest"] = {}
        for pair, name, layer in kept[model]:
            if layer == 0:
                share_of.setdefault(pair, {})[name] = interval(kept_share(kept, layers, model, pair, name))
    target = out / "saa" / "latent.json"
    previous = json.loads(target.read_text(encoding="utf8")) if target.exists() else {}
    target.write_text(json.dumps(previous | result, ensure_ascii=False), encoding="utf8")
    print("written", target, list(result), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[2]), sys.argv[3:], archive(Path(sys.argv[1]), Path(sys.argv[2])))
