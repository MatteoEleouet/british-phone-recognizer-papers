# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Shared pieces of the latent analyses (latent_accents.py, latent_errors.py, mech_clusters.py): the Archive's speakers and
their groups, whitening by a shrunk covariance, the bias-corrected distance between two centroids and its resamplings,
intervals, and the loop over every layer of every encoder. Importing it loads nothing.

Every array computation is a torch tensor on CUDA: points are speakers x units x size (NaN where a sound is not placed),
resamplings are lines of counts (lines x speakers) applied by matrix products. Only the drawing of indices (numpy generators,
the same seeds and order as before) and the bookkeeping of groups stay on the host.

The distance between two groups at one sound is cross-fitted over two halves of the speakers drawn once with a seed: the
whitening comes from one half, the centroids and the noise term from the other, and the two ways are averaged. A
covariance estimated on the very speakers whose centroids are compared makes the noise term too small (their own
residuals are what the whitening flattens), which biased the distance upwards; with the halves it is zero on average
for two samples of one population.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
import torch

from saa_common import native_agreement, paragraph_reading, unit_positions

DEV = "cuda"
SHRINK, DRAWS, GROUP_SIZE = 0.1, 500, 20
PAIRED_NAMES = {"french", "england", "uk", "other learners"}  # names of groups formed otherwise than by first language
COMPARE = (("k-synth-cl11-s0", "k-neutral-cl11-s0"), ("timit-xlsr", "x-xlsr-cl3-s0"), ("timit-xlsr", "x-xlsr-us3-s0"), ("x-xlsr-us3-s0", "x-xlsr-cl3-s0"))  # beyond « minus the first »


class Archive(NamedTuple):
    """The Speech Accent Archive's speakers (saa: natives of the United Kingdom and French learners; saa-others:
    learners of other first languages; saa-natives: natives of English born elsewhere) and the paragraph's units."""
    speakers: dict
    others: dict
    abroad: dict
    units: list
    reliable: np.ndarray
    unit_errors: object


def archive(data, out):
    """The Archive as the analyses read it: speakers.json of the three corpora, and the paragraph's reliable units."""
    read = lambda corpus: json.loads((out / corpus / "speakers.json").read_text(encoding="utf8"))
    speakers = read("saa")
    units, _, canon, seg_unit = paragraph_reading(data)
    reliable, _, unit_errors = unit_positions(speakers, canon, seg_unit, len(units), native_agreement(speakers, canon))
    return Archive(speakers, read("saa-others"), read("saa-natives"), units, reliable, unit_errors)


def speaker_order(out, models):
    """The speakers of the latent files, checked to be the same rows in every encoder's file."""
    orders = []
    for model in models:
        with np.load(out / "latent" / f"{model}.npz") as z:
            orders.append([str(s) for s in z["speakers"]])
    for model, order in zip(models, orders):
        assert order == orders[0], model
    return orders[0]


def membership(reading, order):
    """Groups of speaker rows: the disjoint ones first (they give the within-group covariance), then the pooled ones."""
    row = {s: i for i, s in enumerate(order)}
    rows = lambda ids: np.array(sorted(row[s] for s in ids))
    disjoint = {"england": rows(s for s, v in reading.speakers.items() if "england" in v["groups"]),
                "french": rows(s for s, v in reading.speakers.items() if "french" in v["groups"])}
    by_language = {}
    for s, v in reading.others.items():
        by_language.setdefault(v["l1"], []).append(s)
    for s, v in reading.abroad.items():
        by_language.setdefault("english, " + v["country"], []).append(s)
    assert not PAIRED_NAMES & set(by_language), PAIRED_NAMES & set(by_language)
    disjoint |= {language: rows(ids) for language, ids in sorted(by_language.items()) if len(ids) >= GROUP_SIZE}
    pooled = {"uk": rows(s for s, v in reading.speakers.items() if "uk" in v["groups"]), "other learners": rows(reading.others)}
    return disjoint, pooled


def error_rates(reading, order):
    """Whether each speaker was heard to say each unit otherwise (labels read from the transcriptions), and each speaker's
    number of such reliable units."""
    transcript = {s: v["transcript"] for s, v in (reading.speakers | reading.others | reading.abroad).items()}
    heard = np.array([reading.unit_errors(transcript[s]) for s in order])
    return heard, heard[:, reading.reliable].sum(1)


def counts(rng, n, draws=DRAWS):
    """How many times each of n items is drawn in each resampling; the first line is the sample as it is (numpy's
    generator draws the indices, as before)."""
    return np.concatenate([np.ones((1, n), np.float32), rng.multinomial(n, np.full(n, 1 / n), draws).astype(np.float32)])


def halves(strata, size, rng):
    """Half 0 or 1 for each of size rows, drawn within each stratum (an array of rows) so that both halves hold each."""
    half = np.zeros(size, np.int8)
    for rows in strata:
        half[rng.permutation(rows)[1::2]] = 1
    return half


def gpu(a, dtype=torch.float32):
    """An array (or tensor) as a CUDA tensor of the given type."""
    return torch.as_tensor(np.asarray(a) if not torch.is_tensor(a) else a, device=DEV).to(dtype)


def index(rows):
    """Rows (a numpy array of indices or a boolean mask) as a CUDA index tensor."""
    return torch.as_tensor(np.asarray(rows), device=DEV)


def interval(values):
    """The estimate (first line) and the 2.5 and 97.5 percentiles of its resamplings (the other lines; linear
    interpolation, NaN left out, as numpy's nanpercentile)."""
    values = torch.as_tensor(values, device=DEV)
    q = torch.nanquantile(values[1:], torch.tensor([0.025, 0.975], device=DEV, dtype=values.dtype))
    return [round(float(v), 4) for v in (values[0], *q)]


def jackknife_se(deleted):
    """Delete-one-speaker jackknife standard error of a statistic of several groups of speakers; deleted: for each group,
    the statistic with each of its speakers left out in turn (the groups' variances add)."""
    variance = torch.zeros((), dtype=torch.float64, device=DEV)
    for values in deleted:
        values = torch.as_tensor(values, device=DEV).double()
        values = values[~torch.isnan(values)]
        if len(values) < 2:
            return float("nan")
        variance += (len(values) - 1) / len(values) * ((values - values.mean()) ** 2).sum()
    return round(float(variance.sqrt()), 4)


def pooled_covariance(x, groups):
    """Within-group covariance pooled over disjoint groups, at each unit: x speakers x units x size (CUDA, NaN where a sound
    is not placed); each group either an array of rows or a boolean mask speakers x units (the speakers it holds at each
    unit). Units x size x size, float64."""
    scatter, dof = 0.0, 0
    placed = ~torch.isnan(x[..., 0])
    for rows in groups:
        rows = index(rows) if not torch.is_tensor(rows) else rows
        if rows.dtype == torch.bool and rows.dim() == 2:
            points, valid = x, rows & placed
        else:
            points, valid = x[rows], placed[rows]
        n = valid.sum(0)
        mean = torch.where(valid[..., None], points, 0).double().sum(0) / n.clamp(min=1)[:, None]
        residuals = torch.where(valid[..., None], points.double() - mean, 0).transpose(0, 1)  # units x speakers x size
        scatter = scatter + residuals.transpose(1, 2) @ residuals
        dof = dof + (n - 1).clamp(min=0)
    return scatter / dof[:, None, None]


def whitening(cov, shrink=SHRINK):
    """Matrices W (one per leading index) such that |x W|^2 = x S^-1 x', S the covariance shrunk towards a sphere of the
    same trace; W = L^-T from the Cholesky factor S = L L'. float64."""
    size = cov.shape[-1]
    sphere = torch.diagonal(cov, dim1=-2, dim2=-1).sum(-1)[..., None, None] / size * torch.eye(size, dtype=cov.dtype, device=cov.device)
    return torch.linalg.inv(torch.linalg.cholesky((1 - shrink) * cov + shrink * sphere)).transpose(-1, -2)


def whiten(x, w):
    """x speakers x units x size through each unit's matrix (w units x size x size), in float32; NaN rows stay NaN."""
    return torch.einsum("sud,ude->sue", x, w.float())


def prepared(z):
    """What the moments need of a group's points (speakers x units x size, NaN where not placed), computed once."""
    valid = ~torch.isnan(z[..., 0])
    filled = torch.where(valid[..., None], z, 0)
    return valid.float(), filled.reshape(len(z), -1), (filled ** 2).sum(-1), z.shape[1:]


def finished(n, n2, total, squares):
    """Centroid, number of points and the noise term v/n of a group, from the sums over its points weighted by the counts
    c (n = sum c, total = sum c x) and by c^2 (n2, squares = sum c^2 |x|^2). The noise term is the one that makes
    |m|^2 - noise the mean of x_i' x_j over pairs of distinct speakers: with every count 1 it is the summed variance
    over n; in a resampling, a speaker drawn twice is not paired with itself (|x_i|^2 is positive at every unit, so
    such pairs would move all units of a draw together and widen the intervals of small groups several times over)."""
    mean = total / n[..., None]
    return mean, n, (squares - n2 * (mean * mean).sum(-1)) / (n ** 2 - n2)


def moments(points, lines):
    """finished for each line of counts (lines x speakers, CUDA: how many times each speaker is drawn). points: prepared."""
    valid, filled, squares, shape = points
    lines = gpu(lines)
    return finished(lines @ valid, lines ** 2 @ valid, (lines @ filled).reshape(len(lines), *shape), lines ** 2 @ squares)


def left_out(points):
    """The same with each speaker left out in turn (one line per speaker), for the jackknife."""
    valid, filled, squares, shape = points
    n = valid.sum(0) - valid
    return finished(n, n, (filled.sum(0) - filled).reshape(-1, *shape), squares.sum(0) - squares)


def sample(n):
    """Counts of a group of n speakers as it is: one line."""
    return torch.ones((1, n), dtype=torch.float32, device=DEV)


def corrected(a, b):
    """Squared distance between two centroids less the part sampling noise gives, |m_a - m_b|^2 - v_a/n_a - v_b/n_b,
    per line and unit; NaN unless each side has at least two distinct speakers. a, b: finished."""
    (ma, _, noise_a), (mb, _, noise_b) = a, b
    gap = ma - mb
    d = (gap * gap).sum(-1) - noise_a - noise_b
    return torch.where(torch.isfinite(d), d, torch.nan)


def resampled_between(za, zb, lines_a, lines_b, shift=0):
    """corrected between the points of two groups (speakers x units x size, whitened) under their lines of counts (the
    first line the sample, the others resamplings: as the noise term leaves out a speaker paired with itself, each
    resampling is centred on the sample's estimate); shift (units x size) is added to the first group's centroid, for a
    known answer. A line may give a speaker the count 0: the speaker is then left out of that line."""
    mean, n, noise = moments(prepared(za), lines_a)
    return corrected((mean + shift, n, noise), moments(prepared(zb), lines_b))


def left_out_between(za, zb):
    """corrected between two groups with each speaker of the first, then each of the second, left out in turn: the
    jackknife's deletions (speakers x units, one tensor per group)."""
    a, b = prepared(za), prepared(zb)
    whole_a, whole_b = moments(a, sample(len(za))), moments(b, sample(len(zb)))
    return corrected(left_out(a), whole_b), corrected(whole_a, left_out(b))


def over_units(d, weights):
    """Mean of lines x units over the units each line picked (weights: lines x units, 0 outside the set)."""
    weights = gpu(weights, d.dtype)
    w = torch.where(torch.isnan(d), 0, weights)
    return (torch.nan_to_num(d) * w).sum(1) / w.sum(1)


def compared(models):
    """The encoders each one is compared with: the first, and those COMPARE pairs it with."""
    return {model: list(dict.fromkeys(other for other in [models[0]] + [b for a, b in COMPARE if a == model and b in models] if other != model))
            for model in models}


def differences(mine, theirs):
    """Intervals of one encoder's resamplings less another's, draw by draw (the draws are the same for every encoder)."""
    return {key: interval(values - theirs[key]) for key, values in mine.items()}


def load(out, model):
    with np.load(out / "latent" / f"{model}.npz") as z:
        return {key: z[key] for key in z.files}


def over_layers(work, models, out):
    """work(model, layer, frames, means) on every layer of every encoder, one after the other on the GPU: frames speakers x
    units x size and means speakers x size, CUDA float16 as stored. Each encoder's file (about 1.7 GB) goes to the GPU
    whole; the next one is read from disk by a thread while the current one's layers are computed. Prints one line per
    encoder. Returns {(model, layer): result} and each file's other fields."""
    results, fields, start = {}, {}, time.time()
    with ThreadPoolExecutor(1) as reader:
        coming = reader.submit(load, out, models[0])
        for k, model in enumerate(models):
            z = coming.result()
            if k + 1 < len(models):
                coming = reader.submit(load, out, models[k + 1])
            frames, means = torch.from_numpy(z.pop("frames")).to(DEV), torch.from_numpy(z.pop("means")).to(DEV)
            fields[model] = z
            for layer in range(frames.shape[2]):
                results[model, layer] = work(model, layer, frames[:, :, layer], means[:, layer])
            print(f"{model}: {frames.shape[2]} layers done, {k + 1} of {len(models)} encoders, "
                  f"GPU peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB, {time.time() - start:.0f} s", flush=True)
            del frames, means, z
            torch.cuda.empty_cache()
    return results, fields
