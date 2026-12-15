# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED
"""Checks of latent_common.py, latent_accents.py and latent_errors.py on synthetic data whose answers are known; no data
needed. The synthetic speakers are drawn on the host with numpy's generators (as before); every analysis runs on the GPU.
Two references stay independent on purpose: saa_common.Strata (the AUC the GPU one must equal) and scipy's Spearman.
Run from the repository (Git Bash): ./run.sh tests_latent.py
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

import latent_accents
import latent_errors
from gpu_bootstrap import stratum_weighted_auc
from latent_common import DEV, Archive, corrected, gpu, left_out, moments, pooled_covariance, prepared, sample, whiten, whitening
from saa_common import Strata

UNITS, SIZE, MISSING, DATASETS = 6, 16, 0.03, 200
ROWS = {"england": range(0, 14), "uk only": range(14, 20), "french": range(20, 63), "english, usa": range(63, 103),
        "spanish": range(103, 403), "learners only": range(403, 423)}
SPEAKERS = 423


def population(seed=0):
    """One covariance per unit, anisotropic (eigenvalues from 0.2 to 3), as Cholesky factors: units x size x size."""
    rng = np.random.default_rng(seed)
    factors = []
    for _ in range(UNITS):
        q, _ = np.linalg.qr(rng.standard_normal((SIZE, SIZE)))
        factors.append(np.linalg.cholesky(q @ np.diag(np.geomspace(0.2, 3, SIZE)) @ q.T))
    return np.array(factors)


def points(rng, n, factors):
    """n speakers x units x size drawn from the population, some sounds not placed (NaN)."""
    x = np.einsum("ude,nue->nud", factors, rng.standard_normal((n, UNITS, SIZE))).astype(np.float32)
    x[rng.random((n, UNITS)) < MISSING] = np.nan
    return x


def accents_world():
    """The groups of latent_accents.py on synthetic speakers, and its shared context."""
    rows = {name: np.array(r) for name, r in ROWS.items()}
    disjoint = {name: rows[name] for name in ("england", "french", "english, usa", "spanish")}
    groups = disjoint | {"uk": np.concatenate([rows["england"], rows["uk only"]]), "other learners": np.concatenate([rows["spanish"], rows["learners only"]])}
    heard = np.random.default_rng(1).random((SPEAKERS, UNITS)) < np.linspace(0.01, 0.4, UNITS)
    latent_accents.share(latent_accents.shared_context(disjoint, groups, heard, heard.sum(1), np.arange(UNITS), "first"))
    return groups


def report(x, model="other"):
    return latent_accents.layer_report(model, 0, gpu(x), torch.zeros((len(x), SIZE), device=DEV))


def in_sample(x, groups):
    """The former estimator: whitening estimated on all the speakers whose centroids are compared."""
    x = gpu(x)
    z = whiten(x, whitening(pooled_covariance(x, [groups[g] for g in ("england", "french", "english, usa", "spanish")])))
    a, b = (moments(prepared(z[torch.as_tensor(groups[g], device=DEV)]), sample(len(groups[g]))) for g in ("england", "french"))
    return float(torch.nanmean(corrected(a, b)[0]))


def check(name, passed, detail):
    print(("ok    " if passed else "FAILED"), name, "|", detail, flush=True)
    assert passed, name


def test_null():
    """(a) No group difference: the cross-fitted distance averages to zero and its interval holds zero about 95 % of the time."""
    groups, factors = accents_world(), population()
    rng = np.random.default_rng(10)
    estimates, covered, jack_covered, former, same = [], [], [], [], []
    for _ in range(DATASETS):
        x = points(rng, SPEAKERS, factors)
        entry, _, _ = report(x)
        estimate, low, high = entry["profile"]["england - french"]["reliable"]
        se = entry["profile"]["england - french"]["reliable, jackknife se"]
        estimates.append(estimate)
        covered.append(low <= 0 <= high)
        jack_covered.append(abs(estimate) <= 1.96 * se)
        former.append(in_sample(x, groups))
        same.append(entry["known answers"]["french"]["same group"][0])
    mean, error = np.mean(estimates), np.std(estimates) / np.sqrt(DATASETS)
    check("(a) null distance averages to zero", abs(mean) < 3 * error, f"England - French over {DATASETS} datasets: mean {mean:+.4f}, Monte-Carlo se {error:.4f}")
    check("(a) bootstrap interval holds zero at least 95 % (conservative at zero: a resampled squared norm adds the noise twice)",
          np.mean(covered) >= 0.95, f"coverage {np.mean(covered):.3f}; with the jackknife se (estimate +- 1.96 se): {np.mean(jack_covered):.3f}")
    former_mean, former_error = np.mean(former), np.std(former) / np.sqrt(DATASETS)
    print(f"      the former in-sample whitening, same data: mean {former_mean:+.4f} (se {former_error:.4f}); known answer « same group » (French halves): {np.mean(same):+.4f}")


def test_planted():
    """(b) A planted difference of known Mahalanobis length: the estimate is unbiased for the length in the units the
    estimator uses (its whitening, estimated on half the speakers, held fixed), and compared with the population length."""
    groups, factors = accents_world(), population()
    rng = np.random.default_rng(20)
    draw = np.random.default_rng(21).standard_normal((UNITS, SIZE))
    delta = 2 * np.einsum("ude,ue->ud", factors, draw) / np.linalg.norm(draw, axis=1, keepdims=True)  # squared length 4 under the population
    half, disjoint = latent_accents.CONTEXT["half"], [groups[g] for g in ("england", "french", "english, usa", "spanish")]
    estimates, targets, moved, covered, jack_covered = [], [], [], [], []
    for _ in range(DATASETS):
        x = points(rng, SPEAKERS, factors)
        x[groups["french"]] += delta.astype(np.float32)
        entry, _, _ = report(x)
        estimate, low, high = entry["profile"]["england - french"]["reliable"]
        se = entry["profile"]["england - french"]["reliable, jackknife se"]
        lengths = [float((torch.einsum("ud,ude->ue", gpu(delta, torch.float64), whitening(pooled_covariance(gpu(x), [r[half[r] == h] for r in disjoint]))) ** 2).sum(1).mean())
                   for h in (0, 1)]
        estimates.append(estimate)
        targets.append(np.mean(lengths))
        covered.append(low <= targets[-1] <= high)
        jack_covered.append(abs(estimate - targets[-1]) <= 1.96 * se)
        moved.append(entry["known answers"]["french"]["moved by one"][0])
    ratio = np.mean(estimates) / np.mean(targets)
    error = np.std(np.array(estimates) - np.array(targets)) / np.sqrt(DATASETS) / np.mean(targets)
    check("(b) planted length recovered in the estimator's units", abs(ratio - 1) < 0.05, f"estimate / length under its whitening {ratio:.4f} (Monte-Carlo se {error:.4f})")
    check("(b) the bootstrap interval holds the planted length at least 95 %", np.mean(covered) >= 0.95,
          f"coverage {np.mean(covered):.3f}; with the jackknife se: {np.mean(jack_covered):.3f}")
    print(f"      against the population length 4: estimate {np.mean(estimates):.3f} (ratio {np.mean(estimates) / 4:.3f}); the length under the "
          f"estimated whitening is itself {np.mean(targets) / 4:.3f} times the population's (inverse of a covariance estimated on half the speakers, shrunk); "
          f"known answer « moved by one » (French): {np.mean(moved):.3f}")


def test_auc():
    """(c) The GPU AUC of latent_errors.py equals saa_common.Strata.auc; (e) a sound drawn twice counts as the sound duplicated."""
    rng = np.random.default_rng(30)
    n, sounds = 3000, 25
    score = np.round(rng.standard_normal(n), 1)  # ties included
    score[rng.random(n) < 0.02] = np.nan
    sound = rng.integers(0, sounds, n)
    wrong = rng.random(n) < 0.3
    weights = rng.multinomial(n, np.full(n, 1 / n), 20).astype(np.float64)  # Strata sums in the weights' precision
    fast = stratum_weighted_auc(score, wrong, sound, [(weights, np.arange(n))], np.ones((20, sounds))).cpu().numpy()
    slow = np.array([Strata(score, wrong, sound).auc(w) for w in weights])
    check("(c) GPU AUC equals saa_common.Strata.auc", np.abs(fast - slow).max() < 1e-9, f"largest difference {np.abs(fast - slow).max():.1e} over 20 weightings")
    twice = np.ones((1, sounds))
    twice[0, 3] = 2
    weighted = float(stratum_weighted_auc(score, wrong, sound, [(np.ones((1, n)), np.arange(n))], twice)[0])
    copy = sound == 3
    m = n + copy.sum()
    duplicated = float(stratum_weighted_auc(np.concatenate([score, score[copy]]), np.concatenate([wrong, wrong[copy]]),
                                            np.concatenate([sound, np.full(copy.sum(), sounds)]), [(np.ones((1, m)), np.arange(m))], np.ones((1, sounds + 1)))[0])
    former = Strata(score, wrong, sound).auc(np.where(copy, 2.0, 1.0))
    check("(e) a sound of weight 2 equals the sound duplicated", abs(weighted - duplicated) < 1e-12,
          f"{weighted:.6f} and {duplicated:.6f}; the former weighting (2 on each item of the sound): {former:.6f}")


def errors_world(rng, factors, effect=0.0):
    """Learners and natives at UNITS sounds; a learner heard wrong at random (30 %), moved by effect along the first axis."""
    learners, natives = np.arange(400), np.arange(400, 440)
    x = points(rng, 440, factors)
    heard = np.zeros((440, UNITS), bool)
    heard[learners] = rng.random((400, UNITS)) < 0.3
    x[heard, 0] += effect
    return x, learners, natives, heard


def errors_report(x):
    return latent_errors.layer_report("m", 0, gpu(x), torch.zeros((440, SIZE), device=DEV))


def test_shuffled():
    """(d) Wrong and right labels unrelated to the points: the oracle AUC is one half and the distance zero, within error;
    and the known answers the script computes itself (shuffled labels) agree."""
    factors = population(1)
    rng = np.random.default_rng(40)
    oracle, distance, natives, mixed_oracle, mixed_distance = [], [], [], [], []
    for _ in range(50):
        x, learners, native_rows, heard = errors_world(rng, factors)
        latent_errors.share(latent_errors.shared_context(learners, native_rows, heard, np.arange(UNITS)))
        samples, known = errors_report(x)
        oracle.append(float(samples["oracle"][0]))
        natives.append(float(samples["natives"][0]))
        distance.append(float(samples["distance"][0]))
        mixed_oracle.append(known["oracle"])
        mixed_distance.append(known["distance"])
    for name, values, expected in (("oracle AUC", oracle, 0.5), ("distance", distance, 0.0), ("shuffled oracle AUC", mixed_oracle, 0.5), ("shuffled distance", mixed_distance, 0.0)):
        mean, error = np.mean(values), np.std(values) / np.sqrt(len(values))
        check(f"(d) {name} under no effect", abs(mean - expected) < 3 * error, f"mean {mean:.4f} over 50 datasets, expected {expected}, Monte-Carlo se {error:.4f}")
    print(f"      natives score under no effect: {np.mean(natives):.4f}")
    x, learners, native_rows, heard = errors_world(np.random.default_rng(41), factors, effect=1.0)
    latent_errors.share(latent_errors.shared_context(learners, native_rows, heard, np.arange(UNITS)))
    samples, _ = errors_report(x)
    auc, gap = float(samples["oracle"][0]), float(samples["distance"][0])
    check("(d) a real effect is seen", auc > 0.55 and gap > 0.1, f"wrong productions moved by 1 on one axis: oracle AUC {auc:.3f}, distance {gap:.3f}")


def test_pieces():
    """The pieces the speed-ups replaced: Cholesky whitening against the eigendecomposition, the jackknife's closed form
    against leaving a speaker out, the weighted Spearman against repeating the units."""
    rng = np.random.default_rng(50)
    x = gpu(points(rng, 300, population()))
    cov = pooled_covariance(x, [np.arange(300)])
    shrunk = 0.9 * cov + 0.1 * torch.diagonal(cov, dim1=1, dim2=2).sum(1)[:, None, None] / SIZE * torch.eye(SIZE, dtype=cov.dtype, device=DEV)
    values, vectors = torch.linalg.eigh(shrunk)
    filled = torch.nan_to_num(x).double()
    eigen = torch.einsum("nud,ude->nue", filled, (vectors / values.sqrt()[:, None]) @ vectors.transpose(1, 2))
    chol = torch.einsum("nud,ude->nue", filled, whitening(cov))
    gap = float(((eigen ** 2).sum(-1) - (chol ** 2).sum(-1)).abs().max())
    check("Cholesky whitening gives the eigendecomposition's distances", gap < 1e-9, f"largest difference {gap:.1e}")
    p = prepared(x[:30])
    mean, n, spread = left_out(p)
    again = moments(prepared(torch.cat([x[:7], x[8:30]])), sample(29))
    gap = max(float(torch.nan_to_num(mean[7] - again[0][0], nan=0).abs().max()), float(torch.nan_to_num(spread[7] - again[2][0], nan=0).abs().max()), float((n[7] - again[1][0]).abs().max()))
    check("jackknife closed form equals leaving the speaker out", gap < 1e-3, f"largest difference {gap:.1e} (float32)")
    a, b, k = rng.integers(0, 5, 40).astype(float), rng.standard_normal(40), rng.integers(0, 4, 40)
    fast, slow = float(latent_accents.spearman(a, b, k)[0]), spearmanr(np.repeat(a, k), np.repeat(b, k))[0]
    check("weighted Spearman equals Spearman on repeated units (average ranks)", abs(fast - slow) < 1e-12, f"{fast:.6f} and {slow:.6f}")


def test_end_to_end():
    """Both scripts' main on fake files (three encoders, 25 layers): they run and write the keys readers use."""
    rng = np.random.default_rng(60)
    errors = lambda rate: "".join("1" if e else "0" for e in rng.random(UNITS) < rate)
    speakers = {f"e{k}": {"groups": ["england", "uk"], "transcript": errors(0.02)} for k in range(14)}
    speakers |= {f"s{k}": {"groups": ["uk"], "transcript": errors(0.02)} for k in range(6)}
    speakers |= {f"f{k}": {"groups": ["french"], "transcript": errors(0.4)} for k in range(43)}
    others = {f"o{k}": {"l1": "spanish" if k < 30 else "misc", "transcript": errors(0.4)} for k in range(40)}
    abroad = {f"a{k}": {"country": "usa" if k < 25 else "canada", "transcript": errors(0.02)} for k in range(28)}
    reading = Archive(speakers, others, abroad, [f"u{k}" for k in range(UNITS)], np.arange(UNITS - 1), lambda t: np.array([c == "1" for c in t]))
    order = list(speakers) + list(others) + list(abroad)
    models = ["base", "k-synth-cl11-s0", "k-neutral-cl11-s0"]
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        (out / "latent").mkdir()
        (out / "saa").mkdir()
        for model in models:
            frames = rng.standard_normal((len(order), UNITS, 25, SIZE)).astype(np.float16)
            frames[rng.random((len(order), UNITS)) < MISSING] = np.nan
            np.savez(out / "latent" / f"{model}.npz", frames=frames, means=np.zeros((len(order), 25, SIZE), np.float32),
                     kept=np.ones(25, np.float32), speakers=np.array(order))
        latent_accents.main(out, models, reading)
        latent_errors.main(out, models, reading)
        accents = json.loads((out / "saa" / "latent.json").read_text(encoding="utf8"))
        errors_file = json.loads((out / "saa" / "latent-errors.json").read_text(encoding="utf8"))
    first, synth = accents["base"], accents["k-synth-cl11-s0"]
    present = (len(first["profile"]["england - french"]["reliable"]) == 25 and len(first["profile"]["uk - french"]["where they err, jackknife se"]) == 25
               and set(first["shrink, england - french, reliable"]) == {"0.01", "0.1", "0.3"} and "minus k-neutral-cl11-s0" in synth
               and len(synth["minus base"]["england - french"]["reliable, jackknife se"]) == 25 and "england - french" in synth["last layer, share of the largest"]
               and {"same group", "moved by one", "halves, interval"} <= set(first["known answers"]["french"][0])
               and {"oracle", "natives", "distance", "shuffled", "minus base"} <= set(errors_file["k-synth-cl11-s0"]) and "sounds" in errors_file)
    check("both scripts run end to end and write their keys", present,
          f"England - French at layer 0 {first['profile']['england - french']['reliable'][0]}, jackknife se {first['profile']['england - french']['reliable, jackknife se'][0]}; "
          f"oracle AUC at layer 0 {errors_file['base']['oracle'][0]}")


if __name__ == "__main__":
    with torch.no_grad():
        test_end_to_end()
        test_pieces()
        test_auc()
        test_shuffled()
        test_null()
        test_planted()
    print("all checks passed", flush=True)
