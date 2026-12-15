# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""MixGoP-style goodness of pronunciation on the frozen base recognizer (METHODOLOGY.md round 2; Choi et al.,
NAACL 2025, arXiv:2502.07029): each British phone is modelled by a Gaussian mixture of sub-clusters (its allophones)
of frozen self-supervised features, instead of the single output vector of a CTC head. Nothing is fine-tuned, so
nothing can over-normalise.

1. British natives (the « asr » training split of OpenSLR 83, British labels): the base model's outputs force-align
   the labels (CTC Viterbi); the frames of each token are collected at several transformer layers (at most CAP per
   token, reservoir sampling).
2. Per layer: PCA to DIM whitened dimensions fitted on those frames; per token, a full-covariance Gaussian mixture of
   up to K components (EM, k-means++ start).
3. Speech Accent Archive speakers and L2-ARCTIC utterances (when prepared): the canonical British reading is
   force-aligned with the base model's outputs as in saa_posterior.py; each unit is scored by the mean over its
   tokens and frames of log p(frame | token's mixture) minus log of the sum over every token's mixture (« mixgop »,
   a posterior under equal priors) and by the raw log-likelihood (« mixll »).

Scores are written to <out>/mixgop/scores.json and read by saa_posterior.py and l2a_posterior.py as recognizers named
mixgop-L<layer> and mixll-L<layer>.
Usage (run.sh): python mixgop.py /data /out [layers, default 6,9,12,15,18,24]
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import Wav2Vec2ForCTC

from saa_common import paragraph_reading, spell, viterbi, vocab_of

data, out = Path(sys.argv[1]), Path(sys.argv[2])
LAYERS = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "6,9,12,15,18,24").split(",")]
CAP, DIM, K, MIN_PER_COMPONENT = 3000, 32, 4, 300
torch.backends.cuda.matmul.allow_tf32 = False
model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-xlsr-53-espeak-cv-ft").to("cuda").eval()
vocab, blank = vocab_of(data, "base")
rng = np.random.default_rng(0)
torch.manual_seed(0)  # pca_lowrank and the k-means++ draws (review, 2026-12-12)


def load(path):
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        g = math.gcd(sr, 16000)
        wav = resample_poly(wav, 16000 // g, sr // g).astype("float32")
    return ((wav - wav.mean()) / np.sqrt(wav.var() + 1e-7)).astype("float32")


def forward(wav):
    with torch.no_grad():
        o = model(torch.from_numpy(wav)[None].to("cuda"), output_hidden_states=True)
    logp = torch.log_softmax(o.logits[0].double(), -1).cpu().numpy()
    return logp, {layer: o.hidden_states[layer][0].float() for layer in LAYERS}


# 1. Native frames per token and layer.
labels = [lab for lab in json.loads((out / "asr" / "labels.json").read_text(encoding="utf8")) if lab["split"] == "asr"]
z = np.load(out / "asr" / "audio-asr.npz", allow_pickle=False)
assert list(z["keys"]) == [lab["corpus"] + "/" + lab["id"] for lab in labels]
flat, offsets = z["audio"], z["offsets"]
bank, seen = {layer: {} for layer in LAYERS}, Counter()
for i, lab in enumerate(labels):
    logp, hs = forward(flat[offsets[i]:offsets[i + 1]])
    hs = {layer: h.cpu().numpy().astype(np.float16) for layer, h in hs.items()}
    for tok, frames in zip(lab["ids"], viterbi(logp, lab["ids"], blank)):
        for f in frames:
            n = seen[tok]; seen[tok] += 1
            slot = n if n < CAP else int(rng.integers(0, n + 1))
            if slot >= CAP:
                continue
            for layer in LAYERS:
                if tok not in bank[layer]:
                    bank[layer][tok] = np.zeros((CAP, hs[layer].shape[1]), dtype=np.float16)
                bank[layer][tok][slot] = hs[layer][f]
    if i % 500 == 0:
        print("natives", i, "of", len(labels), flush=True)
# A full-covariance mixture in DIM dimensions needs data: tokens with fewer native frames than one component's
# worth are not modelled, and units made of them get no score (NaN) rather than a perfect one.
tokens = sorted(t for t in seen if seen[t] >= MIN_PER_COMPONENT)
print("tokens modelled", len(tokens), "frames", sum(min(seen[t], CAP) for t in tokens), flush=True)


# 2. Whitening PCA and one mixture per token, per layer.
def fit_gmm(Z):
    N, D = Z.shape
    k = max(1, min(K, N // MIN_PER_COMPONENT))
    idx = [int(rng.integers(N))]
    for _ in range(1, k):
        d2 = torch.cdist(Z, Z[idx]).min(1).values ** 2
        idx.append(int(torch.multinomial(d2 / d2.sum(), 1)))
    mu = Z[idx].clone()
    eye = torch.eye(D, dtype=Z.dtype, device=Z.device)
    cov = torch.cov(Z.T).expand(k, D, D) + 1e-2 * eye
    w = torch.full((k,), 1.0 / k, dtype=Z.dtype, device=Z.device)
    for _ in range(100):
        logr = torch.log(w) + log_normal(Z, mu, cov)
        r = torch.softmax(logr, 1)
        nk = r.sum(0) + 1e-9
        w, mu = nk / N, (r.T @ Z) / nk[:, None]
        diff = Z[None] - mu[:, None]
        cov = torch.einsum("kn,kni,knj->kij", r.T, diff, diff) / nk[:, None, None] + 1e-2 * eye
    return w, mu, cov


def log_normal(Z, mu, cov):
    """log N(z | mu_k, cov_k) for every row of Z and component k: N x K."""
    L = torch.linalg.cholesky(cov)
    diff = (Z[None] - mu[:, None]).transpose(1, 2)
    sol = torch.linalg.solve_triangular(L, diff, upper=False)
    maha = (sol ** 2).sum(1)
    logdet = 2 * torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1)
    return (-0.5 * (maha + logdet[:, None] + Z.shape[1] * math.log(2 * math.pi))).T


models = {}
for layer in LAYERS:
    X = torch.cat([torch.from_numpy(bank[layer][t][:min(seen[t], CAP)].astype(np.float32)) for t in tokens]).cuda().double()
    mean = X.mean(0)
    _, S, V = torch.pca_lowrank(X - mean, q=DIM, center=False)
    proj = V[:, :DIM] / (S[:DIM] / math.sqrt(len(X)))
    gmms = {t: fit_gmm((torch.from_numpy(bank[layer][t][:min(seen[t], CAP)].astype(np.float32)).cuda().double() - mean) @ proj)
            for t in tokens}
    models[layer] = (mean, proj, gmms)
    print("layer", layer, "mixtures fitted", flush=True)
del bank
col = {t: c for c, t in enumerate(tokens)}


# 3. Unit scores on the evaluation corpora.
def unit_scores(wav, units):
    logp, hs = forward(wav)
    unit_tokens = [[t for t in spell(u, vocab)] for u in units]
    flat_tokens = [t for ts in unit_tokens for t in ts]
    owner = [k for k, ts in enumerate(unit_tokens) for _ in ts]
    frames = viterbi(logp, flat_tokens, blank)
    result = {}
    for layer, (mean, proj, gmms) in models.items():
        Z = (hs[layer].double() - mean) @ proj
        ll = torch.stack([torch.logsumexp(torch.log(w) + log_normal(Z, mu, cov), 1) for w, mu, cov in gmms.values()], 1)
        norm = (ll - torch.logsumexp(ll, 1, keepdim=True)).cpu().numpy()
        ll = ll.cpu().numpy()
        for name, m in (("mixgop", norm), ("mixll", ll)):
            s, c = np.zeros(len(units)), np.zeros(len(units))
            for k, (tok, fr) in enumerate(zip(flat_tokens, frames)):
                if fr and tok in col:
                    s[owner[k]] += m[fr, col[tok]].mean(); c[owner[k]] += 1
            result[f"{name}-L{layer}"] = [round(float(x), 4) if n else None for x, n in zip(s / np.maximum(c, 1), c)]
    return result


scores = {"layers": LAYERS, "tokens": len(tokens), "saa": {}, "l2a": {}}
speakers = json.loads((out / "saa" / "speakers.json").read_text(encoding="utf8"))
units = paragraph_reading(data)[0]
for sid in speakers:
    scores["saa"][sid] = unit_scores(load(out / "saa" / "wav" / f"{sid}.wav"), units)
print("saa scored", len(scores["saa"]), flush=True)
l2a = out / "l2a" / "utterances.json"
if l2a.exists():
    meta = json.loads(l2a.read_text(encoding="utf8"))
    for uid, u in meta["utterances"].items():
        scores["l2a"][uid] = unit_scores(load(out / "l2a" / "wav" / f"{uid}.wav"), meta["canonical"][u["utt"]])
    print("l2a scored", len(scores["l2a"]), flush=True)
(out / "mixgop").mkdir(exist_ok=True)
(out / "mixgop" / "scores.json").write_text(json.dumps(scores), encoding="utf8")
