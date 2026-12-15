"""Learners' sounds read through phonological features on an encoder nobody fine-tuned (issue #6, METHODOLOGY.md §4.30).
Feature directions as SPAM (Bharadwaj et al., arXiv:2607.09020): the frame at the centre of each sound; each PanPhon
feature split into « has it » and « has its opposite »; one direction per channel, the mean of the sounds that have it
minus the mean of the others. Here from British natives with dictionary labels, with trimmed means, each speaker's mean
frame removed.

Score of a sound: squared distance of its activations to the native mean of the expected sound, minus the distance to
the nearest other sound of its class (natives' pooled within-sound covariance, shrunk). Higher is worse.

Usage (run.sh): python feature_map.py /data /out <wavlm | w2vbert | xlsr | base>
Writes <out>/core/fm-<encoder>-L<layer>.npz and, added to the base recognizer's score (both standardised within each
sound over all learners), fmx-<encoder>-L<layer>.npz, in core_eval.py's order.
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

which = sys.argv[3]; sys.argv = sys.argv[:3]
from core_eval import L2A, U, can, data, england, french, l_ph, out, scores, units, utt
from layer_probe import load_ctc
from saa_common import broad, ft, load_logp, spell, viterbi, vocab_of

SOURCE = {"wavlm": "microsoft/wavlm-large", "w2vbert": "facebook/w2v-bert-2.0", "xlsr": "facebook/wav2vec2-xls-r-300m", "base": "facebook/wav2vec2-xlsr-53-espeak-cv-ft"}[which]
UTTERANCES, TRIM, SHRINK, EDGE, FRAME = 2000, 0.1, 0.1, 240, 320
dev = "cuda"; vocab, blank = vocab_of(data, "base"); tok = {i: t for t, i in vocab.items()}
if which == "w2vbert":
    from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertModel
    fe = SeamlessM4TFeatureExtractor.from_pretrained(SOURCE); enc = Wav2Vec2BertModel.from_pretrained(SOURCE).to(dev).eval()
    inputs = lambda x: {k: v.to(dev) for k, v in fe(x, sampling_rate=16000, return_tensors="pt").items()}
else:
    from transformers import AutoModel
    enc = (load_ctc(SOURCE).wav2vec2 if which == "base" else AutoModel.from_pretrained(SOURCE)).to(dev).eval()
    inputs = lambda x: {"input_values": torch.from_numpy(x)[None].to(dev)}


@torch.no_grad()
def layers(x):
    return torch.stack(enc(**inputs(x), output_hidden_states=True).hidden_states)[:, 0].float()  # layers x frames x size


def centres(lp, ids, n):
    """The frame at the middle of each sound, from the base recognizer's CTC spikes; None where it cannot be placed."""
    pos = [None if not f else int(f[int(np.argmax(lp[f, t]))]) * FRAME + 200 for t, f in zip(ids, viterbi(lp, ids, blank))]
    res, last = [], None
    for p in pos:
        if p is None:
            res.append(None); continue
        start, end = (last + EDGE if last is not None else p - 1600), p + EDGE; last = p
        mid = (max(start, 0) + min(end, n)) // 2
        res.append(max(0, round((mid - 200) / FRAME)))
    return res


normal = lambda x: ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype(np.float32)


def collect(items):
    """Centre frames of every sound and each speaker's mean frame. items: (speaker, key, audio, [frame or None])."""
    keep, where, total, count = [], [], defaultdict(lambda: 0), defaultdict(int)
    for spk, key, x, frames in items:
        h = layers(x); total[spk] = total[spk] + h.sum(1); count[spk] += h.shape[1]
        at = [(k, min(f, h.shape[1] - 1)) for k, f in enumerate(frames) if f is not None]
        if at:
            keep.append(h[:, [f for _, f in at]].half().cpu()); where += [(spk, key, k) for k, _ in at]
    return torch.cat(keep, 1), where, {s: (total[s] / count[s]).cpu() for s in total}


# Natives.
labels = {l["id"]: l["ids"] for l in json.loads((out / "asr" / "cl11_labels.json").read_text(encoding="utf8")) if l["split"] == "fr-train"}
z = np.load(out / "asr" / "audio-cl11-train.npz", allow_pickle=False); flat, off, keys = z["audio"], z["offsets"], [str(k) for k in z["keys"]]
picked = random.Random(0).sample([i for i, k in enumerate(keys) if labels[k]], UTTERANCES)
aligner = load_ctc("facebook/wav2vec2-xlsr-53-espeak-cv-ft").to(dev).eval()


def natives():
    for i in picked:
        x = normal(flat[off[i]:off[i + 1]].astype(np.float32)); ids = labels[keys[i]]
        with torch.no_grad():
            lp = aligner(torch.from_numpy(x)[None].to(dev)).logits[0].log_softmax(-1).double().cpu().numpy()
        spk = keys[i].split("_")[0] if keys[i].startswith("p") else "_".join(keys[i].split("_")[:2])
        yield spk, i, x, centres(lp, ids, len(x))


N, where, mean = collect(natives())
phones = [broad(tok[labels[keys[i]][k]]) for _, i, k in where]
inventory = sorted({p for p in phones if phones.count(p) >= 100})
feats = {p: np.array(ft.word_to_vector_list(p, numeric=True)[0]) for p in inventory if ft.word_to_vector_list(p, numeric=True)}  # a diphthong by its first part
inventory = [p for p in inventory if p in feats]; P = np.array(phones); F = np.stack([feats[p] for p in inventory])
channels = [(j, s) for j in range(F.shape[1]) for s in (1, -1) if 0 < (F[:, j] == s).sum() < len(inventory)]
VOWEL = np.array([feats[p][ft.names.index("syl")] == 1 for p in inventory])
print(which, "natives:", len(phones), "sounds,", len(inventory), "kinds,", len(channels), "channels,", N.shape[0], "layers", flush=True)

# Learners (and the Archive's natives), placed by the base recognizer's outputs already computed.
base_out = out / "logits" / "base"; by_utt = defaultdict(list)
for n, (u, k, _) in enumerate(L2A):
    by_utt[u].append((n, k))


def spikes_of(corpus, uid, reading, n):
    flat_, owner = [], []
    for k, u in enumerate(reading):
        t = spell(u, vocab); flat_ += t; owner += [k] * len(t)
    c = centres(load_logp(base_out / corpus / f"{uid}.bin"), flat_, n); first = {}
    for k, f in zip(owner, c):
        first.setdefault(k, f)
    return [first[k] for k in range(len(reading))]


def wav(corpus, uid):
    x, sr = sf.read(out / corpus / "wav" / f"{uid}.wav", dtype="float32"); assert sr == 16000
    return normal(x if x.ndim == 1 else x.mean(axis=1))


def archive():
    for s in french + england:
        x = wav("saa", s); yield s, s, x, spikes_of("saa", s, units, len(x))


def l2_arctic():
    for u in sorted(by_utt):
        x = wav("l2a", u); c = spikes_of("l2a", u, can[utt[u]["utt"]], len(x)); want = {k for _, k in by_utt[u]}
        yield utt[u]["speaker"], u, x, [f if k in want else None for k, f in enumerate(c)]


sets = {"saa": collect(archive()), "l2a": collect(l2_arctic())}
del aligner, enc; torch.cuda.empty_cache()
row = {s: i for i, s in enumerate(french + england)}; slot = {(u, k): n for n, (u, k, _) in enumerate(L2A)}
base = scores("base")[1]; names = {p: i for i, p in enumerate(inventory)}


def standard(v, phone):
    """Standardised within each sound over every position, no label used."""
    r = np.full(v.shape, np.nan)
    for p in np.unique(phone):
        m = phone == p; s = np.nanstd(v[m]); r[m] = (v[m] - np.nanmean(v[m])) / s if s > 0 else 0.0
    return r


for layer in range(N.shape[0]):
    X = (N[layer].float() - torch.stack([mean[s][layer] for s, _, _ in where])).to(dev); V = []
    for j, s in channels:
        on = torch.from_numpy(np.isin(P, [p for p in inventory if feats[p][j] == s])).to(dev)
        trimmed = lambda a: a.sort(0).values[int(TRIM * len(a)):len(a) - int(TRIM * len(a))].mean(0)
        v = trimmed(X[on]) - trimmed(X[~on]); V.append(v / v.norm())
    V = torch.stack(V); A = (X @ V.T).double(); known = torch.from_numpy(np.isin(P, inventory)).to(dev)
    idx = torch.tensor([names.get(p, 0) for p in P], device=dev); M = torch.stack([A[(idx == i) & known].mean(0) for i in range(len(inventory))])
    R = (A - M[idx])[known]; C = R.T @ R / len(R); C = (1 - SHRINK) * C + SHRINK * torch.diag(torch.diag(C)); W = torch.linalg.inv(C)
    res = {"saa": np.full((len(french) + len(england), len(units)), np.nan), "l2a": np.full(len(L2A), np.nan)}
    for corpus, (H, at, centre) in sets.items():
        a = ((H[layer].float() - torch.stack([centre[s][layer] for s, _, _ in at])).to(dev) @ V.T).double()
        D = torch.stack([((a - M[i]) @ W * (a - M[i])).sum(1) for i in range(len(inventory))], 1).cpu().numpy()
        for (s, u, k), d in zip(at, D):
            p = names.get(broad(units[k] if corpus == "saa" else can[utt[u]["utt"]][k]))
            if p is None:
                continue
            others = (VOWEL == VOWEL[p]) & (np.arange(len(inventory)) != p); score = d[p] - d[others].min()
            if corpus == "saa":
                res["saa"][row[s], k] = score
            else:
                res["l2a"][slot[u, k]] = score
    cal = np.zeros(1)
    np.savez(out / "core" / f"fm-{which}-L{layer:02d}.npz", cal=cal, **res)
    learners = slice(0, len(french)); mix = {"saa": np.full(res["saa"].shape, np.nan)}
    mix["saa"][learners] = standard(res["saa"][learners], np.tile(U, (len(french), 1))) + standard(base["saa"][learners], np.tile(U, (len(french), 1)))
    mix["l2a"] = standard(res["l2a"], l_ph) + standard(base["l2a"], l_ph)
    np.savez(out / "core" / f"fmx-{which}-L{layer:02d}.npz", cal=cal, **mix)
print(which, "scored; sounds left out", {k: int(np.isnan(v).sum()) for k, v in res.items()}, flush=True)
