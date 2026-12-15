"""Aspiration of /p t k/, labelled for free by English itself (issue #7, METHODOLOGY.md §4.33): aspirated at the start of a
stressed word (*pin*), not after a word-initial /s/ (*spin*). A logistic regression on a frozen encoder that is given only
the sound, from 10 ms before the release to 150 ms after it, so that it never hears the /s/. Compared with the voice onset
time, which needs no model; then tried on the Archive's French learners and England natives, and on the app's live takes.

Usage (run.sh): python aspiration.py /data /out [wavlm | base]   Writes <out>/saa/aspiration-<encoder>.json, and the sounds
themselves for aspiration_small.py (<out>/saa/aspiration-clips.npz).
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.stats import spearmanr

from layer_probe import load_ctc
from logits_store import has_logits
from saa_common import PARAGRAPH, align, auc, broad, load_logp, viterbi, vocab_of
from stops import onset

data, out = Path(sys.argv[1]), Path(sys.argv[2]); which = sys.argv[3] if len(sys.argv) > 3 else "wavlm"
BEFORE, AFTER, dev = 160, 2400, "cuda"
vocab, blank = vocab_of(data, "base"); tok = {i: t for t, i in vocab.items()}
lexicon = json.loads((data / "lexicon" / "lexicon-en.json").read_text(encoding="utf8"))["uk"]
# The vowel that carries the stress, for words of two vowels or more (the application's public/pronunciation/stress-en-gb.json).
stressed = {w: int(n) for n, ws in json.loads((data / "lexicon" / "stress-en-gb.json").read_text(encoding="utf8"))["stress"].items() for w in ws.split(" ")}
WEAK = {"to", "can", "could", "per", "till", "too", "tis", "cause"}
vowel = lambda p: p[0] in "aeiouæɑɒɔəɛɜɪʊʌɐ"
clean = lambda t: [w.strip(".,:;!?\"'()").lower().replace("’", "'") for w in t.split()]


def stops_of(text):
    """[(index of the stop in the dictionary reading, stop, next vowel, aspirated)] and the reading, or None."""
    reading, found = [], []
    for w in clean(text):
        if not w:
            continue
        if w not in lexicon:
            return None
        p = lexicon[w].split(" ")
        if w not in WEAK and (sum(map(vowel, p)) == 1 or stressed.get(w) == 0):  # the first syllable is the stressed one
            if len(p) > 1 and p[0] in "ptk" and vowel(p[1]):
                found.append((len(reading), p[0], broad(p[1]), 1, w))
            elif len(p) > 2 and p[0] == "s" and p[1] in "ptk" and vowel(p[2]):
                found.append((len(reading) + 1, p[1], broad(p[2]), 0, w))
        reading += p
    return found, reading


def spikes(lp, ids):
    return [None if not f else int(f[int(np.argmax(lp[f, t]))]) * 320 + 200 for t, f in zip(ids, viterbi(lp, ids, blank))]


def release(x, pos, k):
    """(release, voicing onset) of sound k, as vot.py."""
    if pos[k] is None:
        return None
    prev = next((p for p in reversed(pos[:k]) if p is not None), None)
    return onset(x / (np.abs(x).max() + 1e-9), max(pos[k] - 1600, prev + 240 if prev is not None else 0), pos[k] + 640)


normal = lambda x: (x - x.mean()) / np.sqrt(x.var() + 1e-7)
if which == "base":
    enc = load_ctc("facebook/wav2vec2-xlsr-53-espeak-cv-ft").wav2vec2.to(dev).eval()
else:
    from transformers import AutoModel
    enc = AutoModel.from_pretrained("microsoft/wavlm-large").to(dev).eval()


@torch.no_grad()
def heard(x, r):
    """The encoder's layers on the sound alone, averaged over its frames: layers x size."""
    a = max(0, r - BEFORE); clip = x[a:a + BEFORE + AFTER].astype(np.float32)
    if len(clip) < BEFORE + AFTER:
        return None
    return torch.stack(enc(torch.from_numpy(clip)[None].to(dev), output_hidden_states=True).hidden_states)[:, 0].mean(1).float().cpu()


# British natives.
texts = {l["id"]: l["text"] for f in ("labels.json", "labels-more.json") for l in json.loads((out / "asr" / f).read_text(encoding="utf8"))}
labels = {l["id"]: l["ids"] for l in json.loads((out / "asr" / "cl11_labels.json").read_text(encoding="utf8")) if l["split"] == "fr-train"}
z = np.load(out / "asr" / "audio-cl11-train.npz", allow_pickle=False); flat, off, keys = z["audio"], z["offsets"], [str(k) for k in z["keys"]]
found = defaultdict(list)
for i, k in enumerate(keys):
    s = stops_of(texts[k]) if labels[k] else None
    if s:
        at = align([broad(p) for p in s[1]], [broad(tok[t]) for t in labels[k]])
        for n, stop, v, asp, w in s[0]:
            if at[n] is not None and broad(tok[labels[k][at[n]]]) == stop:
                found[stop, v, asp].append((i, at[n], k.split("_")[0] if k.startswith("p") else "_".join(k.split("_")[:2])))
rng = random.Random(0); picked = []
for stop, v, _ in [c for c in found if c[2] == 0]:  # as many of each kind, for each stop and vowel
    n = min(len(found[stop, v, 0]), len(found[stop, v, 1]), 150)
    for asp in (0, 1):
        picked += [(x, stop, asp) for x in rng.sample(found[stop, v, asp], n)]
aligner = load_ctc("facebook/wav2vec2-xlsr-53-espeak-cv-ft").to(dev).eval(); X, Y, S, G, VOT, C = [], [], [], [], [], []
clip_of = lambda x, r: x[max(0, r - BEFORE):max(0, r - BEFORE) + BEFORE + AFTER].astype(np.float32)
for (i, k, spk), stop, asp in picked:
    x = normal(flat[off[i]:off[i + 1]].astype(np.float64))
    with torch.no_grad():
        lp = aligner(torch.from_numpy(x.astype(np.float32))[None].to(dev)).logits[0].log_softmax(-1).double().cpu().numpy()
    r = release(x, spikes(lp, labels[keys[i]]), k); h = heard(x, r[0]) if r else None
    if h is not None:
        X.append(h); Y.append(asp); S.append(stop); G.append(spk); VOT.append((r[1] - r[0]) / 16); C.append(clip_of(x, r[0]))
X, Y, S, G, VOT = torch.stack(X, 1), np.array(Y), np.array(S), np.array(G), np.array(VOT)
apart = np.isin(G, rng.sample(sorted(set(G)), max(6, len(set(G)) // 5)))
print(which, len(Y), "stops,", int(Y.sum()), "aspirated,", len(set(G)), "speakers,", int(apart.sum()), "stops kept apart", flush=True)


def within(score, y, stop):
    """AUC inside each stop, weighted by its pairs."""
    n = d = 0.0
    for s in "ptk":
        a, b = score[(stop == s) & (y == 1)], score[(stop == s) & (y == 0)]
        if len(a) and len(b):
            n += auc(a, b) * len(a) * len(b); d += len(a) * len(b)
    return n / d if d else float("nan")


def fit(layer, rows):
    x = X[layer][rows].double(); m, s = x.mean(0), x.std(0) + 1e-6; x = (x - m) / s; y = torch.from_numpy(Y[rows]).double()
    w = torch.zeros(x.shape[1] + 1, dtype=torch.double, requires_grad=True); opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def step():
        opt.zero_grad(); loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w[1:] + w[0], y) + 0.01 * (w[1:] ** 2).sum(); loss.backward(); return loss
    opt.step(step); w = w.detach()
    return lambda h: (((h.double() - m) / s) @ w[1:] + w[0]).numpy()


inner = sorted(set(G[~apart])); rng.shuffle(inner); tune = np.isin(G, inner[: len(inner) // 5])  # the layer, on speakers of the training part
layer_auc = [within(fit(l, ~apart & ~tune)(X[l][tune]), Y[tune], S[tune]) for l in range(X.shape[0])]
best = int(np.argmax(layer_auc)); judge = fit(best, ~apart); native = judge(X[best][apart])
res = {"layer": best, "by layer": [round(a, 3) for a in layer_auc], "natives kept apart": {"encoder": round(within(native, Y[apart], S[apart]), 3), "voice onset time": round(within(VOT[apart], Y[apart], S[apart]), 3)},
       "median voice onset time, aspirated and not": [round(float(np.median(VOT[Y == a])), 1) for a in (1, 0)]}
print(json.dumps(res), flush=True)


def apply(x, text, lp):
    """[(word, stop, aspirated in English, score, voice onset time)] of one recording."""
    s = stops_of(text)
    if not s:
        return []
    ids = [t for p in s[1] for t in [vocab[p]]]; pos = spikes(lp, ids); rows = []
    for n, stop, _, asp, w in s[0]:
        r = release(x, pos, n); h = heard(x, r[0]) if r else None
        if h is not None:
            rows.append((w, stop, asp, float(judge(h[best][None])[0]), (r[1] - r[0]) / 16)); later.append(clip_of(x, r[0]))
    return rows


later = []
people = json.loads((out / "saa" / "speakers.json").read_text(encoding="utf8")); rows = []
for g in ("england", "french"):
    for sid in sorted(s for s, v in people.items() if g in v["groups"]):
        x, _ = sf.read(out / "saa" / "wav" / f"{sid}.wav"); x = normal(x if x.ndim == 1 else x.mean(axis=1))
        rows += [(g, sid, *r) for r in apply(x, PARAGRAPH, load_logp(out / "logits" / "base" / "saa" / f"{sid}.bin"))]
for p in sorted((data / "live").glob("*_uk.wav")):
    meta = json.loads(p.with_suffix(".json").read_text(encoding="utf8")) if p.with_suffix(".json").exists() else {}
    f = out / "logits" / "base" / "live" / f"{p.stem}.bin"
    if meta.get("sentence") and has_logits(f):
        x, sr = sf.read(p); x = x if x.ndim == 1 else x.mean(axis=1)
        if sr != 16000:
            import math
            from scipy.signal import resample_poly
            g_ = math.gcd(sr, 16000); x = resample_poly(x, 16000 // g_, sr // g_)
        rows += [(f"live {meta.get('speaker', '?')}", p.stem, *r) for r in apply(normal(x), meta["sentence"], load_logp(f))]
groups = sorted({r[0] for r in rows})
for g in groups:
    for asp in (1, 0):
        m = [r for r in rows if r[0] == g and r[4] == asp]
        if m:
            res[f"{g}, {'aspirated' if asp else 'after s'}"] = {"stops": len(m), "median score": round(float(np.median([r[5] for r in m])), 2), "median voice onset time": round(float(np.median([r[6] for r in m])), 1)}
a = [r for r in rows if r[0] == "england" and r[4] == 1]; b = [r for r in rows if r[0] == "french" and r[4] == 1]
res["England natives against French learners, AUC"] = {"encoder": round(within(np.array([r[5] for r in a + b]), np.array([1] * len(a) + [0] * len(b)), np.array([r[3] for r in a + b])), 3),
                                                       "voice onset time": round(within(np.array([r[6] for r in a + b]), np.array([1] * len(a) + [0] * len(b)), np.array([r[3] for r in a + b])), 3)}
res["French learners, rank correlation of the score with the voice onset time"] = round(float(spearmanr([r[5] for r in b], [r[6] for r in b]).statistic), 3)
np.savez(out / "saa" / "aspiration-clips.npz", native=np.stack(C), aspirated=Y, stop=S, speaker=G, apart=apart, vot=VOT, later=np.stack(later))
(out / "saa" / f"aspiration-{which}.json").write_text(json.dumps({**res, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf8")
print(json.dumps({k: v for k, v in res.items() if k not in ("by layer", "natives kept apart", "layer")}, indent=1, ensure_ascii=False), flush=True)
