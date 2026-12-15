# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Pairs of utterances that hold the same recorded sound in two words (issue #2): one whose dictionary expects the sound,
one whose dictionary expects another. Same speaker, whole sounds cut as in synth_errors.py (CTC spikes of f1-lpft), both
labelled with what is heard. finetune.py --pairs-set trains on them and can ask for the same answer on both sides.

In each pair, utterance A gets up to EDITS sounds its words do not expect, taken from a third utterance of the speaker;
utterance B gets the same pieces where its words expect them. A piece starts on the same 20 ms frame grid in both, so
that frame j of the sound is the same audio on both sides, up to the 10 ms cross-fades.

Writes asr/pairs-<set>.npz: audio and offsets (A then B of each pair), label ids and their offsets, and one row per
shared sound: pair, first frame in A, first frame in B, frames.

Usage (run.sh): python context_pairs.py /data /out <set of clean_sets.py>
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from layer_probe import load_ctc
from saa_common import viterbi, vocab_of

EDGE, SHORTEST, LONGEST, FADE, FRAME = 240, 640, 3200, 160, 320  # synth_errors.py's cuts; a frame is 20 ms
EDITS = 4
fade = 0.5 - 0.5 * np.cos(np.pi * np.arange(FADE) / FADE)


def speaker(uid):
    return uid.split("_")[0] if re.match(r"p\d+_", uid) else "_".join(uid.split("_")[:2])


class Sounds:
    """The sounds of a set of utterances, found with the aligner: where each can be cut, and every speaker's stock."""

    def __init__(self, rows, aligner, tok, blank):  # rows: [(id, label ids, audio)]
        self.wav = {u: w for u, _, w in rows}; self.ids = {u: list(i) for u, i, _ in rows}; self.tok = tok
        self.cuts, self.stock, self.said = {}, defaultdict(list), defaultdict(list)
        for u, ids, w in rows:
            with torch.no_grad():
                lp = aligner(torch.from_numpy(w[None].astype(np.float32)).to("cuda")).logits[0].log_softmax(-1).double().cpu().numpy()
            frames = viterbi(lp, ids, blank)
            pos = [None if not f else int(f[int(np.argmax(lp[f, t]))]) * FRAME + 200 for t, f in zip(ids, frames)]
            self.cuts[u] = [self.cut(pos, k, len(w)) for k in range(len(ids))]
            self.said[speaker(u)].append(u)
            for k, c in enumerate(self.cuts[u]):
                if c:
                    self.stock[speaker(u), tok[ids[k]]].append((u, *c))

    @staticmethod
    def cut(pos, k, n):
        if pos[k] is None:
            return None
        before = next((p for p in reversed(pos[:k]) if p is not None), None); after = next((p for p in pos[k + 1:] if p is not None), None)
        start, end = (before + EDGE if before is not None else pos[k] - 1600), pos[k] + EDGE
        # 10 ms more on the left than synth_errors.py asks: the cut moves by as much to reach the frame grid.
        if start < FADE + FRAME // 2 or end + FADE > n or (after is not None and after - pos[k] < 2 * EDGE):
            return None
        return (start, end) if SHORTEST <= end - start <= LONGEST else None

    def insert(self, u, edits, match=True):
        """Utterance u with edits [(position, piece, new label id)]: audio, labels, and each piece's first frame. match: the
        piece takes the loudness of the sound it replaces."""
        out, done, frames, ids = [], 0, {}, list(self.ids[u]); w = self.wav[u].astype(np.float32); length = 0
        for k, piece, new in sorted(edits, key=lambda e: e[0]):
            start, end = self.cuts[u][k]
            at = length + start - done  # where the sound would start in the new audio
            start += (at + FRAME // 2) // FRAME * FRAME - at  # moved by at most 10 ms, onto the grid
            old = w[start:end]; p = piece * np.clip(np.sqrt((old ** 2).mean() / ((piece ** 2).mean() + 1e-9)), 0.5, 2.0) if match else piece
            h = FADE // 2
            keep = w[done:start + h].copy(); keep[-FADE:] = keep[-FADE:] * (1 - fade) + p[:FADE] * fade
            body = p[FADE:].copy(); body[-FADE:] = body[-FADE:] * (1 - fade) + w[end - h:end + h] * fade
            frames[k] = (length + start - done) // FRAME
            out += [keep, body]; length += len(keep) + len(body); done = end + h; ids[k] = new
        out.append(w[done:]); x = np.concatenate(out)
        return ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype(np.float16), ids, frames


def kinds(tokens):
    """Sounds that may replace each other: consonant for consonant, vowel for vowel (synth_errors.py « wide »)."""
    vowels = {s for s in tokens if s[0] in "aeiouæɑɒɔəɛɜɪʊʌɐɚ"}
    return {s: "v" if s in vowels else "c" for s in tokens if s in vowels or len(s) == 1}


def apart(choice, k):
    return all(abs(k - j) > 1 for j in choice)  # two joins never touch


if __name__ == "__main__":
    data, out, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    rng = random.Random(0)
    vocab, blank = vocab_of(data, "base"); tok = {i: t for t, i in vocab.items()}
    labels = {l["id"]: l["ids"] for l in json.loads((out / "asr" / f"{name}_labels.json").read_text(encoding="utf8")) if l["split"] == "fr-train"}
    z = np.load(out / "asr" / f"audio-{name}-train.npz", allow_pickle=False); flat, off, keys = z["audio"], z["offsets"], [str(k) for k in z["keys"]]
    rows = [(k, labels[k], flat[off[i]:off[i + 1]]) for i, k in enumerate(keys) if labels[k]]
    S = Sounds(rows, load_ctc(out / "asr" / "runs" / "f1-lpft" / "ckpt-best").to("cuda").eval(), tok, blank)
    kind = kinds({tok[i] for _, ids, _ in rows for i in ids} - {"ɾ", "ʔ"})
    audio, ids_out, spans, counts = [], [], [], Counter()
    for a, _, _ in rows:
        others = [u for u in S.said[speaker(a)] if u != a]
        if not others:
            continue
        b = rng.choice(others); sa, sb = ([k for k, c in enumerate(S.cuts[u]) if c and tok[S.ids[u][k]] in kind] for u in (a, b))
        rng.shuffle(sa); ea, eb, used_a, used_b = [], [], [], []
        for k in sa:
            if len(ea) == EDITS:
                break
            p = tok[S.ids[a][k]]
            fits = [j for j in sb if apart(used_b, j) and tok[S.ids[b][j]] != p and kind[tok[S.ids[b][j]]] == kind[p]]
            if not apart(used_a, k) or not fits:
                continue
            j = rng.choice(fits); q = tok[S.ids[b][j]]
            stock = [x for x in S.stock[speaker(a), q] if x[0] not in (a, b)]
            if not stock:
                continue
            u, s, e = rng.choice(stock); piece = S.wav[u][s - FADE // 2:e + FADE // 2].astype(np.float32)
            ea.append((k, piece, vocab[q])); eb.append((j, piece, vocab[q])); used_a.append(k); used_b.append(j); counts[f"{p} → {q}"] += 1
        if not ea:
            continue
        xa, ia, fa = S.insert(a, ea); xb, ib, fb = S.insert(b, eb); n = len(audio) // 2
        audio += [xa, xb]; ids_out += [ia, ib]
        for (k, piece, _), (j, _, _) in zip(ea, eb):
            spans.append((n, fa[k], fb[j], (len(piece) - FADE - 200) // FRAME + 1))
    np.savez(out / "asr" / f"pairs-{name}.npz", audio=np.concatenate(audio), offsets=np.cumsum([0] + [len(x) for x in audio]),
             ids=np.concatenate(ids_out), ids_offsets=np.cumsum([0] + [len(x) for x in ids_out]), spans=np.array(spans, dtype=np.int64))
    # Check: on the shared frames the two sides are the same audio (correlation of the samples, loudness aside).
    r = []
    for n, fa, fb, m in rng.sample(spans, 300):
        x, y = (audio[2 * n + s][f * FRAME + FADE:(f + m) * FRAME - FADE].astype(np.float32) for s, f in ((0, fa), (1, fb)))
        if len(x) > 200 and len(x) == len(y):
            r.append(np.corrcoef(x, y)[0, 1])
    print(len(audio) // 2, "pairs,", round(sum(len(x) for x in audio) / 57.6e6, 2), "h,", len(spans), "shared sounds,",
          round(float(np.mean([s[3] for s in spans])), 1), "frames each; same audio on both sides: correlation median", round(float(np.median(r)), 4),
          "lowest decile", round(float(np.quantile(r, 0.1)), 4), "|", counts.most_common(6), flush=True)
