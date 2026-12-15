# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Test F (METHODOLOGY.md §4.18): labels that say what the British natives said. The training labels so far are one
G2P reading per sentence; natives reduce, elide and glottalise, and a recognizer trained against the dictionary form
learns to write it whatever was said (tests A-D, rounds 11-12). After Grafé & Van hamme (2025, arXiv:2509.05399:
training over a graph of pronunciations) and Kumar et al. (2026, arXiv:2609.30160: token-level tolerance), but as a
hard choice made once before training, each training utterance is re-read by the base model, the least normalising
recognizer of the bench:
- « rules »: its best path through the sentence's connected-speech variants (saa_common.knowledge_alternatives, and
  the isolated-word form where espeak-ng's sentence reading differs);
- « heard »: the same, and where the base hears another sound of the British inventory clearly (log posterior ratio
  of the label below -4, the other sound's posterior above 0.5), the label becomes that sound.
Validation labels are untouched, so that validation PER stays comparable with f1-lpft.

Usage (run.sh): python variant_labels.py /data /out
Writes asr/variant_labels.json ({corpus/id: {"rules": ids, "heard": ids}}) for finetune.py --labels-file.
"""
import json
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from layer_probe import load_ctc
from saa_common import align, knowledge_alternatives, spell, viterbi_graph, vocab_of

data, out = Path(sys.argv[1]), Path(sys.argv[2])
CLEAR, SURE = -4.0, np.log(0.5)
vocab, blank = vocab_of(data, "base")
tok = {i: t for t, i in vocab.items()}
rows = [l for l in json.loads((out / "asr" / "labels.json").read_text(encoding="utf8")) if l["split"] == "asr"]
inventory = sorted({i for l in rows for i in l["ids"]})


def words_of(text):
    return [w for w in (re.sub(r"[^a-z']", "", t.lower().replace("’", "'")) for t in text.split()) if w.strip("'")]


def isolated(word):
    ipa = subprocess.run(["espeak-ng", "-v", "en-gb", "-q", "--ipa", "--sep= ", word], capture_output=True, text=True).stdout
    return [u for u in ipa.replace("ˈ", "").replace("ˌ", "").replace("-", "").split() if u]


with ThreadPoolExecutor(16) as ex:
    vocabulary = sorted({w for l in rows for w in words_of(l["text"])})
    form = dict(zip(vocabulary, ex.map(isolated, vocabulary)))
z = np.load(out / "asr" / "audio-asr.npz", allow_pickle=False)
audio, offsets, keys = z["audio"], z["offsets"], list(z["keys"])
assert keys == [l["corpus"] + "/" + l["id"] for l in rows]
model = load_ctc("facebook/wav2vec2-xlsr-53-espeak-cv-ft").to("cuda").eval()
result, changes, total = {}, {"rules": Counter(), "heard": Counter()}, 0
for n, l in enumerate(rows):
    ids = l["ids"]
    total += len(ids)
    key = l["corpus"] + "/" + l["id"]
    wav = audio[offsets[n]:offsets[n + 1]]
    if not ids or len(wav) < 1600:
        result[key] = {"rules": ids, "heard": ids}
        continue
    units = [tok[i] for i in ids]
    words = words_of(l["text"])
    flat = [(w, u) for w, word in enumerate(words) for u in form[word]]
    to_iso = align(units, [u for _, u in flat])
    word_of, last = [], 0
    for j in to_iso:
        last = max(last, flat[j][0]) if j is not None else last
        word_of.append(last)
    word_units = [[u for u, w in zip(units, word_of) if w == k] for k in range(len(words))]
    alts = knowledge_alternatives(words, word_units)
    for k, j in enumerate(to_iso):
        if j is not None and flat[j][1] != units[k]:
            alts[k].add((flat[j][1],))
    slots = []
    for k, i in enumerate(ids):
        options = [[i]]
        for a in sorted(alts[k]):
            try:
                o = [t for u in a for t in spell(u, vocab)]
            except KeyError:
                continue
            if o not in options:
                options.append(o)
        slots.append(options)
    with torch.no_grad():
        lp = model(torch.from_numpy(np.ascontiguousarray(wav)[None]).to("cuda")).logits[0].log_softmax(-1).double().cpu().numpy()
    chosen, frames = viterbi_graph(lp, slots, blank)
    rules, heard = [], []
    for k, a in enumerate(chosen):
        o = slots[k][a] if a is not None else []
        if o != [ids[k]]:
            changes["rules"][f"{tok[ids[k]]} → {' '.join(tok[t] for t in o) or '∅'}"] += 1
        rules += o
        new = list(o)
        fr = frames.get((k, a, 0)) if a is not None and len(o) == 1 else None
        if fr:
            t = o[0]
            other = lp[fr].copy(); other[:, t] = -np.inf; other[:, blank] = -np.inf
            f = int(np.argmax(other.max(1))); best = int(other[f].argmax())
            ratio = float((lp[fr, t] - np.delete(lp[fr], t, 1).max(1)).mean())
            if ratio < CLEAR and best in inventory and lp[fr[f], best] > SURE:
                new = [best]
                changes["heard"][f"{tok[t]} → {tok[best]}"] += 1
        heard += new
    result[key] = {"rules": rules, "heard": heard}
(out / "asr" / "variant_labels.json").write_text(json.dumps(result), encoding="utf8")
for k, c in changes.items():
    print(f"{k}: {sum(c.values())} changes over {total} labels ({100 * sum(c.values()) / total:.1f} %):", dict(c.most_common(25)), flush=True)
