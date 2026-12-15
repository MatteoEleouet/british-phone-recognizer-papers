# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Round 12 (METHODOLOGY.md §4.12): more human-perceived phones of learner speech. speechocean762 (OpenSLR 101,
CC BY 4.0; 5000 sentences, 250 Mandarin-L1 speakers, children and adults) with its authors' mispronunciation labels
(github.com/jimbozhang/speechocean762 resource/scores.json: for each word the canonical CMU phones and, where an
expert heard otherwise, the pronounced phone, a deletion or « <unk> »), joined to round 5's L2-ARCTIC training set.

A sentence's perceived phones: each word's canonical phones (stress removed) with the experts' substitutions and
deletions applied (« X* », a distorted X, counts as X); a sentence with an « <unk> » sound is left out (no label can
be written for it). ARPAbet is written in L2-ARCTIC's IPA convention (AH → ʌ, ER → ɚ) and spelled in the base
vocabulary like l2a_labels.py. Writes <out>/asr/l2aso_labels.json and audio-l2aso-{train,val}.npz (finetune.py
--replay-set l2aso); validation: L2-ARCTIC's 150 validation utterances and 150 speechocean762 sentences.

Usage (run_cpu.sh): python human_labels.py /data /out
"""
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from l2a_positions import tokens
from saa_common import spell, vocab_of

data, out = Path(sys.argv[1]), Path(sys.argv[2])
SO = data / "speechocean762"
VAL = 150
ARPA = {"AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ", "EH": "ɛ", "ER": "ə˞", "EY": "eɪ",
        "IH": "ɪ", "IY": "i", "OW": "oʊ", "OY": "ɔɪ", "UH": "ʊ", "UW": "u", "B": "b", "CH": "tʃ", "D": "d", "DH": "ð",
        "F": "f", "G": "g", "HH": "h", "JH": "dʒ", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p",
        "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ"}
vocab, _ = vocab_of(data, "base")
scores = json.loads((SO / "github-update" / "scores.json").read_text(encoding="utf8"))
paths = {}
for part in ("train", "test"):
    for line in (SO / "speechocean762" / part / "wav.scp").read_text(encoding="utf8").splitlines():
        utt, rel = line.split()
        paths[utt] = SO / "speechocean762" / rel


def perceived(sentence):
    """IPA string of what the experts heard, or None when a sound was marked unknown."""
    out_ = []
    for w in sentence["words"]:
        phones = [re.sub(r"\d", "", p) for p in w["phones"]]
        for m in w.get("mispronunciations", []):
            heard = m["pronounced-phone"]
            if heard == "<unk>" or any(t.rstrip("*") not in ARPA for t in heard.split() if t != "<DEL>"):
                return None  # an unknown sound (or the one label that is no ARPAbet phone, « I »)
            phones[m["index"]] = "" if heard == "<DEL>" else " ".join(p.rstrip("*") for p in heard.split())
        out_ += [ARPA[p] for ph in phones for p in ph.split()]
    return "".join(out_)


rows, skipped = [], {"unknown sound": 0, "unspellable": 0}
for utt in sorted(scores):
    text = perceived(scores[utt])
    if text is None:
        skipped["unknown sound"] += 1
        continue
    try:
        ids = [t for p in tokens(text) for t in spell(p, vocab)]
    except KeyError:
        skipped["unspellable"] += 1
        continue
    wav, sr = sf.read(paths[utt], dtype="float32")
    assert sr == 16000, (utt, sr)
    wav = wav if wav.ndim == 1 else wav.mean(axis=1)
    wav = ((wav - wav.mean()) / np.sqrt(wav.var() + 1e-7)).astype("float32")
    rows.append(({"corpus": "speechocean762", "id": f"so_{utt}", "text": text, "ids": ids}, wav))
random.Random(0).shuffle(rows)
so_val, so_train = rows[:VAL], rows[VAL:]

l2a_labels = {l["id"]: l for l in json.loads((out / "asr" / "l2a_labels.json").read_text(encoding="utf8"))}
labels, parts = [], {}
for split in ("train", "val"):
    z = np.load(out / "asr" / f"audio-l2a-{split}.npz", allow_pickle=False)
    audio, offsets, keys = z["audio"], z["offsets"], z["keys"]  # each z[...] access reads the whole array again
    l2a = [({k: v for k, v in l2a_labels[key].items() if k != "split"}, audio[offsets[i]:offsets[i + 1]])
           for i, key in enumerate(keys)]
    part = l2a + (so_train if split == "train" else so_val)
    offsets = np.cumsum([0] + [len(w) for _, w in part])
    np.savez(out / "asr" / f"audio-l2aso-{split}.npz", keys=np.array([k["id"] for k, _ in part]),
             audio=np.concatenate([w for _, w in part]), offsets=offsets)
    labels += [dict(k, split=f"fr-{split}") for k, _ in part]
    parts[split] = (len(part), round(sum(len(w) for _, w in part) / 16000 / 3600, 2))
(out / "asr" / "l2aso_labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf8")
so_hours = round(sum(len(w) for _, w in so_train) / 16000 / 3600, 2)
print(f"speechocean762 kept {len(rows)} of {len(scores)} ({skipped}), train {len(so_train)} ({so_hours} h);"
      f" l2aso train {parts['train']}, val {parts['val']}", flush=True)
