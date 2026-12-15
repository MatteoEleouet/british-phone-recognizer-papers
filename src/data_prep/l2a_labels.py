# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Round 5 (METHODOLOGY.md §4.5): human-annotated learner speech for training. L2-ARCTIC's perceived phones
(changelinglab/l2arcticperceived-pr, CC BY-NC 4.0) of 18 of its 24 learners, the other six (one per L1, HELD_OUT)
kept for testing; no French speaker is in L2-ARCTIC, so the Speech Accent Archive's French learners stay unseen.

The perceived transcriptions (ARPAbet mapped to IPA) are tokenized as in l2a_posterior.py and spelled in the base
vocabulary (saa_common.spell). Writes <out>/asr/l2a_labels.json and the audio caches audio-l2a-train.npz,
audio-l2a-val.npz (finetune.py's replay format: finetune.py --replay-set l2a); validation: VAL utterances of the
training speakers. Usage (run.sh): python l2a_labels.py /data /out
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from saa_common import spell, vocab_of

data, out = Path(sys.argv[1]), Path(sys.argv[2])
HELD_OUT = {"ABA", "ASI", "HJK", "BWC", "EBVS", "HQTV"}  # Arabic, Hindi, Korean, Mandarin, Spanish, Vietnamese
VAL = 150
MERGE = {("e", "ɪ"): "eɪ", ("a", "ɪ"): "aɪ", ("a", "ʊ"): "aʊ", ("o", "ʊ"): "oʊ", ("ɔ", "ɪ"): "ɔɪ",
         ("t", "ʃ"): "tʃ", ("d", "ʒ"): "dʒ"}
vocab, _ = vocab_of(data, "base")


def tokens(transcript):
    out_ = []
    for c in transcript.replace("g", "ɡ"):
        if c == "˞" and out_:
            out_[-1] = "ɚ" if out_[-1] == "ə" else out_[-1] + c
        elif out_ and (out_[-1], c) in MERGE:
            out_[-1] = MERGE[out_[-1], c]
        else:
            out_.append(c)
    return out_


d = pd.read_parquet(data / "l2arcticperceived-pr" / "data" / "test-00000-of-00001.parquet")
d["speaker"] = d["id"].str.split("_").str[0]
d = d[~d["speaker"].isin(HELD_OUT)].sample(frac=1.0, random_state=0)
rows, unknown = [], {}
for _, r in d.iterrows():
    try:
        ids = [t for p in tokens(r["transcript"]) for t in spell(p, vocab)]
    except KeyError as e:
        unknown[str(e)] = unknown.get(str(e), 0) + 1
        continue
    wav, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
    wav = wav if wav.ndim == 1 else wav.mean(axis=1)
    wav = ((wav - wav.mean()) / np.sqrt(wav.var() + 1e-7)).astype("float32")
    rows.append(({"corpus": "l2arctic", "id": r["id"], "text": r["transcript"], "ids": ids}, wav))
val, train = rows[:VAL], rows[VAL:]
labels = []
for split, part in (("fr-train", train), ("fr-val", val)):
    offsets = np.cumsum([0] + [len(w) for _, w in part])
    np.savez(out / "asr" / f"audio-l2a-{split[3:]}.npz", keys=np.array([k["id"] for k, _ in part]),
             audio=np.concatenate([w for _, w in part]), offsets=offsets)
    labels += [dict(k, split=split) for k, _ in part]
(out / "asr" / "l2a_labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf8")
print("l2a train", len(train), round(sum(len(w) for _, w in train) / 16000 / 3600, 2), "h | val", len(val),
      "| speakers", d["speaker"].nunique(), "| unspellable:", unknown, flush=True)
