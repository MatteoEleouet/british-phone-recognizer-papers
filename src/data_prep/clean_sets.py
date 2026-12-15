# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""British training natives for the clean rounds (METHODOLOGY.md §4.23), free of every test text.

Left out of every split: an utterance sharing four words in a row with the Speech Accent Archive's paragraph (OpenSLR
83 has near-verbatim pieces of it, found by the third review), with an L2-ARCTIC prompt or with a private
diagnostic set. 40 % of the sentences read by OpenSLR 83's validation speakers are then reserved: nobody's reading of them is
trained on; the validation speakers' readings select checkpoints (cl*-val), and those of the speakers no recognizer
hears (« head ») calibrate thresholds (asr/calibration.json).

Training sets, nested, one random order of the 53 southern English speakers of OpenSLR 83 and VCTK together, so that
size changes neither the accent nor the mix of corpora: cl1, cl3, cl5, cl11 (an eighth, a quarter, half, all of the
speech); cl21 adds the rest of England (VCTK, OpenSLR 83 midlands and northern), another mix.

Usage (run_cpu.sh, the private set's texts mounted on /private/annotations.jsonl): python clean_sets.py /data /out
"""
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from saa_common import PARAGRAPH

data, out = Path(sys.argv[1]), Path(sys.argv[2])


def words(t):
    return re.sub(r"[^a-z' ]", " ", t.lower().replace("’", "'")).split()


def grams(texts):
    return {tuple(x[k:k + 4]) for x in map(words, texts) for k in range(len(x) - 3)}


TESTS = {"archive": grams([PARAGRAPH]),
         "arctic": grams(json.loads((data / "l2arcticperceived-pr" / "arctic_prompts.json").read_text(encoding="utf8")).values()),
         "private": grams([json.loads(l)["text"] for l in Path("/private/annotations.jsonl").read_text(encoding="utf8").splitlines()])}
left = defaultdict(int)


def clean(l):
    x = words(l["text"]); g = {tuple(x[k:k + 4]) for k in range(len(x) - 3)}
    for name, test in TESTS.items():
        if g & test:
            left[name] += 1
            return False
    return bool(l["ids"])


old = [l for l in json.loads((out / "asr" / "labels.json").read_text(encoding="utf8")) if clean(l)]
more = [l for l in json.loads((out / "asr" / "labels-more.json").read_text(encoding="utf8")) if clean(l)]
said = lambda l: " ".join(words(l["text"]))
sentences = sorted({said(l) for l in old if l["split"] == "asr-val"})
random.Random(0).shuffle(sentences)
reserved = set(sentences[:int(0.4 * len(sentences))])


def audio_of(l):
    path = out / l["wav"] if l["wav"].startswith("more-natives") else data / l["wav"]
    x, sr = sf.read(path, dtype="float32")
    x = x if x.ndim == 1 else x.mean(axis=1)
    if sr != 16000:
        import math
        from scipy.signal import resample_poly
        g = math.gcd(sr, 16000); x = resample_poly(x, 16000 // g, sr // g).astype("float32")
    return ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype(np.float16) if 8000 <= len(x) <= 16000 * 12 else None


def speaker(l):
    return l["id"].split("_")[0] if l["corpus"].startswith("vctk") else "_".join(l["id"].split("_")[:2])


def save(name, split, rows):
    np.savez(out / "asr" / f"audio-{name}-{split}.npz", keys=np.array([l["id"] for l, _ in rows]), audio=np.concatenate([w for _, w in rows]),
             offsets=np.cumsum([0] + [len(w) for _, w in rows]))


hours = lambda rows: sum(len(w) for _, w in rows) / 57.6e6
val = [(l, w) for l in old if l["split"] == "asr-val" and said(l) in reserved and (w := audio_of(l)) is not None]
calibration = [l for l in old if l["split"] == "head" and said(l) in reserved]
(out / "asr" / "calibration.json").write_text(json.dumps(calibration), encoding="utf8")
south = [l for l in old if l["split"] == "asr"] + [l for l in more if l["corpus"] == "vctk-south"]
rest = [l for l in more if l["corpus"] != "vctk-south"]
by = defaultdict(list)
for l in south:
    if said(l) not in reserved and (w := audio_of(l)) is not None:
        by[speaker(l)].append((l, w))
order = sorted(by); random.Random(0).shuffle(order)
total = sum(hours(v) for v in by.values())
sets = {}
for name, share in (("cl1", 1 / 8), ("cl3", 1 / 4), ("cl5", 1 / 2), ("cl11", 1.0)):
    rows = []
    for s in order:
        if share < 1 and hours(rows) >= share * total:
            break
        rows += by[s]
    sets[name] = rows
sets["cl21"] = sets["cl11"] + [(l, w) for l in rest if said(l) not in reserved and (w := audio_of(l)) is not None]
for name, rows in sets.items():
    save(name, "train", rows); save(name, "val", val)
    (out / "asr" / f"{name}_labels.json").write_text(json.dumps(
        [{"corpus": l["corpus"], "id": l["id"], "ids": l["ids"], "split": "fr-train"} for l, _ in rows]
        + [{"corpus": l["corpus"], "id": l["id"], "ids": l["ids"], "split": "fr-val"} for l, _ in val]), encoding="utf8")
    c = defaultdict(float)
    for l, w in rows:
        c[l["corpus"].split("-")[0]] += len(w) / 57.6e6
    print(name, len(rows), "utterances", round(hours(rows), 2), "h,", len({speaker(l) for l, _ in rows}), "speakers,", {k: round(v, 2) for k, v in c.items()}, flush=True)
assert not {said(l) for l, _ in sets["cl21"]} & reserved
print("validation", len(val), "utterances", round(hours(val), 2), "h; calibration", len(calibration), "utterances; left out for a test text", dict(left),
      "; reserved sentences", len(reserved), flush=True)
