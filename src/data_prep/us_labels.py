# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""American read speech with dictionary labels, for the control matched to the TIMIT recognizer (METHODOLOGY.md §4.41):
LibriSpeech (Panayotov et al. 2015, CC BY 4.0), HOURS of train-clean-100 spread evenly over its speakers for training,
VAL_HOURS of dev-clean (other speakers) for validation. Labels: eSpeak NG en-us's reading of the sentence, spelled in
the base recognizer's vocabulary; no recognizer aligns or chooses anything. An utterance with a symbol the vocabulary
lacks is left out, as is one sharing four words in a row with the Speech Accent Archive's paragraph or an L2-ARCTIC
prompt (both corpora come from public-domain books, as LibriSpeech does).

Writes <out>/asr/us3_labels.json and <out>/asr/audio-us3-train.npz, audio-us3-val.npz (finetune.py --native-set us3), and
<out>/asr/us3_vocab.json: the symbols a recognizer trained on these labels can write (those heard at least SEEN times), to
be put beside its outputs as logits/<run>/vocab.json so that it is read like the TIMIT recognizers (saa_common.spell).
Usage (run_cpu.sh): python us_labels.py /data /out
"""
import json
import random
import re
import subprocess
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf

from saa_common import PARAGRAPH

data, out = Path(sys.argv[1]), Path(sys.argv[2])
SET, HOURS, VAL_HOURS, SEEN = "us3", 2.82, 0.5, 20  # 2.82 h: the first control's amount (cl3)
root = data / "librispeech" / "LibriSpeech"
vocab = json.loads((data / "hub-qnighy" / "vocab.json").read_text(encoding="utf8"))


def words(text):
    return re.sub(r"[^a-z' ]", " ", text.lower().replace("’", "'")).split()


def grams(texts):
    return {tuple(x[k:k + 4]) for x in map(words, texts) for k in range(len(x) - 3)}


TESTS = grams([PARAGRAPH]) | grams(json.loads((data / "l2arcticperceived-pr" / "arctic_prompts.json").read_text(encoding="utf8")).values())


def ids_of(text):
    """The sentence's eSpeak NG en-us phones as vocabulary ids, or (None, the symbol the vocabulary lacks)."""
    said = subprocess.run(["espeak-ng", "-q", "-v", "en-us", "--ipa", "--sep= ", text.lower()], capture_output=True, text=True).stdout
    ids = []
    for token in said.replace("\n", " ").split(" "):
        token = token.replace("ˈ", "").replace("ˌ", "").replace("-", "")
        if not token:
            continue
        if token not in vocab and token.rstrip("ː") not in vocab:
            return None, token
        ids.append(vocab.get(token, vocab.get(token.rstrip("ː"))))
    return ids, None


def audio_of(path):
    x, rate = sf.read(path, dtype="float32")
    assert rate == 16000 and x.ndim == 1
    return ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype(np.float16)


def utterances(part):
    """Speaker -> [(id, text, flac path)], from the chapters' transcript files."""
    found = {}
    for transcript in sorted((root / part).glob("*/*/*.trans.txt")):
        for line in transcript.read_text(encoding="utf8").splitlines():
            uid, text = line.split(" ", 1)
            found.setdefault(uid.split("-")[0], []).append((uid, text, transcript.parent / f"{uid}.flac"))
    return found


def prepare(part, split, hours):
    by_speaker = utterances(part)
    budget, rng, picked = hours * 3600 / len(by_speaker), random.Random(0), []
    for speaker in sorted(by_speaker):
        rows, got = by_speaker[speaker], 0.0
        rng.shuffle(rows)
        for uid, text, path in rows:
            seconds = sf.info(path).duration
            if got >= budget:
                break
            if not 0.5 <= seconds <= 12 or grams([text]) & TESTS:
                continue
            picked.append((uid, text, path))
            got += seconds
    with Pool() as pool:
        labelled = pool.map(ids_of, [text for _, text, _ in picked], chunksize=16)
        audio = pool.map(audio_of, [path for _, _, path in picked], chunksize=16)
    kept = [({"corpus": "librispeech-" + part, "id": uid, "text": text.lower(), "ids": ids, "split": split}, wav)
            for (uid, text, _), (ids, _), wav in zip(picked, labelled, audio) if ids]
    lacking = Counter(symbol for ids, symbol in labelled if ids is None)
    np.savez(out / "asr" / f"audio-{SET}-{split}.npz", keys=np.array([k["id"] for k, _ in kept]), audio=np.concatenate([w for _, w in kept]),
             offsets=np.cumsum([0] + [len(w) for _, w in kept]))
    print(part, len(by_speaker), "speakers,", len(kept), "utterances kept of", len(picked), "|", round(sum(len(w) for _, w in kept) / 16000 / 3600, 2), "h",
          "| symbols the vocabulary lacks:", lacking.most_common(8), flush=True)
    return [k for k, _ in kept]


labels = prepare("train-clean-100", "train", HOURS) + prepare("dev-clean", "val", VAL_HOURS)
(out / "asr" / f"{SET}_labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf8")
symbol = {i: t for t, i in vocab.items()}
used = Counter(i for l in labels if l["split"] == "train" for i in l["ids"])
(out / "asr" / f"{SET}_vocab.json").write_text(json.dumps({"vocab": {symbol[i]: i for i, n in used.items() if n >= SEEN}, "blank": vocab["<pad>"]}, ensure_ascii=False), encoding="utf8")
print("example:", labels[0]["text"][:60], "->", " ".join(symbol[i] for i in labels[0]["ids"][:24]))
print(len(used), "symbols in the training labels:", " ".join(f"{symbol[i]}:{n}" for i, n in used.most_common()), flush=True)
