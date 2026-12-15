# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""French native speech for the L1-preserving replay (METHODOLOGY.md S8): Multilingual LibriSpeech French
(facebook/multilingual_librispeech, CC BY 4.0), its 9-hour limited-supervision split for training and part of its dev
split for validation, labelled in IPA by espeak-ng fr and spelled in the recognizer's vocabulary (the base model was
fine-tuned on espeak phonemisations, French included, so its vocabulary holds the French phones: ʁ, y, ø, œ, nasal
vowels). /ɥ/, absent from the vocabulary, is spelled /y/. Utterances with another unknown symbol are left out.

Multilingual set (« ml », for the PRiSM hypothesis that language diversity matters, METHODOLOGY.md §4.2): French and
six other MLS languages (German, Spanish, Italian, Dutch, Polish, Portuguese) with equal shares, the same total hours
as the French set, each labelled by its espeak-ng voice; validation the same number of utterances, equal per language.

Writes <out>/asr/<set>_labels.json and the audio caches <out>/asr/audio-<set>-train.npz, audio-<set>-val.npz
(finetune.py's format). Usage (run.sh): python fr_labels.py /data /out [validation utterances, default 300] [fr|ml]
"""
import io
import json
import random
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

data, out = Path(sys.argv[1]), Path(sys.argv[2])
n_val = int(sys.argv[3]) if len(sys.argv) > 3 else 300
SET = sys.argv[4] if len(sys.argv) > 4 else "fr"
# MLS folder -> espeak-ng voice (Brazilian Portuguese: MLS Portuguese comes mostly from Brazilian LibriVox readers).
VOICES = {"french": "fr", "german": "de", "spanish": "es", "italian": "it", "dutch": "nl", "polish": "pl",
          "portuguese": "pt-br"}
LANGS = ["french"] if SET == "fr" else list(VOICES)
vocab = json.loads((data / "hub-qnighy" / "vocab.json").read_text(encoding="utf8"))
SPELL = {"ɥ": "y"}


def phonemes(text, voice="fr"):
    """espeak-ng phonemes, one per space-separated token (word boundaries dropped)."""
    r = subprocess.run(["espeak-ng", "-q", "-v", voice, "--ipa", "--sep= ", text], capture_output=True, text=True)
    return [t for t in r.stdout.replace("\n", " ").split(" ") if t and t not in ("ˈ", "ˌ")]


def ids_of(item):
    text, voice = item
    out_ids = []
    for t in phonemes(text, voice):
        t = t.replace("ˈ", "").replace("ˌ", "").replace("-", "")
        if not t:
            continue
        t = SPELL.get(t, t)
        if t in vocab:
            out_ids.append(vocab[t])
        elif t.rstrip("ː") in vocab:
            out_ids.append(vocab[t.rstrip("ː")])
        else:
            return None, t
    return out_ids, None


def load(audio_bytes):
    wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    assert sr == 16000, sr
    return ((wav - wav.mean()) / np.sqrt(wav.var() + 1e-7)).astype("float32")


def prepare(split, table, lang="french"):
    rows = table.to_pylist()
    with Pool() as pool:
        labelled = pool.map(ids_of, [(r["transcript"], VOICES[lang]) for r in rows], chunksize=32)
        wavs = pool.map(load, [r["audio"]["bytes"] for r in rows], chunksize=32)
    kept, unknown = [], {}
    for r, (ids, bad), wav in zip(rows, labelled, wavs):
        if ids is None:
            unknown[bad] = unknown.get(bad, 0) + 1
            continue
        kept.append(({"corpus": "mls-" + VOICES[lang], "id": r["id"], "text": r["transcript"], "ids": ids, "split": split}, wav))
    print(lang, split, len(kept), "kept of", len(rows), "| unknown symbols:",
          dict(sorted(unknown.items(), key=lambda x: -x[1])[:8]),
          "|", round(sum(len(w) for _, w in kept) / 16000 / 3600, 2), "h", flush=True)
    return kept


def save(split, kept):
    offsets = np.cumsum([0] + [len(w) for _, w in kept])
    np.savez(out / "asr" / f"audio-{SET}-{split[3:]}.npz", keys=np.array([k["id"] for k, _ in kept]),
             audio=np.concatenate([w for _, w in kept]), offsets=offsets)
    return [k for k, _ in kept]


# The French set's size fixes every set's: the multilingual one shares the same hours equally among its languages.
FRENCH_SECONDS = 28_080  # 7.8 h, the French set's training audio (RESULTS.md, S8)
train_kept, val_kept = [], []
for lang in LANGS:
    root = data / f"mls-{lang}"
    tr = prepare("fr-train", pq.read_table(root / "9_hours-00000-of-00001.parquet"), lang)
    va = prepare("fr-val", pq.read_table(root / "dev-00000-of-00001.parquet").slice(0, n_val), lang)
    if SET != "fr":
        random.Random(0).shuffle(tr)
        budget, got, keep = FRENCH_SECONDS / len(LANGS) * 16000, 0, []
        for k, w in tr:
            if got >= budget:
                break
            keep.append((k, w)); got += len(w)
        tr, va = keep, va[: n_val // len(LANGS)]
    train_kept += tr; val_kept += va
train, val = save("fr-train", train_kept), save("fr-val", val_kept)
print(SET, "train", len(train), round(sum(len(w) for _, w in train_kept) / 16000 / 3600, 2), "h | val", len(val), flush=True)
(out / "asr" / f"{SET}_labels.json").write_text(json.dumps(train + val, ensure_ascii=False), encoding="utf8")
print("example:", train[0]["text"][:60], "→", " ".join({i: t for t, i in vocab.items()}[i] for i in train[0]["ids"][:24]), flush=True)
