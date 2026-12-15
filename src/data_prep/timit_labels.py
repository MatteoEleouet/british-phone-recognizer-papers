# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Same audio, other labels (METHODOLOGY.md §4.57): TIMIT (LDC93S1, under <data>/timit,
never redistributed) labelled twice, for two runs that differ only by their labels.

- timitdict: eSpeak NG en-us's reading of each prompt, spelled in the base recognizer's vocabulary, aligned by no
  recognizer (as us_labels.py).
- timithand: TIMIT's own hand labels (.PHN), its 61 symbols written in the base's vocabulary by the fixed table HAND below.

Training: TIMIT TRAIN without the two SA sentences every speaker read (3 696 utterances, 462 speakers). Validation: about
VAL_HOURS of TIMIT TEST speakers outside its core test set (TESTSET.DOC, Table 1), also without SA, spread evenly over them
as us_labels.py does. An utterance is left out of both sets when either labelling fails: a symbol the vocabulary lacks, four
words in a row shared with the Speech Accent Archive's paragraph or an L2-ARCTIC prompt, or a duration outside 0.5-12 s.
Both sets hold the same utterances and the same audio; only the labels differ (asserted).

Writes, for SET in (timitdict, timithand): <out>/asr/SET_labels.json, audio-SET-train.npz, audio-SET-val.npz
(finetune.py --native-set SET) and SET_vocab.json, the symbols heard at least SEEN times in its training labels, to be put
beside the run's outputs as logits/<run>/vocab.json (saa_common.recognizer_vocab, read like the TIMIT recognizers).
Before writing, checks that every British unit the readout spells (the Archive paragraph, L2-ARCTIC's canonical readings)
can be spelled in each vocabulary the way second_opinion.py does (saa_common.merged, then spell).
Usage (run_cpu.sh): python timit_labels.py /data /out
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

from saa_common import PARAGRAPH, broad, merged, paragraph_reading, spell

data, out = Path(sys.argv[1]), Path(sys.argv[2])
VAL_HOURS, SEEN = 0.5, 20
root = data / "timit" / "data"
vocab = json.loads((data / "hub-qnighy" / "vocab.json").read_text(encoding="utf8"))

# TIMIT's core test set (TESTSET.DOC, Table 1): 2 men and 1 woman per dialect region. Validation avoids them.
CORE = {"MDAB0", "MWBT0", "FELC0", "MTAS1", "MWEW0", "FPAS0", "MJMP0", "MLNT0", "FPKT0", "MLLL0", "MTLS0", "FJLM0",
        "MBPM0", "MKLT0", "FNLP0", "MCMJ0", "MJDH0", "FMGD0", "MGRT0", "MNJM0", "FDHC0", "MJLN0", "MPAM0", "FMLD0"}

# The 61 TIMIT symbols (PHONCODE.DOC) in the base's vocabulary, fixed before any run. Where a TIMIT phone and eSpeak NG
# en-us agree, the symbol is the one eSpeak writes in the dictionary labels, so that the two sets share a notation and
# differ in content as far as the table allows. No context rule merges neighbours (« aa r » stays ɑː ɹ where eSpeak writes
# one token ɑːɹ), so the notation differs too: the dictionary vocabulary keeps eSpeak's r-coloured vowels (ɑːɹ, ɔːɹ, ɛɹ, ɪɹ,
# ʊɹ, aɪɚ, aɪə, iə) as single symbols, the hand vocabulary does not. The readout sums tokens by their broad phone
# (saa_common.merged), and broad("ɔːɹ") is not broad("ɔː"): at a British vowel before an orthographic r the dictionary run's
# own symbol is not counted as that vowel, which can lower its score there (correction 2026-12-14, after a referee; checked by
# paper/timit_labels_more.py, which leaves those vowels out).
HAND = {
    # vowels
    "iy": ["iː"], "ih": ["ɪ"], "eh": ["ɛ"], "ey": ["eɪ"], "ae": ["æ"], "aw": ["aʊ"], "ay": ["aɪ"], "ah": ["ʌ"],
    "oy": ["ɔɪ"], "ow": ["oʊ"], "uh": ["ʊ"],
    "aa": ["ɑː"],  # eSpeak en-us writes ɑː for both LOT and PALM, as TIMIT's aa
    "ao": ["ɔː"],
    "uw": ["uː"],
    "ux": ["ʉ"],  # TIMIT's fronted /u/ (« suit », « dew »); eSpeak writes uː there, the base vocabulary has ʉ
    "er": ["ɜː"],  # stressed r-coloured vowel: eSpeak en-us writes ɜː (« bird » b ˈɜː d); the base vocabulary has no ɝ
    "axr": ["ɚ"],  # unstressed r-coloured schwa, as eSpeak's ɚ (« butter »)
    "ax": ["ə"],
    "ix": ["ɨ"],  # high reduced vowel (« roses »); eSpeak writes ᵻ for it; ɨ is its IPA symbol, also in the vocabulary
    "ax-h": ["ə"],  # devoiced schwa (« suspect »): voicing is not a phone distinction the readout uses
    # stops and affricates; their closures (bcl ... kcl) are handled in hand_ids()
    "b": ["b"], "d": ["d"], "g": ["ɡ"], "p": ["p"], "t": ["t"], "k": ["k"], "jh": ["dʒ"], "ch": ["tʃ"],
    "dx": ["ɾ"],  # flap, kept (eSpeak also writes ɾ)
    "q": ["ʔ"],  # glottal stop, kept (eSpeak writes ʔ in « button »)
    # fricatives
    "s": ["s"], "sh": ["ʃ"], "z": ["z"], "zh": ["ʒ"], "f": ["f"], "th": ["θ"], "v": ["v"], "dh": ["ð"],
    # nasals
    "m": ["m"], "n": ["n"], "ng": ["ŋ"],
    "em": ["ə", "m"],  # syllabic m: the vocabulary has no m̩; eSpeak writes ə m (« bottom » b ˈɑː ɾ ə m)
    "en": ["n̩"],  # syllabic n: in the vocabulary, and eSpeak's symbol (« button » b ˈʌ ʔ n̩)
    "eng": ["ə", "ŋ"],  # syllabic ŋ: no ŋ̍ in the vocabulary; written as em is
    "nx": ["n"],  # nasal flap: the vocabulary has no ɾ̃, so the nasal it is
    # semivowels and glides
    "l": ["l"], "r": ["ɹ"], "w": ["w"], "y": ["j"], "hh": ["h"],
    "hv": ["h"],  # voiced h: the vocabulary has no ɦ
    "el": ["əl"],  # syllabic l: eSpeak's token əl (« bottle »), in the vocabulary beside l̩
    # pauses and silences: no phone
    "pau": [], "epi": [], "h#": [],
}
# A closure merges with the release that follows it (or the affricate made at its place); a closure without one is the stop.
CLOSURE = {"bcl": ("b", {"b"}), "dcl": ("d", {"d", "jh"}), "gcl": ("g", {"g"}), "pcl": ("p", {"p"}), "tcl": ("t", {"t", "ch"}), "kcl": ("k", {"k"})}
assert len(HAND) + len(CLOSURE) == 61
missing = sorted({s for v in HAND.values() for s in v} - set(vocab))
if missing:
    raise SystemExit(f"symbols of the hand-label table missing from the base vocabulary: {missing}")


def hand_ids(phones):
    """TIMIT phones -> vocabulary ids (closures merged with their release, pauses and silences dropped)."""
    ids = []
    for k, p in enumerate(phones):
        if p in CLOSURE:
            stop, releases = CLOSURE[p]
            if k + 1 < len(phones) and phones[k + 1] in releases:
                continue
            p = stop
        if p not in HAND:
            raise SystemExit(f"unknown TIMIT symbol {p!r}")
        ids += [vocab[s] for s in HAND[p]]
    return ids


# ---- the dictionary labels and the exclusions: us_labels.py's own functions ---------------------------------------------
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
    assert rate == 16000 and x.ndim == 1, path
    return ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype(np.float16)


# ---- the utterances ----------------------------------------------------------------------------------------------------
def utterances(part):
    """Speaker -> [(id, text, TIMIT phones, wav path)], SA sentences left out."""
    found = {}
    for phn in sorted((root / part).glob("DR*/*/*.PHN")):
        if phn.stem.upper().startswith("SA"):
            continue
        speaker = phn.parent.name
        text = phn.with_suffix(".TXT").read_text(encoding="latin-1").split(maxsplit=2)[2].strip()
        phones = [line.split()[2] for line in phn.read_text(encoding="latin-1").splitlines() if line.strip()]
        found.setdefault(speaker, []).append((f"{speaker}-{phn.stem}", text, phones, phn.parent / f"{phn.stem}.WAV.wav"))
    return found


def label(rows):
    """Both labellings of each row, its duration, and the reasons it is left out (empty when kept)."""
    with Pool() as pool:
        said = pool.map(ids_of, [text for _, text, _, _ in rows], chunksize=16)
    result = []
    for (uid, text, phones, path), (dict_ids, lacking) in zip(rows, said):
        seconds, reasons = sf.info(path).duration, []
        hand = hand_ids(phones)
        if dict_ids is None:
            reasons.append(f"dictionary symbol {lacking}")
        if not hand:
            reasons.append("no hand-labelled phone")
        if grams([text]) & TESTS:
            reasons.append("four words shared with a test text")
        if not 0.5 <= seconds <= 12:
            reasons.append("duration")
        result.append({"id": uid, "text": text.lower(), "dict": dict_ids, "hand": hand, "seconds": seconds, "path": path, "why": reasons})
    return result


def report(name, rows):
    out_rows = [r for r in rows if r["why"]]
    why = Counter("dictionary symbol" if w.startswith("dictionary symbol") else w for r in out_rows for w in r["why"])
    lacking = Counter(w[len("dictionary symbol "):] for r in out_rows for w in r["why"] if w.startswith("dictionary symbol"))
    print(f"{name}: {len(rows)} candidates, {len(out_rows)} excluded from both sets | reasons: {dict(why)} | symbols eSpeak wrote that the vocabulary lacks: {dict(lacking)}", flush=True)


train_by = utterances("TRAIN")
test_by = utterances("TEST")
assert not CORE - set(test_by), f"core speakers not found: {sorted(CORE - set(test_by))}"
train = label([row for s in sorted(train_by) for row in train_by[s]])
report("train (TIMIT TRAIN, SA left out)", train)
candidates = label([row for s in sorted(test_by) if s not in CORE for row in test_by[s]])
report("validation candidates (TIMIT TEST outside the core set, SA left out)", candidates)
val_by = {}
for r in candidates:
    val_by.setdefault(r["id"].split("-")[0], []).append(r)

budget, rng, val = VAL_HOURS * 3600 / len(val_by), random.Random(0), []
for speaker in sorted(val_by):
    rows, got = [r for r in val_by[speaker] if not r["why"]], 0.0
    rng.shuffle(rows)
    for r in rows:
        if got >= budget:
            break
        val.append(r); got += r["seconds"]
train = [r for r in train if not r["why"]]
print(f"kept: train {len(train)} utterances, {len({r['id'].split('-')[0] for r in train})} speakers, {sum(r['seconds'] for r in train) / 3600:.2f} h | "
      f"validation {len(val)} utterances, {len({r['id'].split('-')[0] for r in val})} speakers, {sum(r['seconds'] for r in val) / 3600:.2f} h", flush=True)

# ---- writing: one audio array per split, saved under both set names; labels and vocabularies per set ------------------------
symbol = {i: t for t, i in vocab.items()}
names_of = lambda v: merged(np.zeros((1, max(vocab.values()) + 1)), v["vocab"], v["blank"], (id(v), len(v["vocab"])))[1]
units = paragraph_reading(data)[0]
arctic = json.loads((out / "l2a" / "utterances.json").read_text(encoding="utf8"))["canonical"]
needed = sorted({broad(u) for u in units} | {broad(u) for reading in arctic.values() for u in reading})
SETS = {"timitdict": "dict", "timithand": "hand"}
vocabs = {}
for SET, key in SETS.items():
    used = Counter(i for r in train for i in r[key])
    vocabs[SET] = {"vocab": {symbol[i]: i for i, n in used.items() if n >= SEEN}, "blank": vocab["<pad>"]}
    names = names_of(vocabs[SET])
    unread = []
    for u in needed:
        try:
            spell(u, names)
        except KeyError:
            unread.append(u)
    if unread:
        raise SystemExit(f"{SET}: British units its vocabulary cannot spell: {unread}")
    print(f"{SET}: {len(used)} symbols in the training labels, {len(vocabs[SET]['vocab'])} heard at least {SEEN} times; "
          f"all {len(needed)} units of the readout spell | " + " ".join(f"{symbol[i]}:{n}" for i, n in used.most_common()), flush=True)

with Pool() as pool:
    audio = {split: pool.map(audio_of, [r["path"] for r in rows], chunksize=16) for split, rows in (("train", train), ("val", val))}
for SET, key in SETS.items():
    labels = [{"corpus": "timit-" + ("train" if split == "train" else "test"), "id": r["id"], "text": r["text"], "ids": r[key], "split": split}
              for split, rows in (("train", train), ("val", val)) for r in rows]
    (out / "asr" / f"{SET}_labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf8")
    (out / "asr" / f"{SET}_vocab.json").write_text(json.dumps(vocabs[SET], ensure_ascii=False), encoding="utf8")
    for split, rows in (("train", train), ("val", val)):
        np.savez(out / "asr" / f"audio-{SET}-{split}.npz", keys=np.array([r["id"] for r in rows]), audio=np.concatenate(audio[split]),
                 offsets=np.cumsum([0] + [len(w) for w in audio[split]]))

# Same utterances, same audio, other labels.
for split in ("train", "val"):
    a, b = (np.load(out / "asr" / f"audio-{SET}-{split}.npz") for SET in SETS)
    assert all(np.array_equal(a[k], b[k]) for k in ("keys", "audio", "offsets")), split
la, lb = (json.loads((out / "asr" / f"{SET}_labels.json").read_text(encoding="utf8")) for SET in SETS)
assert [(x["id"], x["split"], x["text"]) for x in la] == [(x["id"], x["split"], x["text"]) for x in lb]
differ = sum(x["ids"] != y["ids"] for x, y in zip(la, lb))
print(f"checked: both sets hold the same {len(la)} utterances and audio; their labels differ on {differ}", flush=True)
for r in train[:2]:
    print(r["id"], r["text"], "\n  dict:", " ".join(symbol[i] for i in r["dict"]), "\n  hand:", " ".join(symbol[i] for i in r["hand"]))
