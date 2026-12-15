# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Full-precision recognizer outputs for evaluation (METHODOLOGY.md §6), on the GPU, one utterance at a time (no
padding effects), in fp32: the base model or a fine-tuned checkpoint.

Covers everything the app bench needs to judge with this recognizer: the live takes (data/live/*_uk.wav), the four
British reference voices of the live sentences (data/ref/live-<voice>/pNN.wav), the « head » split of OpenSLR 83 (never
heard in fine-tuning; for the scoring head and the over-normalisation probe), the « asr-val » split (for the reported
fp32 phone error rate) and the British Phonon calibration voices
(for the scoring head). Writes raw logits (float32 T×V) into one pack per corpus, <out>/logits/<name>/<corpus>.pt
(logits_store.py; the corpus is the first folder of the recording's path relative to the data folder, or saa, l2a, ...), which
readers load with logits_store (packed first, the former per-recording .bin files of older runs as fallback).

Usage (run.sh): [CORPORA=saa,l2a | live,ref] python logits.py /data /out <name: base | a run under asr/runs> [checkpoint, default ckpt-best]
  base-x<N> is the base read after its Nth encoder layer (of 24).
  <name>@a<k>-<first>-<last> is <name> with attention limited, in encoder layers first to last, to frames at most k away
  (METHODOLOGY.md §4.43), e.g. base@a12-17-24.
  <name>@r<k>-<first>-<last>-<draw> keeps in each row as many keys as @a<k>-<first>-<last>, chosen at random (draw: the
  generator's seed; METHODOLOGY.md §4.63), e.g. base@r3-9-16-0.
  <name>@s<k>-<first>-<last>-<draw> is @r with each frame keeping itself and as many other random keys as make the same count
  (METHODOLOGY.md §4.72, mask a), e.g. base@s3-9-16-0.
  <name>@n<near>-<far>-<first>-<last> keeps, in encoder layers first to last, only the keys with near <= |t - s| <= far
  (METHODOLOGY.md §4.72, mask b), e.g. base@n4-7-9-16.
  <name>@b<first>-<last>[h] is <name> with blocks first to last taken from the base (METHODOLOGY.md §4.46): block 0 the
  feature projection and the positional convolution, blocks 1 to 24 the transformer layers; h also the final layer norm
  and the output layer, e.g. k-neutral-cl11-s0@b17-24h, or @b25-25h for h alone.
  A checkpoint written hf:<id> is an external recognizer from the Hugging Face hub (already in the cache).
  A checkpoint given as an absolute path is loaded as is (an external baseline, e.g. GBPhone:
  python logits.py /data /out gbphone /data/gbphone/GBPhone/checkpoint-2300).
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from layer_probe import limit_attention, load_ctc, random_attention, shifted_band
from logits_store import add_to_pack, packed_keys, split_key
from saa_common import evaluation_paths, output_path

BASE = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"


def split_name(name):
    """(run, kind, spec): « k-neutral-cl11-s0@b17-24h » gives (« k-neutral-cl11-s0 », « b », « 17-24h »); kind is
    empty without a suffix."""
    run, _, suffix = name.partition("@")
    assert suffix[:1] in ("", "a", "b", "r", "s", "n"), f"unknown suffix @{suffix}"
    return run, suffix[:1], suffix[1:]


def take_from_base(model, base, first, last, head):
    """Sets blocks first to last (0: feature projection and positional convolution; 1 to 24: the transformer layers; 25:
    none) and, with head, the final layer norm and the output layer, to the base's state dict `base`. The convolutional
    feature extractor is frozen in every run, hence already the base's. Returns the number of tensors replaced."""
    assert 0 <= first <= last <= 25, f"blocks {first}-{last}"
    assert not getattr(model.config, "layer_weighted", False), "a layer-weighted run has no single output layer to swap"
    groups = ["wav2vec2.feature_projection.", "wav2vec2.encoder.pos_conv_embed."] if first == 0 else []
    groups += [f"wav2vec2.encoder.layers.{i - 1}." for i in range(max(first, 1), min(last, 24) + 1)]
    groups += ["wav2vec2.encoder.layer_norm.", "lm_head."] if head else []
    assert groups, "nothing to replace"
    own = model.state_dict()  # tensors sharing the model's storage
    replaced = 0
    with torch.no_grad():
        for prefix in groups:
            keys = [k for k in own if k.startswith(prefix)]
            assert keys, f"no tensor under {prefix}"
            for k in keys:
                assert own[k].shape == base[k].shape, f"{k}: {own[k].shape} against the base's {base[k].shape}"
                own[k].copy_(base[k])
            replaced += len(keys)
    return replaced


data, out, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
run, kind, spec = split_name(name)
ckpt = sys.argv[4] if len(sys.argv) > 4 else "ckpt-best"
if ckpt.startswith("hf:"):
    # An external wav2vec2 CTC recognizer from the Hugging Face hub (e.g. hf:KoelLabs/xlsr-english-01): its own
    # vocabulary is written next to its outputs for the evaluations (saa_common.recognizer_vocab).
    source = ckpt[3:]
elif run == "base" or run.startswith("base-x"):
    source = BASE
else:
    source = Path(ckpt) if ckpt.startswith("/") else out / "asr" / "runs" / run / ckpt
if ckpt.startswith("hf:"):  # any CTC architecture of the hub (HuPER is a WavLM)
    from transformers import AutoModelForCTC
    model = AutoModelForCTC.from_pretrained(source)
else:
    model = load_ctc(source)
if run.startswith("base-x"):  # base-x22: the base read after its 22nd encoder layer (METHODOLOGY.md §4.35)
    del model.wav2vec2.encoder.layers[int(run[6:]):]
if kind == "b":
    first, last = map(int, spec.removesuffix("h").split("-"))
    print(name, "tensors taken from the base:", take_from_base(model, load_ctc(BASE).state_dict(), first, last, spec.endswith("h")), flush=True)
model = model.to("cuda").eval()
fired, hooked = None, 0
if kind == "a":
    k, first, last = map(int, spec.split("-"))
    fired, hooked = limit_attention(model.wav2vec2.encoder, k, first, last), last - first + 1
if kind == "r":  # the same number of keys per row as @a<k>-<first>-<last>, chosen at random (METHODOLOGY.md §4.63)
    k, first, last, draw = map(int, spec.split("-"))
    fired, hooked = random_attention(model.wav2vec2.encoder, k, first, last, draw), last - first + 1
if kind == "s":  # the same, each frame keeping itself (METHODOLOGY.md §4.72, mask a)
    k, first, last, draw = map(int, spec.split("-"))
    fired, hooked = random_attention(model.wav2vec2.encoder, k, first, last, draw, keep_self=True), last - first + 1
if kind == "n":  # only the keys near <= |t - s| <= far (METHODOLOGY.md §4.72, mask b)
    near, far_, first, last = map(int, spec.split("-"))
    fired, hooked = shifted_band(model.wav2vec2.encoder, near, far_, first, last), last - first + 1
trained = getattr(model.config, "attend", None)  # finetune.py --attend: never applied here unless asked for
if trained and (kind, spec) != ("a", trained):
    print(f"warning: {run} was trained with attention limited to {trained}; this reading is {name}", flush=True)
target_root = out / "logits" / name
if ckpt.startswith("hf:"):
    from huggingface_hub import hf_hub_download
    vocab = json.loads(Path(hf_hub_download(source, "vocab.json")).read_text(encoding="utf8"))
    # Other conventions, in the evaluations' symbols; a sound the recognizer lacks is read as its nearest one.
    if "HH" in vocab or "hh" in vocab:  # ARPAbet (HuPER, TIMIT's 61 phones)
        from saa_common import GBPHONE_ARPA
        vocab = {GBPHONE_ARPA.get(t.lower(), t.lower()): i for t, i in vocab.items()}
        nearest = {"ə": "ʌ", "ɒ": "ɑː", "ɔː": "ɑː", "ɾ": "dx"}
    else:  # TIMIT-style IPA
        vocab = {{"ʧ": "tʃ", "ʤ": "dʒ", "g": "ɡ"}.get(t, t): i for t, i in vocab.items()}
        nearest = {"ɔː": "ɑ", "a": "æ", "ʒ": "ʃ"} if "ɑ" in vocab and "æ" in vocab else {}
    vocab |= {u: vocab[v] for u, v in nearest.items() if u not in vocab and u.replace("ː", "") not in vocab and v in vocab}
    if source == "jimregan/wav2vec2-xls-r-300m-phoneme-timit":
        # Its vocabulary file names no symbol for two outputs. Output 25 is what it writes for the vowel of « bring »,
        # « six », « thick » (TIMIT's reduced [ɨ]): an /ɪ/, written here with a diacritic the evaluations drop.
        vocab["ɪ\u0308"] = 25
    target_root.mkdir(parents=True, exist_ok=True)
    (target_root / "vocab.json").write_text(json.dumps({"vocab": vocab, "blank": model.config.pad_token_id},
                                                       ensure_ascii=False), encoding="utf8")


def load(path):
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        g = math.gcd(sr, 16000)
        wav = resample_poly(wav, 16000 // g, sr // g).astype("float32")
    return ((wav - wav.mean()) / np.sqrt(wav.var() + 1e-7)).astype("float32")


paths = evaluation_paths(data, out)
if os.environ.get("CORPORA"):  # the two test corpora alone, e.g. CORPORA=saa,l2a
    wanted = os.environ["CORPORA"].split(",")  # a test corpus under <out>, or a folder of the data (live, ref)
    paths = [p for p in paths if (p.parent.parent.name if p.is_relative_to(out) else p.relative_to(data).parts[0]) in wanted]

# Outputs go straight into the run's packs, one file per corpus (logits_store.py): a recording already in its pack, or in a
# per-recording file of a run written before the packs, is skipped. A corpus's new outputs are added to its pack every GB and at
# the end, so that a stopped run keeps what it computed.
pending, held = {}, 0


def flush():
    global held
    for corpus in list(pending):
        add_to_pack(target_root, corpus, pending.pop(corpus))
    held = 0


done = 0
with torch.no_grad():
    for p in paths:
        target = output_path(data, target_root, p)
        corpus, key = split_key(target_root, target)
        if target.exists() or key in packed_keys(target_root, corpus):
            continue
        wav = load(p)
        if len(wav) < 1600:
            continue
        logits = model(torch.from_numpy(wav)[None].to("cuda")).logits[0].float().cpu()
        if fired is not None:  # each limited layer's hook, once per utterance
            assert len(fired) == hooked, f"attention window hooks fired {len(fired)} times, not {hooked}"
            fired.clear()
        pending.setdefault(corpus, {})[key] = logits
        held += logits.numel() * 4
        done += 1
        if held > 2 ** 30:
            flush()
flush()
print(name, "logits written:", done, "of", len(paths), flush=True)
