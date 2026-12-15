# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Test D (METHODOLOGY.md §4.16): learner errors made out of real British speech, without annotation.

Every experiment so far points at the labels: G2P citation forms teach a recognizer to write the dictionary phone
whatever was said. Here the audio is made to contradict the dictionary and the label says what the audio holds. Each
British training utterance is aligned with its G2P phones (f1-lpft, CTC spikes), then at some positions the sound is
replaced by a different phone spoken by the same speaker elsewhere (French learners' typical substitutions, FR_SUBS
of saa_scoring.py; /h/ is dropped), and the label becomes the phone that was put there. At other positions the sound
is replaced by the SAME phone from elsewhere (a neutral splice, label unchanged), so that a splice by itself tells the
recognizer nothing. A sound spans from 15 ms after the previous phone's CTC spike to 15 ms after its own: wav2vec2's
spikes fall at the end of the sound (the frication of /s/, /z/, /ʃ/ lies before its spike and starts right after the
previous one). The whole sound is replaced, at its natural length, cross-faded over 10 ms and scaled to the loudness
of the sound it replaces. (A first version replaced ±60 ms around the spike and left half of the old sound: the base
model heard the old phone at 88 % of the replaced positions.)

Writes asr/synth_labels.json and audio-synth-{train,val}.npz (finetune.py --replay-set synth: train from the British
training speakers, val from the validation speakers), and checks with the base model, which did not align them, how
often it hears the spliced phone: replaced positions (the new phone, the old one), neutral and untouched positions.

With a set named (clean_sets.py), the same edits on that set's utterances, into synth-<set> (its validation part too).

With « neutral » as a fourth argument, the control: as many splices at the same kinds of places, all of the same phone,
labels unchanged, into neutral-<set>. With « wide », substitutions that know nothing of French: any consonant by any
other consonant, any vowel by any other vowel, at a rate giving as many of them, into wide-<set> (§4.22); with
« wide25 », at 25 % of the positions (and as many neutral splices), so that a word hardly predicts its sounds (§4.24).

With « mute » (§4.52), the utterances and positions of synth-<set> (the same draws of the same generator, seed 0), except
that every second substitution (even index, counted over the set's own order, training part then validation part) is
not replaced by another sound but removed: its span is filled with the quietest stretch of equal length (lowest energy,
with FADE / 2 of surroundings on each side as a spliced piece has, outside the sound itself) of the same untouched
recording, cross-faded by splice(), and its label is deleted. A recording with no such stretch keeps the substitution
(counted). The dropped /h/ stay as they are. Into mute-<set>, with checks against synth-<set>.

Usage (run.sh): python synth_errors.py /data /out [set [neutral | wide | wide25 | mute]]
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

data, out = Path(sys.argv[1]), Path(sys.argv[2])
SUBS = {"θ": ["s", "t", "f"], "ð": ["z", "d", "v"], "h": [""], "ɹ": ["w"], "w": ["v"], "ŋ": ["n"], "z": ["s"],
        "v": ["f"], "ɪ": ["iː"], "iː": ["ɪ"]}
RATE = {"ɪ": 0.1, "iː": 0.15}  # frequent vowels: fewer, so that consonant errors dominate
P_SUB, P_NEUTRAL = 0.35, 0.15
EDGE, SHORTEST, LONGEST, FADE = 240, 640, 3200, 160  # samples: 15 ms after a spike, 40 ms, 200 ms, 10 ms
rng = random.Random(0)
vocab, blank = vocab_of(data, "base")
tok = {i: t for t, i in vocab.items()}
SET = sys.argv[3] if len(sys.argv) > 3 else ""
NEUTRAL = len(sys.argv) > 4 and sys.argv[4] == "neutral"
WIDE = len(sys.argv) > 4 and sys.argv[4].startswith("wide")
DOSE = int(sys.argv[4][4:] or 7) / 100 if WIDE else 0  # share of the positions replaced
MUTE = len(sys.argv) > 4 and sys.argv[4] == "mute"
NAME = f"{'neutral' if NEUTRAL else sys.argv[4] if WIDE else 'mute' if MUTE else 'synth'}-{SET}"
substitutions_seen = 0  # mute: running index of the substitutions over the set
mute_stats = defaultdict(list)  # mute: the checks printed at the end
labels = [l for l in json.loads((out / "asr" / (f"{SET}_labels.json" if SET else "labels.json")).read_text(encoding="utf8"))
          if l["split"] in ("asr", "asr-val", "fr-train", "fr-val")]
if WIDE:
    sounds = sorted({tok[i] for l in labels for i in l["ids"]} - {"ɾ", "ʔ"})
    vowel = {s for s in sounds if s[0] in "aeiouæɑɒɔəɛɜɪʊʌɐɚ"}
    consonant = {s for s in sounds if s not in vowel and len(s) == 1}
    SUBS = {s: sorted(g - {s}) for g in (vowel, consonant) for s in g}
    RATE = {}
    P_SUB, P_NEUTRAL = DOSE, DOSE  # 7 %: about as many substitutions and neutral splices as the French-typical set
# Neutral splices also of the sounds that replace others (third review: a splice of /s/ or /t/ always announced an
# error), so that neither a splice nor its sound says whether the dictionary is contradicted.
SPLICED = set(SUBS) | {q for qs in SUBS.values() for q in qs if q}
if SET and not WIDE:
    P_NEUTRAL = 0.10
aligner = load_ctc(out / "asr" / "runs" / "f1-lpft" / "ckpt-best").to("cuda").eval()


def audio_of(split):
    z = np.load(out / "asr" / (f"audio-{SET}-{split[3:]}.npz" if SET else f"audio-{split}.npz"), allow_pickle=False)
    return z["audio"], z["offsets"]


def speaker(uid):
    """VCTK ids are p225_006 (speaker first), OpenSLR 83's sof_00295_00028110272 (speaker in two parts)."""
    return uid.split("_")[0] if re.match(r"p\d+_", uid) else "_".join(uid.split("_")[:2])


def logp(model, wav):
    with torch.no_grad():
        return model(torch.from_numpy(wav[None].copy()).to("cuda")).logits[0].log_softmax(-1).double().cpu().numpy()


def spikes(wav, ids):
    """Sample position of each label's CTC spike (the frame where its posterior is highest), None if unaligned."""
    lp = logp(aligner, wav)
    frames = viterbi(lp, ids, blank)
    return [None if not f else int(f[int(np.argmax(lp[f, t]))]) * 320 + 200 for t, f in zip(ids, frames)]


def segment(pos, k, n):
    """Samples [start, end) of sound k, None when its neighbours or its length make the cut unreliable."""
    if pos[k] is None:
        return None
    before = next((p for p in reversed(pos[:k]) if p is not None), None)
    after = next((p for p in pos[k + 1:] if p is not None), None)
    start, end = (before + EDGE if before is not None else pos[k] - 1600), pos[k] + EDGE
    if start < FADE or end + FADE > n or (after is not None and after - pos[k] < 2 * EDGE):
        return None
    return (start, end) if SHORTEST <= end - start <= LONGEST else None


fade_in = 0.5 - 0.5 * np.cos(np.pi * np.arange(FADE) / FADE)


def splice(wav, start, end, piece=None):
    """The sound [start, end) replaced by `piece` (a source sound with FADE / 2 of its surroundings on each side) or
    removed, each join cross-faded over FADE samples."""
    left, right = wav[:start + FADE // 2], wav[end - FADE // 2:]
    r = fade_in
    if piece is None:
        return np.concatenate([left[:-FADE], left[-FADE:] * (1 - r) + right[:FADE] * r, right[FADE:]])
    return np.concatenate([left[:-FADE], left[-FADE:] * (1 - r) + piece[:FADE] * r, piece[FADE:-FADE],
                           piece[-FADE:] * (1 - r) + right[:FADE] * r, right[FADE:]])


def quietest(wav, start, end):
    """The lowest-energy stretch of wav as long as the piece that would replace [start, end) (FADE / 2 of surroundings
    on each side), outside that piece's own place; None when the recording has no such stretch."""
    n, cs = end - start + FADE, np.concatenate([[0.0], np.cumsum(wav.astype(np.float64) ** 2)])
    energy = cs[n:] - cs[:-n]  # energy[i]: samples [i, i + n)
    i = np.arange(len(energy))
    energy[(i + n > start - FADE // 2) & (i < end + FADE // 2)] = np.inf
    if not len(energy) or not np.isfinite(energy.min()):
        return None
    a = int(energy.argmin())
    return wav[a:a + n].copy()


def build(split, rows_wanted=None):
    global substitutions_seen
    audio, offsets = audio_of(split)
    rows = [(i, l) for i, l in enumerate([l for l in labels if l["split"] == split]) if l["ids"]]
    if rows_wanted:
        rows = rng.sample(rows, rows_wanted)
    place = {l["id"]: i for i, l in rows}

    def wav_of(uid):
        return audio[offsets[place[uid]]:offsets[place[uid] + 1]].astype(np.float32)
    pos = {}
    bank = defaultdict(list)  # (speaker, phone) -> [(utterance, start, end)]
    for _, l in rows:
        w = wav_of(l["id"])
        p = spikes(w, l["ids"]); pos[l["id"]] = p
        spk = speaker(l["id"])
        for k, t in enumerate(l["ids"]):
            seg = segment(p, k, len(w))
            if seg:
                bank[spk, tok[t]].append((l["id"], *seg))
    results, counts = [], Counter()
    for _, l in rows:
        uid, ids, wav = l["id"], list(l["ids"]), wav_of(l["id"])
        spk = speaker(uid)
        edits, kinds, removed, filled = [], ["untouched"] * len(ids), {}, []
        for k, t in enumerate(ids):
            p = tok[t]
            seg = segment(pos[uid], k, len(wav))
            if not seg or (k and kinds[k - 1] != "untouched"):  # two joins never touch
                continue
            r = rng.random()
            sub = P_SUB * RATE.get(p, 1.0) if p in SUBS else 0.0
            if r < sub:
                q = p if NEUTRAL else rng.choice(SUBS[p])
            elif r < sub + P_NEUTRAL and p in (SPLICED if SET else SUBS):
                q = p
            else:
                continue
            if q == "":
                edits.append((*seg, None)); kinds[k] = "dropped"; ids[k] = None
                counts["dropped /h/"] += 1
                continue
            sources = [x for x in bank[spk, q] if not (x[0] == uid and x[1] == seg[0])]
            if not sources:
                continue
            src, a, b = rng.choice(sources)
            o = offsets[place[src]]
            piece = audio[o + a - FADE // 2:o + b + FADE // 2].astype(np.float32)
            old = wav[seg[0]:seg[1]]
            piece *= np.clip(np.sqrt((old ** 2).mean() / ((piece ** 2).mean() + 1e-9)), 0.5, 2.0)
            if MUTE and q != p:  # after the draws of synth-<set>, so that every later draw stays the same
                substitutions_seen += 1
                if substitutions_seen % 2 == 1:  # index substitutions_seen - 1 is even
                    filler = quietest(wav, *seg)
                    if filler is None:
                        counts["removal impossible, kept as a substitution"] += 1
                    else:
                        edits.append((*seg, filler)); filled.append(edits[-1])
                        kinds[k] = "removed"; removed[k] = vocab[q]; ids[k] = None
                        counts["removed"] += 1
                        mute_stats["old rms"].append(float(np.sqrt((old ** 2).mean())))
                        mute_stats["filler rms"].append(float(np.sqrt((filler[FADE // 2:-FADE // 2] ** 2).mean())))
                        continue
            edits.append((*seg, piece))
            kinds[k] = "neutral" if q == p else "replaced"
            if q != p:
                ids[k] = vocab[q]; counts[f"{p} → {q}"] += 1
            else:
                counts["neutral"] += 1
        # Later positions first, so that a change of length does not move the positions still to edit.
        before = len(wav)
        for start, end, piece in sorted(edits, key=lambda e: -e[0]):
            n = len(wav)
            wav = splice(wav, start, end, piece)
            if any(piece is e[2] for e in filled):
                mute_stats["length change at removals"].append(len(wav) - n)
        if MUTE:
            mute_stats["original samples"].append(before); mute_stats["edited samples"].append(len(wav))
            mute_stats["uid"].append(uid); mute_stats["removals per utterance"].append(len(removed))
            # The labels synth-<set> gives this utterance: the removed sounds as the substitutions they were.
            mute_stats["synth ids"].append([removed.get(k, i) for k, i in enumerate(ids) if i is not None or k in removed])
        keep = [(i, kd, l["ids"][k]) for k, (i, kd) in enumerate(zip(ids, kinds)) if i is not None]
        wav = ((wav - wav.mean()) / np.sqrt(wav.var() + 1e-7)).astype(np.float16 if SET else np.float32)
        results.append((uid, [i for i, _, _ in keep], [kd for _, kd, _ in keep], [o for _, _, o in keep], wav))
    print(split, "utterances", len(results), "| edits", dict(counts.most_common()), flush=True)
    return results


if SET:
    rows = build("fr-train")
    offsets = np.cumsum([0] + [len(r[4]) for r in rows])
    np.savez(out / "asr" / f"audio-{NAME}-train.npz", keys=np.array([f"synth_{r[0]}" for r in rows]),
             audio=np.concatenate([r[4] for r in rows]), offsets=offsets)
    vrows = build("fr-val")
    np.savez(out / "asr" / f"audio-{NAME}-val.npz", keys=np.array([f"synth_{r[0]}" for r in vrows]), audio=np.concatenate([r[4] for r in vrows]),
             offsets=np.cumsum([0] + [len(r[4]) for r in vrows]))
    (out / "asr" / f"{NAME}_labels.json").write_text(json.dumps(
        [{"corpus": "synth", "id": f"synth_{r[0]}", "ids": r[1], "split": s} for s, part in (("fr-train", rows), ("fr-val", vrows)) for r in part]),
        encoding="utf8")
    if MUTE:  # the set's checks, against synth-<set> as written by its own option
        m = mute_stats
        synth = {l["id"]: l["ids"] for l in json.loads((out / "asr" / f"synth-{SET}_labels.json").read_text(encoding="utf8"))}
        mine = {f"synth_{r[0]}": r[1] for r in rows + vrows}
        same = sum(synth.get(f"synth_{u}") == s for u, s in zip(m["uid"], m["synth ids"]))
        shorter = sum(len(synth.get(f"synth_{u}", [])) - len(mine[f"synth_{u}"]) == r for u, r in zip(m["uid"], m["removals per utterance"]))
        old, fill = np.array(m["old rms"]), np.array(m["filler rms"])
        synth_samples = sum(int(np.load(out / "asr" / f"audio-synth-{SET}-{p}.npz")["offsets"][-1]) for p in ("train", "val"))
        print("mute checks | utterances", len(m["uid"]), "(synth-" + SET, len(synth), ") | removals", int(sum(m["removals per utterance"])),
              "| labels as synth-" + SET + " once the removals are put back:", same, "of", len(m["uid"]),
              "| label sequences shorter than synth-" + SET + " by their removals:", shorter, "of", len(m["uid"]), flush=True)
        print("mute checks | filled span rms / original span rms: mean", round(float(fill.mean()), 4), "/", round(float(old.mean()), 4),
              "| median ratio", round(float(np.median(fill / old)), 4), "| filled quieter in", round(float((fill < old).mean()), 4),
              "| length change at removals (samples): total", int(sum(m["length change at removals"])), "over", len(m["length change at removals"]),
              "| hours: original", round(sum(m["original samples"]) / 16000 / 3600, 4), "mute", round(sum(m["edited samples"]) / 16000 / 3600, 4),
              "synth", round(synth_samples / 16000 / 3600, 4), flush=True)
    sys.exit()
train, val = build("asr"), build("asr-val", 300)
labels_out = []
for split, rows in (("train", train), ("val", val)):
    offsets = np.cumsum([0] + [len(r[4]) for r in rows])
    np.savez(out / "asr" / f"audio-synth-{split}.npz", keys=np.array([f"synth_{r[0]}" for r in rows]),
             audio=np.concatenate([r[4] for r in rows]), offsets=offsets)
    labels_out += [{"corpus": "synth", "id": f"synth_{r[0]}", "ids": r[1], "kinds": r[2], "original": r[3], "split": f"fr-{split}"}
                   for r in rows]
(out / "asr" / "synth_labels.json").write_text(json.dumps(labels_out), encoding="utf8")

# Is the substitution audible to a recognizer that did not align it? Greedy phone at each label's spike.
del aligner; torch.cuda.empty_cache()
judge = load_ctc("facebook/wav2vec2-xlsr-53-espeak-cv-ft").to("cuda").eval()
heard = defaultdict(Counter)
non_blank = [j for j in range(len(vocab) + 1) if j != blank and j in tok]
for uid, ids, kinds, original, wav in val:
    lp = logp(judge, wav)
    for t, kd, o, f in zip(ids, kinds, original, viterbi(lp, ids, blank)):
        if not f:
            continue
        k = f[int(np.argmax(lp[f, t]))]
        views = {"whole sentence": int(lp[k].argmax())}
        c = k * 320 + 200
        if kd in ("replaced", "neutral") and c - 3200 >= 0 and c + 3200 <= len(wav):
            near = logp(judge, wav[c - 3200:c + 3200]); near = near[len(near) // 2 - 2:len(near) // 2 + 3]
            views["0.4 s around it, best phone"] = non_blank[int(near[:, non_blank].max(0).argmax())]
        for view, g in views.items():
            heard[view, kd]["the label" if g == t else "the original phone" if g == o else "blank" if g == blank else "another phone"] += 1
for (view, kd), c in heard.items():
    n = sum(c.values())
    print(f"base model, {view}, {kd} positions (n={n}):", {k: f"{100 * v / n:.1f} %" for k, v in c.most_common()}, flush=True)
