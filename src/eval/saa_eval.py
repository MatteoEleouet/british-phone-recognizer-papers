# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED (2026-12-14, supervised run, 10 s: CPU 50 % on average, the strings' segmentation; eval-r12.json reproduced exactly).
"""Recognition fidelity and over-normalisation against human IPA transcriptions (METHODOLOGY.md §6.1, §6.2b), on the
Speech Accent Archive speakers prepared by saa_prepare.py and the recognizers' outputs from logits.py.

For each recognizer and speaker group:
- PER and PFER of the recognizer's greedy output against the human transcription (PanPhon segmentation of both, the
  same broad normalisation: diacritics other than length dropped, a few equivalent symbols merged; PFER is PanPhon's
  weighted feature edit distance divided by the number of human segments).
- Over-normalisation rate (French L1 groups): the canonical British reading of the paragraph (the app's lexicon, first
  British form of each word) is aligned with the human transcription; at each canonical position where the human heard
  something else (a learner deviation), the recognizer's aligned output is checked: « canonical » if it gives the
  canonical phone anyway (over-normalisation), « faithful » if it gives what the human heard.
Speaker-level bootstrap of each difference with the first recognizer.

On the GPU: the greedy decoding, the edit distances (gpu_score.edit_distances), PanPhon's weighted feature edit distance (the
same recursion and costs as panphon.distance.Distance.weighted_feature_edit_distance, one table row for every pair at once), the
alignments (gpu_bootstrap.align_many: the same tables, so the same alignments as before) and every draw's means. The draws are the
same numpy draws as before (seed 0, the same calls in the same order), as counts.

Usage (run.sh): python saa_eval.py /data /out base <run> … [gbphone]
Writes <out>/saa/eval.json.
"""
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import panphon
import panphon.distance
import torch

from gpu_bootstrap import align_many
from gpu_score import DEV, edit_distances, raw_logits
from logits_store import has_logits

data, out, models = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
speakers = json.loads((out / "saa" / "speakers.json").read_text(encoding="utf8"))
PARAGRAPH = ("Please call Stella. Ask her to bring these things with her from the store: Six spoons of fresh snow peas, "
             "five thick slabs of blue cheese, and maybe a snack for her brother Bob. We also need a small plastic snake "
             "and a big toy frog for the kids. She can scoop these things into three red bags, and we will go meet her "
             "Wednesday at the train station.")
ft = panphon.FeatureTable()
dist = panphon.distance.Distance()
MODIFIERS = set("ʰʲʷˠˤ˺˞ˀ̚ʼ")
EQUIV = {"g": "ɡ", "ʧ": "tʃ", "ʤ": "dʒ", "r": "ɹ", "ɫ": "l", "ʦ": "ts", "ɝ": "ɜ", "ɚ": "ə", "æ": "a"}
# Convention-neutral comparison (2026-12-12, after an external review): the canonical reading (espeak-ng en-gb) marks
# length and writes TRAP as /a/; the Archive's judges write no length and TRAP as /æ/. England natives deviated from the
# canonical reading 59.6 times per paragraph, mostly by those conventions; length is ignored and /a/ = /æ/ on both
# sides, and learner deviations are only counted where England natives agree with the canonical phone.
NATIVE_AGREEMENT = 0.7
# French learners' consonant errors whose symbols no convention changes: the over-normalisation measure free of doubt.
CONTRASTS = {"θ", "ð", "h", "ɹ", "z", "v", "ŋ", "w"}


def broad(ipa):
    """Broad IPA: no diacritics except length, a few equivalent symbols merged."""
    s = unicodedata.normalize("NFD", ipa)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn" and c not in MODIFIERS)
    for a, b in EQUIV.items():
        s = s.replace(a, b)
    s = s.replace("ː", "")
    return unicodedata.normalize("NFC", s.replace(" ", "").replace(".", ""))


def segs(ipa):
    return ft.ipa_segs(broad(ipa))


_ids = {}


def as_ids(s):
    """Segments as integers (the same symbol, the same integer), for the GPU edit distances."""
    return [_ids.setdefault(x, len(_ids)) for x in s]


@torch.no_grad()
def weighted_feature_edit_distances(sources, targets):
    """panphon's Distance().weighted_feature_edit_distance(sources[k], targets[k]) for every k, on the GPU: deleting or inserting a
    segment costs the sum of the feature weights, substituting one the weighted sum of their features' differences; the table of
    every pair is filled one row at a time (the left neighbour unrolled by a running minimum, as gpu_score.edit_distances)."""
    w = torch.tensor(np.asarray(dist.fm.weights, dtype=np.float64), device=DEV)
    c = sum(dist.fm.weights)  # panphon's deletion and insertion cost
    K, F = len(sources), len(w)
    vec = lambda s: [v[:F] for v in dist.fm.word_to_vector_list(s, numeric=True)]  # panphon zips the weights with the features
    S, T = [vec(s) for s in sources], [vec(t) for t in targets]
    n, m = max(1, max(len(s) for s in S)), max(1, max(len(t) for t in T))
    A = torch.zeros((K, n, F), dtype=torch.float64, device=DEV)
    B = torch.zeros((K, m, F), dtype=torch.float64, device=DEV)
    for k, (s, t) in enumerate(zip(S, T)):
        if s:
            A[k, :len(s)] = torch.tensor(s, dtype=torch.float64, device=DEV)
        if t:
            B[k, :len(t)] = torch.tensor(t, dtype=torch.float64, device=DEV)
    la = torch.tensor([len(s) for s in S], device=DEV)
    lb = torch.tensor([len(t) for t in T], device=DEV)
    first = [0.0]
    for _ in range(m):
        first.append(first[-1] + c)  # d[0, j], summed as panphon sums it
    row = torch.tensor(first, dtype=torch.float64, device=DEV)[None].expand(K, -1).clone()
    j = torch.arange(m + 1, device=DEV, dtype=torch.float64) * c
    result = torch.where(la == 0, row.gather(1, lb[:, None])[:, 0], torch.zeros(K, dtype=torch.float64, device=DEV))
    left = 0.0
    for i in range(1, n + 1):
        left += c  # d[i, 0]
        sub = ((A[:, i - 1, None, :] - B).abs() * w).sum(-1)  # K x m
        t = torch.minimum(row[:, 1:] + c, row[:, :-1] + sub)
        t = torch.cat([torch.full((K, 1), left, dtype=torch.float64, device=DEV), t], 1)
        row = torch.cummin(t - j, 1).values + j
        result = torch.where(la == i, row.gather(1, lb[:, None])[:, 0], result)
    return result.cpu().numpy()


# The canonical British reading of the paragraph, from the app's lexicon (first British form of each word).
lexicon = json.loads((data / "lexicon" / "lexicon-en.json").read_text(encoding="utf8"))
words = [w.strip(".,:;").lower() for w in PARAGRAPH.split()]
canonical = segs("".join(lexicon["uk"][w].replace(" ", "") for w in words))


def vocab_of(model):
    external = out / "logits" / model / "vocab.json"
    if external.exists():  # an external recognizer (logits.py hf:<id>)
        j = json.loads(external.read_text(encoding="utf8"))
        return {i: ("" if t.startswith("<") or t in ("|", "[PAD]", "[UNK]") else t) for t, i in j["vocab"].items()}, j["blank"]
    if model == "gbphone":
        arpa = {"aa": "ɑː", "ae": "a", "ah": "ʌ", "ao": "ɔː", "aw": "aʊ", "ax": "ə", "ay": "aɪ", "ch": "tʃ", "dh": "ð",
                "ea": "eə", "eh": "ɛ", "er": "ɜː", "ey": "eɪ", "g": "ɡ", "hh": "h", "ia": "ɪə", "ih": "ɪ", "iy": "iː",
                "jh": "dʒ", "ng": "ŋ", "oh": "ɒ", "ow": "əʊ", "oy": "ɔɪ", "r": "ɹ", "sh": "ʃ", "th": "θ", "ua": "ʊə",
                "uh": "ʊ", "uw": "uː", "y": "j", "zh": "ʒ"}
        v = json.loads((data / "gbphone" / "GBPhone" / "vocab.json").read_text())
        return {i: ("" if t in ("[PAD]", "[UNK]", "sil") else arpa.get(t, t)) for t, i in v.items()}, v["[PAD]"]
    v = json.loads((data / "hub-qnighy" / "vocab.json").read_text(encoding="utf8"))
    return {i: ("" if t.startswith("<") or t == "|" else t) for t, i in v.items()}, v["<pad>"]


@torch.no_grad()
def recognized(model, sid, names, blank):
    """The greedy CTC output: the argmax of every frame, repeats merged, blanks dropped, as text."""
    best = torch.as_tensor(np.asarray(raw_logits(out / "logits" / model / "saa" / f"{sid}.bin")), device=DEV).argmax(-1)
    keep = (best != blank) & torch.cat([torch.ones(1, dtype=torch.bool, device=DEV), best[1:] != best[:-1]])
    return "".join(names.get(i, "") for i in best[keep].cpu().tolist())


# Canonical positions where at least NATIVE_AGREEMENT of the England natives were transcribed as the canonical phone.
england = [sid for sid, s in speakers.items() if "england" in s["groups"]]
agree = np.zeros(len(canonical))
hs = [segs(speakers[sid]["transcript"]) for sid in england]
for h, c2h in zip(hs, align_many(canonical, hs) if hs else []):
    agree += np.array([1.0 if j is not None and h[j] == canonical[i] else 0.0 for i, j in enumerate(c2h)])
agree /= max(1, len(england))
reliable = {i for i in range(len(canonical)) if agree[i] >= NATIVE_AGREEMENT}
contrast = {i for i in reliable if canonical[i] in CONTRASTS}
print("canonical positions:", len(canonical), "| natives agree (>= %.0f %%):" % (100 * NATIVE_AGREEMENT), len(reliable),
      "| of which French consonant contrasts:", len(contrast), flush=True)

# Every (recognizer, speaker) pair with outputs: the human and recognized segments, then every distance and alignment at once.
pairs = []
for model in models:
    names, blank = vocab_of(model)
    for sid, s in speakers.items():
        if has_logits(out / "logits" / model / "saa" / f"{sid}.bin"):
            pairs.append((model, sid, segs(s["transcript"]), segs(recognized(model, sid, names, blank))))
per_e = edit_distances([as_ids(h) for _, _, h, _ in pairs], [as_ids(r) for _, _, _, r in pairs]) if pairs else []
pfer_d = weighted_feature_edit_distances(["".join(h) for _, _, h, _ in pairs], ["".join(r) for _, _, _, r in pairs]) if pairs else []
fr = [k for k, (_, sid, _, _) in enumerate(pairs) if "french" in speakers[sid]["groups"]]
c2hs = dict(zip(fr, align_many(canonical, [pairs[k][2] for k in fr]))) if fr else {}
c2rs = dict(zip(fr, align_many(canonical, [pairs[k][3] for k in fr]))) if fr else {}
results = {model: {} for model in models}
for k, (model, sid, h, r) in enumerate(pairs):
    s = speakers[sid]
    row = {"per": int(per_e[k]) / max(1, len(h)), "pfer": float(pfer_d[k]) / max(1, len(h)), "groups": s["groups"]}
    if "french" in s["groups"]:
        c2h, c2r = c2hs[k], c2rs[k]
        for tag, keep in (("", None), ("_reliable", reliable), ("_contrast", contrast)):
            dev = [i for i, j in enumerate(c2h) if (j is None or h[j] != canonical[i]) and (keep is None or i in keep)]
            row["deviations" + tag] = len(dev)
            row["canonical" + tag] = sum(1 for i in dev if c2r[i] is not None and r[c2r[i]] == canonical[i])
            row["faithful" + tag] = sum(1 for i in dev if c2h[i] is not None and c2r[i] is not None and r[c2r[i]] == h[c2h[i]])
    results[model][sid] = row

rng = np.random.default_rng(0)
report = {}
ref = models[0]
for group in ("england", "uk", "france", "french"):
    ids = sorted(sid for sid in results[ref] if group in results[ref][sid]["groups"] and all(sid in results[m] for m in models))
    if not ids:
        continue
    report[group] = {"speakers": len(ids)}
    at = {sid: k for k, sid in enumerate(ids)}
    gpu = lambda m, key: torch.tensor([float(results[m][sid][key]) for sid in ids], dtype=torch.float64, device=DEV)
    for model in models:
        rows = [results[model][sid] for sid in ids]
        entry = {"per": round(float(gpu(model, "per").mean()), 4), "pfer": round(float(gpu(model, "pfer").mean()), 4)}
        if group in ("france", "french"):
            for tag in ("", "_reliable", "_contrast"):
                dev = sum(x["deviations" + tag] for x in rows)
                entry["overnorm" + tag] = round(sum(x["canonical" + tag] for x in rows) / max(1, dev), 4)
                entry["faithful" + tag] = round(sum(x["faithful" + tag] for x in rows) / max(1, dev), 4)
                entry["deviations" + tag] = dev
        if model != ref:
            for key in ("per", "pfer") + (("overnorm_reliable", "overnorm_contrast") if group in ("france", "french") else ()):
                picks = [rng.choice(ids, len(ids)) for _ in range(2000)]  # the same draws as the former loop, in its order
                counts = torch.tensor(np.array([np.bincount([at[p] for p in pick], minlength=len(ids)) for pick in picks]),
                                      dtype=torch.float64, device=DEV)
                if key.startswith("overnorm"):
                    tag = key[len("overnorm"):]
                    f = lambda m: (counts @ gpu(m, "canonical" + tag)) / (counts @ gpu(m, "deviations" + tag)).clamp(min=1)
                else:
                    f = lambda m: (counts @ gpu(m, key)) / len(ids)
                diffs = torch.sort(f(model) - f(ref)).values.cpu().numpy()
                entry[f"{key}_diff_5_50_95"] = [round(float(diffs[int(q * 1999)]), 4) for q in (0.05, 0.5, 0.95)]
        report[group][model] = entry
        print(group, model, entry, flush=True)
(out / "saa" / "eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf8")
