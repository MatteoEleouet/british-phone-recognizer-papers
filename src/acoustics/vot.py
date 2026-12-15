# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED (2026-12-14, supervised run: CPU 86 % on average, under one core; vot.json reproduced exactly, every value but
# r11-lpft-l2a-only's row, whose Archive outputs are no longer on disk).
"""Test G (METHODOLOGY.md §4.19): aspiration measured in the signal instead of by a recognizer. Every recognizer of the
bench is at chance or below on the Speech Accent Archive's aspiration labels (saa_aspiration.py): English G2P writes
one /p t k/ for aspirated and unaspirated stops. Aspiration is a duration, though: the voice onset time (VOT), from
the stop's release burst to the start of vocal-fold vibration.

For each stop scored by saa_aspiration.py (stressed word-initial /p t k/ of please, call, peas, plastic, toy, kids,
train; heard by the judges as the right consonant), the base model's CTC alignment gives the stop's place; the burst
is the sharpest rise of 2-8 kHz energy there, and voicing starts where the low-passed signal becomes periodic
(normalised autocorrelation ≥ 0.5 at 60-350 Hz over 25 ms) for 10 ms in a row. Score: VOT in milliseconds; also VOT
divided by the stop-to-next-phone interval (speech rate). AUC against the judges' aspiration within groups (England
natives, French learners), their weighted mean with a speaker bootstrap stratified by group (as saa_aspiration.py), and
per word. Physical check, free of the judges' aspiration marks: VOT of natives against French learners.

With recognizers named on the command line, also how each one's aspiration score (log posterior of the aspirated
token minus the plain one, saa_aspiration.py) follows the measured VOT: Spearman correlation and, for a 35 ms VOT
(between the English aspirated and unaspirated ranges), AUC.

On the GPU: the base model's outputs in the validation, the CTC alignments (gpu_score.frame_tokens, saa_common.viterbi's) and
spikes, the filters and envelopes (stops.py), the recognizers' scores, every AUC and bootstrap draw (gpu_bootstrap.stratified_many,
auc_many), the medians and the rank correlations. The draws are the same numpy draws as before (seed 0, the same order), as counts.

Usage (run.sh): python vot.py /data /out [recognizer …]   Writes <out>/saa/vot.json, after the validation printed
first.
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from gpu_bootstrap import align_many, auc_many, stratified_many
from gpu_score import DEV, blank_first, frame_tokens, log_post, raw_logits, spikes
from saa_common import PARAGRAPH, paragraph_reading, recognizer_vocab, segs, spell, vocab_of
from stops import SR, Signal

data, out = Path(sys.argv[1]), Path(sys.argv[2])
TARGETS = {"please", "call", "peas", "plastic", "toy", "kids", "train"}
STOPS = {"p", "t", "k"}
vocab, blank = vocab_of(data, "base")
speakers = json.loads((out / "saa" / "speakers.json").read_text(encoding="utf8"))
units, unit_word, canon, seg_unit = paragraph_reading(data)
words = [w.strip(".,:;").lower() for w in PARAGRAPH.split()]
targets = [i for i in range(len(canon)) if canon[i] in STOPS and words[unit_word[seg_unit[i]]] in TARGETS
           and (i == 0 or unit_word[seg_unit[i - 1]] != unit_word[seg_unit[i]])]
groups = {g: sorted(s for s, v in speakers.items() if g in v["groups"]) for g in ("england", "french")}
label = {}
for g, ids in groups.items():
    hks = [segs(speakers[sid]["transcript"], keep="ʰ") for sid in ids]
    hs = [[x.replace("ʰ", "") for x in hk] for hk in hks]
    for sid, hk, h, c2h in zip(ids, hks, hs, align_many(canon, hs)):
        for i in targets:
            j = c2h[i]
            if j is not None and h[j] == canon[i]:
                label[sid, i] = int("ʰ" in hk[j])


def spikes_of(lp, flat):
    """The sample of every token's CTC spike (gpu_score.spikes) of raw log posteriors (cuda) under the base vocabulary."""
    lp, new = blank_first(lp, blank)
    return spikes([lp], [[int(new[t]) for t in flat]])[0]


def auc(a, b):
    """saa_common.auc on the GPU (ties half, NaN left out)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(auc_many(np.r_[a, b], np.r_[np.ones(len(a), bool), np.zeros(len(b), bool)])[0])


def median(v, q=0.5):
    """np.nanmedian / np.nanpercentile (linear interpolation) on the GPU; NaN for no value."""
    v = torch.as_tensor(np.asarray(v, dtype=np.float64), device=DEV)
    return float(torch.nanquantile(v, q)) if len(v) else float("nan")


@torch.no_grad()
def validate():
    """The measurement against a known contrast of native English, not the judges: utterance-initial /p t k/ before a
    vowel (aspirated) against utterance-initial /sp st sk/ before a vowel (unaspirated), British training natives."""
    from layer_probe import load_ctc
    tok = {i: t for t, i in vocab.items()}
    vowel = lambda i: tok[i][0] in "aeiouæɑɒɔəɛɜɪʊʌɐ"
    rows_ = [l for l in json.loads((out / "asr" / "labels.json").read_text(encoding="utf8")) if l["split"] == "asr"]
    z = np.load(out / "asr" / "audio-asr.npz", allow_pickle=False)
    audio, offsets = z["audio"], z["offsets"]
    pick = {"initial": [], "after s": []}
    for n, l in enumerate(rows_):
        ids = l["ids"]
        if len(ids) > 3 and tok[ids[0]] in STOPS and vowel(ids[1]):
            pick["initial"].append((n, ids, 0))
        elif len(ids) > 4 and tok[ids[0]] == "s" and tok[ids[1]] in STOPS and vowel(ids[2]):
            pick["after s"].append((n, ids, 1))
    model = load_ctc("facebook/wav2vec2-xlsr-53-espeak-cv-ft").to(DEV).eval()
    res = {}
    for kind, items in pick.items():
        v = []
        for n, ids, k in items:
            x = torch.as_tensor(audio[offsets[n]:offsets[n + 1]], device=DEV).double()
            lp = model(x[:48000].float()[None]).logits[0].log_softmax(-1).double()
            part = ids[:max(6, int(len(ids) * 48000 / max(len(x), 1)))] if len(x) > 48000 else ids
            sp = spikes_of(lp, part)
            if sp[k] is None:
                continue
            prev = next((p for p in reversed(sp[:k]) if p is not None), None)
            r = Signal(x / (x.abs().max() + 1e-9)).onset(max(sp[k] - 1600, prev + 240 if prev is not None else 0), sp[k] + 640)
            if r:
                v.append((r[1] - r[0]) / 16)
        res[kind] = v
        print(f"validation, {kind} stops (n={len(v)}): median VOT {median(v):.0f} ms, quartiles {[median(v, 0.25), median(v, 0.75)]}", flush=True)
    print("validation AUC, aspirated against unaspirated context:", round(auc(res["initial"], res["after s"]), 3), flush=True)


validate()
rows = []  # (group, speaker, target position, aspirated per judges, VOT ms, VOT share of the interval)
toks = [spell(u, vocab) for u in units]
flat = [t for ts in toks for t in ts]
first = np.cumsum([0] + [len(ts) for ts in toks[:-1]])
for g, ids in groups.items():
    for sid in ids:
        x, sr = sf.read(out / "saa" / "wav" / f"{sid}.wav", dtype="float64")
        assert sr == SR
        x = torch.as_tensor(x, device=DEV)
        x = x if x.ndim == 1 else x.mean(1)
        signal = Signal(x / (x.abs().max() + 1e-9))
        spikes_ = spikes_of(log_post(raw_logits(out / "logits" / "base" / "saa" / f"{sid}.bin")), flat)
        for i in targets:
            if (sid, i) not in label:
                continue
            k = int(first[seg_unit[i]])
            own, nxt = spikes_[k], next((p for p in spikes_[k + 1:] if p is not None), None)
            prev = next((p for p in reversed(spikes_[:k]) if p is not None), None)
            if own is None or nxt is None:
                rows.append((g, sid, i, label[sid, i], np.nan, np.nan)); continue
            start = max(own - 1600, (prev + 240) if prev is not None else 0)
            r = signal.onset(start, own + 640)  # the spike falls at the end of the stop (synth_errors.py)
            if r is None:
                rows.append((g, sid, i, label[sid, i], np.nan, np.nan)); continue
            ms = (r[1] - r[0]) / 16
            rows.append((g, sid, i, label[sid, i], ms, ms / max(1.0, (nxt - own) / 16)))
grp = np.array([r[0] for r in rows]); spk = np.array([r[1] for r in rows]); pos = np.array([r[2] for r in rows])
asp = np.array([r[3] for r in rows]) == 1
report = {"stops": len(rows), "measured": int(np.sum(~np.isnan([r[4] for r in rows]))), "scores": {}}
rng = np.random.default_rng(0)
everyone = sorted(set(spk))
spk_idx = np.searchsorted(everyone, spk)
for name, col in (("vot_ms", 4), ("vot_relative", 5)):
    v = np.array([r[col] for r in rows], dtype=float)

    def within(mask):
        return auc(v[mask & asp], v[mask & ~asp])

    point = float(stratified_many(v, asp, grp)[0])  # within each group, weighted by its scored pairs
    counts = np.zeros((2000, len(everyone)))
    for d in range(2000):  # the speakers of each group resampled, as the former loop drew them
        for g in groups:
            for s in rng.choice(groups[g], len(groups[g])):
                counts[d, everyone.index(s)] += 1 if s in everyone else 0
    boot = stratified_many(v, asp, grp, [(counts, spk_idx)])
    e = {"auc_within_groups": round(point, 4), "ci_2.5_97.5": [round(median(boot, q), 4) for q in (0.025, 0.975)],
         "auc_england": round(within(grp == "england"), 4), "auc_french": round(within(grp == "french"), 4),
         "by_word": {}, "median": {}}
    for i in targets:
        w = words[unit_word[seg_unit[i]]]; m = pos == i
        e["by_word"][w] = {"auc": round(within(m), 3), "aspirated": int(asp[m].sum()), "not": int((~asp[m]).sum())}
    for g in groups:
        for a, tag in ((asp, "aspirated"), (~asp, "not aspirated"), (np.ones(len(asp), bool), "all")):
            e["median"][f"{g}, {tag}"] = round(median(v[(grp == g) & a]), 2)
    nat, fre = v[(grp == "england")], v[(grp == "french")]
    e["natives_longer_than_french_auc"] = round(auc(nat, fre), 4)
    report["scores"][name] = e
    print(name, json.dumps(e, ensure_ascii=False), flush=True)
v = np.array([r[4] for r in rows], dtype=float)


def spearman(a, b):
    """scipy.stats.spearmanr(a, b).statistic on the GPU: Pearson's correlation of the average ranks."""
    def ranks(x):
        x = torch.as_tensor(x, dtype=torch.float64, device=DEV)
        order = torch.sort(x, stable=True).indices
        s = x[order]
        new = torch.ones(len(s), dtype=torch.bool, device=DEV); new[1:] = s[1:] != s[:-1]
        group = torch.cumsum(new.long(), 0) - 1
        pos = torch.arange(1, len(s) + 1, dtype=torch.float64, device=DEV)
        mean = torch.zeros(int(group[-1]) + 1, dtype=torch.float64, device=DEV).index_add_(0, group, pos)
        mean /= torch.bincount(group).double()
        r = torch.empty_like(x); r[order] = mean[group]
        return r
    ra, rb = ranks(a), ranks(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / torch.sqrt((ra * ra).sum() * (rb * rb).sum()))


report["recognizers"] = {}
for model in sys.argv[3:]:
    mv, mb = recognizer_vocab(data, out, model)
    spelled = [spell(u, mv) for u in units]
    s = {}
    for sid in dict.fromkeys(r[1] for r in rows):
        lp, new = blank_first(log_post(raw_logits(out / "logits" / model / "saa" / f"{sid}.bin")), mb)
        path = frame_tokens([lp], [[int(new[t]) for ts in spelled for t in ts]])[0]
        unit_first = np.cumsum([0] + [len(ts) for ts in spelled[:-1]])
        for r in (r for r in rows if r[1] == sid):
            c = canon[r[2]]
            fr = path == int(unit_first[seg_unit[r[2]]])  # the frames of the unit's first token
            ok = bool(fr.any()) and c + "ʰ" in mv and c in mv
            s[sid, r[2]] = float((lp[fr, int(new[mv[c + "ʰ"]])] - lp[fr, int(new[mv[c]])]).mean()) if ok else np.nan
    m = np.array([s[r[1], r[2]] for r in rows])
    ok = ~np.isnan(m) & ~np.isnan(v)
    if ok.sum() < 20:
        print(model, "no aspirated tokens", flush=True); continue
    rho = {g: round(spearman(m[ok & (grp == g)], v[ok & (grp == g)]), 3) for g in groups}
    report["recognizers"][model] = {"spearman": rho, "auc_vot_over_35ms": round(auc(m[ok & (v > 35)], m[ok & (v <= 35)]), 4),
                                    "n": int(ok.sum())}
    print(model, report["recognizers"][model], flush=True)
print("stops", report["stops"], "measured", report["measured"], flush=True)
(out / "saa" / "vot.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
