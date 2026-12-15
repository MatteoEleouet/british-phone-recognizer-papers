# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Test H (METHODOLOGY.md §4.20): a frozen text-to-speech model as judge of single consonants. After Liu (2026,
arXiv:2611.29985), who scores whole L2 utterances and words by comparing a flow-matching TTS's velocity-prediction
error under the target text with its error under a counterfactual text; here at the phone, with a phoneme-conditioned
TTS of mostly British voices (Matcha-TTS, VCTK; matcha_model.py), which no published work had tried when written.

For an utterance: the text's phonemes (espeak-ng en-us, the TTS's convention), the recording's log-mel spectrogram,
the TTS voice that explains it best (lowest encoder error, no label), the TTS's own monotonic alignment. For each
consonant: the text with that consonant kept, replaced by each other English consonant, or dropped. The recording is
noised (x_t = (1 - t) z + t x, same noise z for every version) and the decoder predicts the velocity x - z under each
version, 1.2 s around the consonant; the error over the consonant's own frames is averaged over the draws. Score:
error under the expected consonant minus the lowest error under another one (higher: another consonant explains the
sound better), the generative counterpart of the log posterior ratio; also against the dropped version alone (Liu's).

The noise level t is chosen on British natives (validation speakers of the recognizers) as the one at which the
consonant they were asked to say most often beats the others: no learner label is used anywhere.

On the GPU: the TTS, its alignment and resampling (matcha_model.py), the margins, the recognizers' scores
(gpu_score.unit_scores_many; UNMERGED=1 reproduces the file of 2026-12-12), the standardisation, every AUC and bootstrap draw
(gpu_bootstrap.auc_family_many, stratified_many) and the alignment of the two readings (gpu_bootstrap.align_many). The draws are
the same numpy draws as before (seed 0, the same calls in the same order), as counts. The image needs Matcha-TTS's packages
(Dockerfile: einops, conformer, diffusers).

Usage (run.sh): python tts_counterfactual.py /data /out
Writes <out>/saa/tts_counterfactual.json and <out>/saa/tts_counterfactual.npz (every score).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

import matcha_model as M
from gpu_bootstrap import align_many, auc_family_many, stratified_many
from gpu_score import unit_scores_many
from l2a_positions import l2a_positions
from saa_common import PARAGRAPH, interval, native_agreement, paragraph_reading, unit_positions

data, out = Path(sys.argv[1]), Path(sys.argv[2])
HELD_OUT = {"ABA", "ASI", "HJK", "BWC", "EBVS", "HQTV"}
CONS = list("pbtdkɡfvθðszʃhmnŋlɹwj")
CROP, TEXT = 104, 80  # mel frames decoded around a consonant (1.2 s); tokens of text encoded on each side of it
TIMES, DRAWS, DRAWS_L2A = (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7), 8, 4
dev = "cuda"
torch.manual_seed(0); rng = np.random.default_rng(0)
enc, dec, voices = M.load(data / "matcha-tts")
CID = torch.tensor([M.ID[c] for c in CONS] + [0], device=dev)  # the versions: every consonant, then dropped


def wav_of(path):
    x, sr = sf.read(path, dtype="float32")
    assert sr == 16000, path
    return x if x.ndim == 1 else x.mean(axis=1)


@torch.no_grad()
def prepare(wav, ipa):
    """Mel spectrogram, tokens, kept symbols and their token positions, best voice, token of each frame."""
    y = M.mel(wav)
    ids, kept, where = M.sequence(ipa)
    x = torch.tensor([ids], device=dev)
    n = torch.tensor([len(ids)], device=dev)
    mean_voice = voices.mean(0, keepdim=True)
    path = M.align(enc(x, n, mean_voice)[0][0], y)
    errs = []
    for a in range(0, len(voices), 8):
        v = voices[a:a + 8]
        mu = enc(x.expand(len(v), -1), n.expand(len(v)), v)[0]
        errs.append(((y[None] - mu[:, :, path]) ** 2).mean((1, 2)))
    v = voices[int(torch.cat(errs).argmin())][None]
    return y, ids, kept, where, v, M.align(enc(x, n, v)[0][0], y)


def consonants(kept):
    """(index among the kept symbols, consonant) of every single consonant; a flap counts as /t/, affricates are left out."""
    res = []
    for k, c in enumerate(kept):
        c = "t" if c == "ɾ" else c
        if c in CONS and not (c in "td" and k + 1 < len(kept) and kept[k + 1] in "ʃʒ") and not (c == "ʃ" and k and kept[k - 1] == "t"):
            res.append((k, c))
    return res


@torch.no_grad()
def errors(prep, targets, times, draws):
    """Velocity error of every version at every target: a cuda tensor targets x versions x times (mean over draws, the
    consonant's frames and the mel bands)."""
    y, ids, _, where, v, path = prep
    T, res = y.shape[1], torch.zeros((len(targets), len(CID), len(times)), dtype=torch.float64, device=dev)
    base_ids = torch.tensor(ids, device=dev)
    group = 8
    for g in range(0, len(targets), group):
        seqs, lens, crops, masks, los, mels = [], [], [], [], [], []
        for k in targets[g:g + group]:
            w = where[k]
            a, b = max(0, w - TEXT), min(len(ids), w + TEXT + 1)
            own = np.where((path >= w - 1) & (path <= w + 1))[0]
            c = int(own.mean())
            s = max(0, min(T - CROP, c - CROP // 2)) if T >= CROP else 0
            fr = np.arange(s, min(T, s + CROP))
            seq = base_ids[a:b].repeat(len(CID), 1)
            seq[:, w - a] = CID
            pad = 2 * TEXT + 1 - (b - a)
            seqs.append(torch.nn.functional.pad(seq, (0, pad))); lens += [b - a] * len(CID)
            crops.append(np.clip(path[fr], a, b - 1) - a); los.append(len(fr))
            m = np.isin(fr, own); masks.append(m)
            mels.append(y[:, fr])
        mu = enc(torch.cat(seqs), torch.tensor(lens, device=dev), v.expand(len(lens), -1))[0]
        G, C = len(crops), len(CID)
        L = max(CROP, max(los))
        mu_y = torch.zeros(G, C, 80, L, device=dev); x1 = torch.zeros(G, 80, L, device=dev)
        valid = torch.zeros(G, 1, L, device=dev); own_m = torch.zeros(G, L, device=dev)
        for i in range(G):
            n = los[i]
            mu_y[i, :, :, :n] = mu[i * C:(i + 1) * C][:, :, torch.as_tensor(crops[i], device=dev)]
            x1[i, :, :n] = mels[i]; valid[i, :, :n] = 1; own_m[i, :n] = torch.as_tensor(masks[i], device=dev, dtype=torch.float32)
        for j, t in enumerate(times):
            for _ in range(draws):
                z = torch.randn(G, 80, L, device=dev)
                xt = (1 - (1 - 1e-4) * t) * z + t * x1
                u = x1 - (1 - 1e-4) * z
                p = dec(xt[:, None].expand(-1, C, -1, -1).reshape(G * C, 80, L), valid[:, None].expand(-1, C, -1, -1).reshape(G * C, 1, L),
                        mu_y.reshape(G * C, 80, L), torch.full((G * C,), t, device=dev), v.expand(G * C, -1)).reshape(G, C, 80, L)
                e = (((p - u[:, None]) ** 2).mean(2) * own_m[:, None]).sum(2) / own_m.sum(1).clamp(min=1)[:, None]
                res[g:g + G, :, j] += e.double() / draws
    return res


def margins(e, cons):
    """Per target: error under the expected consonant minus the lowest under another, and minus the dropped version's (cuda)."""
    own = torch.tensor([CONS.index(c) for c in cons], device=dev)
    rows = torch.arange(len(e), device=dev)
    e_own = e[rows, own]
    others = e[:, :len(CONS)].clone(); others[rows, own] = torch.inf
    return e_own - others.min(1).values, e_own - e[:, -1]


# 1. The noise level, on British natives.
labels = [l for l in json.loads((out / "asr" / "labels.json").read_text(encoding="utf8")) if l["split"] == "asr-val"]
z_ = np.load(out / "asr" / "audio-asr-val.npz", allow_pickle=False)
audio, offsets = z_["audio"], z_["offsets"]
picked = rng.choice(len(labels), 160, replace=False)
wins, t0 = [], time.time()
for n in picked:
    prep = prepare(audio[offsets[n]:offsets[n + 1]], M.phonemes(labels[n]["text"]))
    cs = consonants(prep[2])
    cs = [cs[i] for i in sorted(rng.choice(len(cs), min(10, len(cs)), replace=False))]
    e = errors(prep, [k for k, _ in cs], TIMES, 2)
    for i, (_, c) in enumerate(cs):
        o = CONS.index(c)
        others = torch.cat([e[i, :o], e[i, o + 1:len(CONS)]])
        wins.append((others > e[i, o]).double().mean(0))  # share of the other consonants beaten, per time
wins = torch.stack(wins)
by_time = {str(t): round(float(wins[:, j].mean()), 4) for j, t in enumerate(TIMES)}
T_BEST = TIMES[int(torch.argmax(wins.mean(0)))]
report = {"native_calibration": {"consonants": len(wins), "share_of_other_consonants_beaten": by_time, "t": T_BEST}}
print("natives: the expected consonant beats the others (share), by noise level t:", by_time, "-> t =", T_BEST, f"({time.time() - t0:.0f} s)", flush=True)

# 2. Speech Accent Archive: French learners, and England natives (to standardise scores before fusions).
speakers = json.loads((out / "saa" / "speakers.json").read_text(encoding="utf8"))
units, unit_word, canon, seg_unit = paragraph_reading(data)
reliable, contrast, unit_errors = unit_positions(speakers, canon, seg_unit, len(units), native_agreement(speakers, canon))
french = sorted(s for s, v in speakers.items() if "french" in v["groups"])
england = sorted(s for s, v in speakers.items() if "england" in v["groups"])
ipa = M.phonemes(PARAGRAPH)


def to_units(kept, unit_list):
    """Kept symbol index -> British unit index, where the two readings have the same consonant."""
    us = consonants(kept)
    gb = [(k, u) for k, u in enumerate(unit_list) if u in CONS]
    m = align_many([c for _, c in us], [[u for _, u in gb]])[0]
    return [(us[i][0], us[i][1], gb[j][0]) for i, j in enumerate(m) if j is not None and gb[j][1] == us[i][1]]


S = {name: {} for name in ("best other consonant", "dropped")}
best_other = {}
t0 = time.time()
for sid in french + england:
    prep = prepare(wav_of(out / "saa" / "wav" / f"{sid}.wav"), ipa)
    m = to_units(prep[2], units)
    e = errors(prep, [k for k, _, _ in m], (T_BEST,), DRAWS)[:, :, 0]
    a, b = margins(e, [c for _, c, _ in m])
    for name, v in (("best other consonant", a), ("dropped", b)):
        row = np.full(len(units), np.nan); row[[k for _, _, k in m]] = v.cpu().numpy()
        S[name][sid] = row
    heard = e[:, :len(CONS)].argmin(1).cpu().tolist()
    best_other[sid] = {int(k): CONS[h] for h, (_, _, k) in zip(heard, m)}
print(f"scored {len(S['dropped'])} readings, {int(np.isfinite(S['dropped'][french[0]]).sum())} consonants each ({time.time() - t0:.0f} s)", flush=True)
mapped = np.isfinite(S["dropped"][french[0]])
err = {s: unit_errors(speakers[s]["transcript"]) for s in french}
for m in ("base", "base-broad", "koel+base-broad"):
    S[m] = dict(zip(french + england, (-r["lpr"] for r in unit_scores_many(data, out, m, [("saa", s, units) for s in french + england]))))
cons_rel = np.array([k for k in reliable if mapped[k]]); cons_con = np.array([k for k in contrast if mapped[k]])


def nan_mean_std(v):
    """np.nanmean and np.nanstd (ddof 0) on the GPU."""
    v = torch.as_tensor(np.asarray(v, dtype=np.float64), device=dev)
    v = v[~torch.isnan(v)]
    return float(v.mean()), float(v.std(unbiased=False))


def standardised(name):
    mu, sd = nan_mean_std(np.concatenate([S[name][s][cons_rel] for s in england]))
    return {s: (S[name][s] - mu) / sd for s in french + england}


Z = {name: standardised(name) for name in ("best other consonant", "base-broad", "koel+base-broad")}
S["fusion: TTS + base-broad"] = {s: (Z["best other consonant"][s] + Z["base-broad"][s]) / 2 for s in french}
S["fusion: TTS + KoelLabs + base-broad"] = {s: (Z["best other consonant"][s] + 2 * Z["koel+base-broad"][s]) / 3 for s in french}
U, W = np.array(units), np.array(unit_word)
report["saa"] = {}
for set_name, pos in (("reliable consonants", cons_rel), ("French contrasts", cons_con)):
    table = {}
    grid_spk = np.repeat(np.arange(len(french)), len(pos))  # learner by learner, as auc_family concatenates them
    grid_err = np.concatenate([err[s][pos] for s in french]); grid_ph = np.tile(U[pos], len(french))
    every = np.ones((1, len(french)))

    def fam(name):
        return auc_family_many(np.concatenate([S[name][s][pos] for s in french]), grid_err, grid_ph, grid_spk, every)
    words = np.unique(W[pos]); word_of = np.searchsorted(words, W[pos])
    sp_counts, w_counts = [], []
    for _ in range(2000):  # the former draws (learners, then words), as counts
        sp_counts.append(np.bincount(rng.choice(len(french), len(french)), minlength=len(french)))
        w_counts.append(np.bincount(np.searchsorted(words, rng.choice(words, len(words))), minlength=len(words)))
    factors = [(np.array(sp_counts, dtype=float), grid_spk), (np.array(w_counts, dtype=float), np.tile(word_of, len(french)))]

    def two_way(a, b):
        s = lambda n: stratified_many(np.concatenate([S[n][x][pos] for x in french]), grid_err, grid_ph, factors)
        return interval(s(a) - s(b))
    for name in S:
        table[name] = {k: round(float(v[0]), 4) for k, v in fam(name).items()}
    for a, b in (("best other consonant", "base-broad"), ("fusion: TTS + base-broad", "base-broad"), ("fusion: TTS + KoelLabs + base-broad", "koel+base-broad")):
        table[a][f"stratified minus {b}, learners and words"] = two_way(a, b)
    report["saa"][set_name] = {"positions": len(pos), "table": table}
    print(set_name, f"({len(pos)} positions)", json.dumps(table, ensure_ascii=False), flush=True)
# How often the TTS prefers another consonant where the learner was right, and where they were wrong.
for g, ids in (("england", england), ("french", french)):
    e_g = {s: unit_errors(speakers[s]["transcript"]) for s in ids}
    for tag, want in (("correct", False), ("error", True)):
        v = torch.as_tensor(np.concatenate([S["best other consonant"][s][cons_rel][e_g[s][cons_rel] == want] for s in ids]), device=dev)
        report.setdefault("share_preferring_another_consonant", {})[f"{g}, {tag}"] = [round(float((v > 0).double().mean()), 3), int(len(v))]
print("prefers another consonant:", report["share_preferring_another_consonant"], flush=True)

# 3. The six held-out L2-ARCTIC learners.
meta = json.loads((out / "l2a" / "utterances.json").read_text(encoding="utf8"))
prompts = json.loads((data / "l2arcticperceived-pr" / "arctic_prompts.json").read_text(encoding="utf8"))
utt, can = meta["utterances"], meta["canonical"]
positions = l2a_positions(utt, can, meta["american"], judges={u["speaker"] for u in utt.values()} - HELD_OUT)
text_ipa = {t: M.phonemes(prompts[t]) for t in {u["utt"] for u in utt.values()}}
held_uids = [uid for uid, u in sorted(utt.items()) if u["speaker"] in HELD_OUT]
ref_of = {r: dict(zip(held_uids, unit_scores_many(data, out, r, [("l2a", uid, can[utt[uid]["utt"]]) for uid in held_uids])))
          for r in ("base", "base-broad")}
rows, t0 = [], time.time()
for uid in held_uids:
    u = utt[uid]
    prep = prepare(wav_of(out / "l2a" / "wav" / f"{uid}.wav"), text_ipa[u["utt"]])
    want = dict(positions[uid])
    m = [x for x in to_units(prep[2], can[u["utt"]]) if x[2] in want]
    if not m:
        continue
    e = errors(prep, [k for k, _, _ in m], (T_BEST,), DRAWS_L2A)[:, :, 0]
    a, b = (x.cpu().numpy() for x in margins(e, [c for _, c, _ in m]))
    ref = {r: -ref_of[r][uid]["lpr"] for r in ("base", "base-broad")}
    for i, (_, c, k) in enumerate(m):
        rows.append((u["speaker"], c, want[k], a[i], b[i], ref["base"][k], ref["base-broad"][k]))
spk = np.array([r[0] for r in rows]); ph = np.array([r[1] for r in rows]); er = np.array([r[2] for r in rows], dtype=bool)
cols = {n: np.array([r[j] for r in rows], dtype=float) for n, j in (("best other consonant", 3), ("dropped", 4), ("base", 5), ("base-broad", 6))}


def z(v):  # no native reads these prompts: standardised on the learners
    mu, sd = nan_mean_std(v)
    return (v - mu) / sd


cols["fusion: TTS + base-broad"] = (z(cols["best other consonant"]) + z(cols["base-broad"])) / 2
held = sorted(HELD_OUT)
by_spk = np.concatenate([np.where(spk == s)[0] for s in held])  # auc_family's order: speaker by speaker
spk_idx = np.searchsorted(held, spk[by_spk])


def fam(n, ids):
    return {k: float(v[0]) for k, v in auc_family_many(cols[n][by_spk], er[by_spk], ph[by_spk], spk_idx,
                                                       np.array([[1.0 if s in ids else 0.0 for s in held]])).items()}


report["l2a_held_out"] = {"positions": len(rows), "errors": int(er.sum()), "table": {n: {k: round(v, 4) for k, v in fam(n, held).items()} for n in cols}}
report["l2a_held_out"]["gain by speaker, fusion over base-broad"] = {
    s: round(fam("fusion: TTS + base-broad", [s])["phone_stratified"] - fam("base-broad", [s])["phone_stratified"], 4) for s in held}
print(f"l2a held-out ({time.time() - t0:.0f} s)", json.dumps(report["l2a_held_out"], ensure_ascii=False), flush=True)
(out / "saa" / "tts_counterfactual.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
np.savez(out / "saa" / "tts_counterfactual.npz", speakers=np.array(french + england),
         **{n.replace(" ", "_"): np.array([S[n][s] for s in french + england]) for n in ("best other consonant", "dropped")},
         heard=np.array([[best_other[s].get(k, "") for k in range(len(units))] for s in french + england]))
