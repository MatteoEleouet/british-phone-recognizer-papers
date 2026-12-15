# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED (2026-12-14, supervised run, UNMERGED=1: CPU 94 % on average, one core feeding the GPU, never stopped; the same
# pools phone for phone, the base's AUCs exact, the neighbours' AUCs within 0.0013 (margin) and 0.0027 (vote): the log-mel input
# computed on the GPU rounds differently before the half-precision embeddings).
"""Test E (METHODOLOGY.md §4.17): retrieval instead of training, after PER-MDD (Tu et al. 2025, arXiv:2511.20107),
without its human annotations. PER-MDD labels each frame of a learner's speech by its nearest neighbours in a pool of
phone embeddings taken from 500 human-annotated L2-ARCTIC utterances. Here the pool comes from speech nobody
annotated: the British natives (G2P labels, aligned by f1-lpft) and French native speech (MLS, espeak labels, aligned
by the base model), an inventory open to the sounds French learners bring (/ʁ/, /y/, nasal vowels). L2-ARCTIC's
perceived phones of the 18 training learners are added only to measure what the paper's human labels are worth.

Embeddings: facebook/w2v-bert-2.0, frozen, layer 15 (the layer test B's probe, trained on native speech, weighed
most), each utterance's mean removed (recording conditions differ between corpora), the frame at the middle of each
phone (PER-MDD's best pooling); phones bounded by the CTC spikes as in synth_errors.py. A test phone's score: the mean
cosine similarity of its 10 nearest neighbours among the pool's other labels minus that among its canonical label (a
log posterior ratio without a model); also the share of its 10 nearest neighbours that carry another label (the
paper's vote). Labels are broad phones (saa_common.broad). Evaluated like every recognizer: Speech Accent Archive
French learners (two-way bootstrap for the primary pool) and the six held-out L2-ARCTIC learners (consonants).

On the GPU: the waveforms' normalisation, w2v-BERT's log-mel input features (SeamlessM4TFeatureExtractor's computation, the same
frames, window, FFT and filters, in torch), the CTC spikes (gpu_score.spikes, saa_common.viterbi's alignment), the neighbours,
the base model's scores (gpu_score.unit_scores_many; UNMERGED=1 reproduces the file of 2026-12-12) and every AUC and bootstrap
draw (gpu_bootstrap.auc_family_many, stratified_many). The draws are the same numpy draws as before (seed 0, the same order).

Usage (run.sh): python retrieval.py /data /out   Writes <out>/saa/retrieval.json.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertModel

from gpu_bootstrap import auc_family_many, pick_counts, stratified_many
from gpu_score import blank_first, spikes, unit_scores_many
from l2a_positions import l2a_positions
from layer_probe import load_ctc
from saa_common import bootstrap_picks, broad, interval, native_agreement, paragraph_reading, spell, unit_positions, vocab_of

data, out = Path(sys.argv[1]), Path(sys.argv[2])
dev = "cuda"
HELD_OUT = {"ABA", "ASI", "HJK", "BWC", "EBVS", "HQTV"}
POOLS = {"british+french": ("british", "french"), "british": ("british",), "british+french+l2arctic (human)": ("british", "french", "l2a"),
         "l2arctic (human), as the paper": ("l2a",)}
PRIMARY = "british+french"
FEATURES = {"layer 15, centred": (15, True), "layer 15, raw": (15, False), "layer 10, centred": (10, True), "layer 20, centred": (20, True)}
TOP = 10
vocab, blank = vocab_of(data, "base")
tok = {i: t for t, i in vocab.items()}
base = load_ctc("facebook/wav2vec2-xlsr-53-espeak-cv-ft").to(dev).eval()
british = load_ctc(out / "asr" / "runs" / "f1-lpft" / "ckpt-best").to(dev).eval()
fe = SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
MEL = torch.as_tensor(fe.mel_filters, dtype=torch.float64, device=dev)  # 257 x 80, the extractor's own filters
WINDOW = torch.as_tensor(fe.window, dtype=torch.float64, device=dev)  # its povey window, 400 samples
ssl = Wav2Vec2BertModel.from_pretrained("facebook/w2v-bert-2.0").to(dev).eval()


@torch.no_grad()
def fbank(wav):
    """fe(wav, sampling_rate=16000)["input_features"] on the GPU: Kaldi-style log-mel frames (25 ms every 10 ms, DC offset removed,
    pre-emphasis 0.97, povey window, 512-point FFT kept as complex64, power, the extractor's mel filters, floor, log, float32),
    normalised per mel bin (ddof 1), pairs of frames stacked: 1 x frames/2 x 160."""
    x = wav.double() * 2 ** 15
    frames = x.unfold(0, 400, 160)
    frames = frames - frames.mean(1, keepdim=True)
    frames = torch.cat([frames[:, :1] * (1 - 0.97), frames[:, 1:] - 0.97 * frames[:, :-1]], 1) * WINDOW
    spec = torch.fft.rfft(frames, n=512).to(torch.complex64).to(torch.complex128).abs() ** 2  # np.abs(complex64, dtype=float64)
    feats = torch.log(torch.clamp(spec @ MEL, min=1.192092955078125e-07)).float()
    feats = (feats - feats.mean(0, keepdim=True)) / torch.sqrt(feats.var(0, keepdim=True, unbiased=True) + 1e-7)
    n = feats.shape[0] - feats.shape[0] % 2
    return feats[:n].reshape(1, n // 2, 160)


@torch.no_grad()
def middles(model, wav, ids):
    """Sample at the middle of each label's phone (None when it cannot be bounded reliably)."""
    lp = model(wav[None]).logits[0].log_softmax(-1).double()
    lp, new = blank_first(lp, blank)
    pos = spikes([lp], [[int(new[t]) for t in ids]])[0]
    out_ = []
    for k, p in enumerate(pos):
        before = next((q for q in reversed(pos[:k]) if q is not None), None)
        start, end = (before + 240 if before is not None else (p or 0) - 1600), (p or 0) + 240
        out_.append((start + end) // 2 if p is not None and 640 <= end - start <= 4800 else None)
    return out_


@torch.no_grad()
def embeddings(wav, samples):
    """Per feature set, the embedding of the frame at each sample (rows of None positions are NaN), unit length."""
    hs = ssl(fbank(wav), output_hidden_states=True).hidden_states
    T = hs[0].shape[1]
    idx = torch.tensor([-1 if s is None else min(T - 1, max(0, round((s - 200) / 320))) for s in samples], dtype=torch.long, device=dev)
    res = {}
    for name, (layer, centred) in FEATURES.items():
        h = hs[layer][0].float()
        if centred:
            h = h - h.mean(0, keepdim=True)
        e = torch.nn.functional.normalize(h[idx.clamp(min=0)], dim=-1)
        e[idx < 0] = float("nan")
        res[name] = e.half().cpu()  # kept in host memory until the neighbours are searched, on the GPU
    return res


def normal(w):
    """The waveform as the models take it: mono, zero mean, unit variance, float32, on the GPU."""
    w = torch.as_tensor(w, device=dev)
    w = w if w.ndim == 1 else w.mean(1)
    return (w - w.mean()) / torch.sqrt(w.var(unbiased=False) + 1e-7)


def wav_of(path):
    w, sr = sf.read(path, dtype="float32")
    assert sr == 16000, path
    return normal(w)


# The pools: features and broad label of every bounded phone, per source.
pool = {s: {name: [] for name in FEATURES} for s in ("british", "french", "l2a")}
pool_labels = {s: [] for s in pool}
for source, labels_file, cache, aligner in (("british", "labels.json", "audio-asr", british), ("french", "fr_labels.json", "audio-fr-train", base),
                                            ("l2a", "l2a_labels.json", "audio-l2a-train", base)):
    by_id = {(l["corpus"] + "/" + l["id"] if source == "british" else l["id"]): l
             for l in json.loads((out / "asr" / labels_file).read_text(encoding="utf8"))}
    z = np.load(out / "asr" / f"{cache}.npz", allow_pickle=False)
    audio, offsets, keys = z["audio"], z["offsets"], z["keys"]
    for i, key in enumerate(keys):
        lab = by_id[str(key)]
        if offsets[i + 1] - offsets[i] < 8000 or not lab["ids"]:
            continue
        wav = torch.as_tensor(audio[offsets[i]:offsets[i + 1]], device=dev)
        mids = middles(aligner, wav, lab["ids"])
        names = [broad(tok[t]) if t in tok and not tok[t].startswith(("<", "|", "[")) else "" for t in lab["ids"]]
        keep = [k for k, (m, n) in enumerate(zip(mids, names)) if m is not None and n]
        e = embeddings(wav, [mids[k] for k in keep])
        for name in FEATURES:
            pool[source][name].append(e[name])
        pool_labels[source] += [names[k] for k in keep]
    print(source, "phones in the pool", len(pool_labels[source]), "labels", len(set(pool_labels[source])), flush=True)
all_labels = sorted({l for ls in pool_labels.values() for l in ls})
members = {s: {l: torch.tensor([k for k, x in enumerate(pool_labels[s]) if x == l], device=dev) for l in set(pool_labels[s])} for s in pool}


def queries():
    """(group, speaker, item, unit index, unit, label, middle) of every scored phone, and the embeddings of all."""
    rows, embs = [], {name: [] for name in FEATURES}
    units, _, canon, seg_unit = paragraph_reading(data)
    speakers = json.loads((out / "saa" / "speakers.json").read_text(encoding="utf8"))
    for sid in sorted(s for s, v in speakers.items() if "french" in v["groups"]):
        rows += add("saa", sid, sid, units, wav_of(out / "saa" / "wav" / f"{sid}.wav"), embs)
    meta = json.loads((out / "l2a" / "utterances.json").read_text(encoding="utf8"))
    for uid, u in sorted(meta["utterances"].items()):
        if u["speaker"] in HELD_OUT:
            rows += add("l2a", u["speaker"], uid, meta["canonical"][u["utt"]], wav_of(out / "l2a" / "wav" / f"{uid}.wav"), embs)
    return rows, {n: torch.cat(e).float() for n, e in embs.items()}, units, speakers, canon, seg_unit, meta


def add(group, spk, item, units, wav, embs):
    flat = [spell(u, vocab) for u in units]
    mids = middles(base, wav, [t for ts in flat for t in ts])
    starts = np.cumsum([0] + [len(ts) for ts in flat[:-1]])
    e = embeddings(wav, [mids[k] for k in starts])
    for name in FEATURES:
        embs[name].append(e[name])
    return [(group, spk, item, k, u, broad(tok[flat[k][0]])) for k, u in enumerate(units)]


rows, Q, units, speakers, canon, seg_unit, meta = queries()
print("test phones", len(rows), flush=True)
canonical = np.array([r[5] for r in rows])
scores = {}  # (feature set, pool, measure) -> score of each row (higher = more likely an error)
with torch.no_grad():
    for name in FEATURES:
        q = Q[name].to(dev)
        near = {s: {} for s in pool}  # source -> label -> top-10 similarities of each query
        for s in pool:
            P = torch.cat(pool[s][name]).to(dev).float()
            for l, m in members[s].items():
                sub = P[m]
                near[s][l] = torch.cat([torch.topk(q[a:a + 4096] @ sub.T, min(TOP, len(sub)), dim=1).values for a in range(0, len(q), 4096)])
            del P
        for pname, sources in POOLS.items():
            L = [l for l in all_labels if any(l in near[s] for s in sources)]
            best = torch.full((len(q), len(L), TOP), -1.0, device=dev)
            for j, l in enumerate(L):
                c = torch.cat([near[s][l] for s in sources if l in near[s]], 1)
                v = torch.topk(c, min(TOP, c.shape[1]), dim=1).values
                best[:, j, : v.shape[1]] = v
            sim = best.mean(2)  # labels with fewer than 10 examples are pulled down by the -1 padding
            col = torch.tensor([L.index(c) if c in L else -1 for c in canonical], device=dev)
            at = torch.arange(len(q), device=dev)
            own = sim[at, col.clamp(min=0)]
            rest = sim.clone(); rest[at, col.clamp(min=0)] = -2
            margin = rest.max(1).values - own
            idx = torch.topk(best.reshape(len(q), -1), TOP, dim=1).indices // TOP
            vote = 1 - (idx == col[:, None]).float().mean(1)
            bad = (col < 0) | torch.isnan(own)
            margin[bad] = float("nan"); vote[bad] = float("nan")
            scores[name, pname, "margin"], scores[name, pname, "vote"] = margin.cpu().numpy(), vote.cpu().numpy()
        del q, near; torch.cuda.empty_cache()
        print("scored", name, flush=True)

report = {"primary": f"layer 15, centred | {PRIMARY} | margin", "pool_sizes": {s: len(v) for s, v in pool_labels.items()}, "saa": {}, "l2a_held_out": {}}
# Speech Accent Archive, French learners.
reliable, contrast, unit_errors = unit_positions(speakers, canon, seg_unit, len(units), native_agreement(speakers, canon))
french = sorted(s for s, v in speakers.items() if "french" in v["groups"])
saa_errors = {s: unit_errors(speakers[s]["transcript"]) for s in french}
per = {sid: np.array([i for i, r in enumerate(rows) if r[0] == "saa" and r[1] == sid]) for sid in french}
base_lpr = {m: dict(zip(french, (-s["lpr"] for s in unit_scores_many(data, out, m, [("saa", s, units) for s in french])))) for m in ("base", "base-broad")}
unit_word = np.array(paragraph_reading(data)[1])
rng = np.random.default_rng(0)
picks = pick_counts(bootstrap_picks(french), french)
ones = np.ones((1, len(french)))
E = np.array([saa_errors[s] for s in french])
for set_name, pos in (("reliable", reliable), ("contrast", contrast)):
    phone = np.array([units[k] for k in pos])
    grid_spk = np.repeat(np.arange(len(french)), len(pos))  # the speaker of every (learner, position), learner by learner
    grid_err, grid_ph = E[:, pos].ravel(), np.tile(phone, len(french))
    table = {}

    def family(grid, counts):
        """auc_family over the learners (each row of counts: how many times a draw takes each learner) of a learners x units grid."""
        return auc_family_many(grid[:, pos].ravel(), grid_err, grid_ph, grid_spk, counts)
    base_grid = np.array([base_lpr["base"][s] for s in french])
    ref = family(base_grid, ones)
    ref_boot = family(base_grid, picks)
    table["base (log posterior ratio)"] = {k: round(float(v[0]), 4) for k, v in ref.items()}
    for key, v in scores.items():
        grid = np.full((len(french), len(units)), np.nan)
        for i, s in enumerate(french):
            grid[i] = v[per[s]]
        e = {k: round(float(x[0]), 4) for k, x in family(grid, ones).items()}
        if key[2] == "margin" and key[0].startswith("layer 15"):
            boot = family(grid, picks)
            e["phone_stratified_diff_vs_base"] = interval(boot["phone_stratified"] - ref_boot["phone_stratified"])
        table[" | ".join(key)] = e
    # The primary score against the base and base-broad, resampling learners and words (2000 draws, as counts of each).
    prim = scores["layer 15, centred", PRIMARY, "margin"]
    grid = np.array([prim[per[s]] for s in french])
    words = np.unique(unit_word[pos])
    word_of = np.searchsorted(words, unit_word[pos])
    two = {}
    for m in ("base", "base-broad"):
        g2 = np.array([base_lpr[m][s] for s in french])
        sp_counts, w_counts = [], []
        for _ in range(2000):
            sp_counts.append(np.bincount(rng.choice(len(french), len(french)), minlength=len(french)))
            w_counts.append(np.bincount(np.searchsorted(words, rng.choice(words, len(words))), minlength=len(words)))
        factors = [(np.array(sp_counts, dtype=float), grid_spk), (np.array(w_counts, dtype=float), np.tile(word_of, len(french)))]
        d = stratified_many(grid[:, pos].ravel(), grid_err, grid_ph, factors) - stratified_many(g2[:, pos].ravel(), grid_err, grid_ph, factors)
        two[m] = interval(d)
    table["primary, two-way bootstrap vs"] = two
    report["saa"][set_name] = table
    print(set_name, json.dumps({k: v for k, v in table.items() if "margin" in k or "base" in k or "two-way" in k}, ensure_ascii=False)[:2500], flush=True)

# Six held-out L2-ARCTIC learners, consonants.
utt, can = meta["utterances"], meta["canonical"]
positions = l2a_positions(utt, can, meta["american"], judges={u["speaker"] for u in utt.values()} - HELD_OUT)
rows_of = defaultdict(list)
for i, r in enumerate(rows):
    if r[0] == "l2a":
        rows_of[r[2]].append(i)
held = sorted(HELD_OUT)
lab = {}
for uid, ix in rows_of.items():
    for k, e in positions[uid]:
        lab[ix[k]] = (utt[uid]["speaker"], bool(e), can[utt[uid]["utt"]][k])
where = sorted(lab); spk = np.array([lab[i][0] for i in where]); err = np.array([lab[i][1] for i in where]); ph = np.array([lab[i][2] for i in where])
uids = list(rows_of)
base_l2a = {uid: -s["lpr"] for uid, s in zip(uids, unit_scores_many(data, out, "base", [("l2a", uid, can[utt[uid]["utt"]]) for uid in uids]))}
ref = np.array([base_l2a[rows[i][2]][rows[i][3]] for i in where])
# auc_family concatenates each speaker's positions in the order of `held`: the same items, grouped by speaker.
by_spk = np.concatenate([np.where(spk == s)[0] for s in held])
spk_idx = np.searchsorted(held, spk[by_spk])


def fam(v):
    return auc_family_many(v[by_spk], err[by_spk], ph[by_spk], spk_idx, np.ones((1, len(held))))


report["l2a_held_out"]["base (log posterior ratio)"] = {k: round(float(v[0]), 4) for k, v in fam(ref).items()}
for key, v in scores.items():
    report["l2a_held_out"][" | ".join(key)] = {k: round(float(x[0]), 4) for k, x in fam(v[where]).items()}
print("l2a held-out", json.dumps({k: v for k, v in report["l2a_held_out"].items() if "margin" in k or "base" in k}, ensure_ascii=False)[:1800], flush=True)
(out / "saa" / "retrieval.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
