# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised first run (q0130, 2026-12-14) finished unstopped; forward passes, patches, scores (gpu_score.score) and every draw's AUC (gpu_bootstrap.StrataGPU) on CUDA.
"""Activation patching, base into fine-tuned (METHODOLOGY.md §4.75; paper 3's third review; inference only).

On k-neutral-cl11-s0, with the same input: (a) the residual stream after layer l replaced by the base's (its output hidden states
in the base's own forward pass), for each l in 1..24, the fine-tuned layers above l, its final layer norm and output layer then
running on it; (b) the attention outputs (the self-attention module's output, before it is added to the residual stream) of
layers 9-16 replaced by the base's, all eight at once, then each alone, the fine-tuned MLPs and residual path kept.

On the GPU, one utterance at a time (no padding): the base's forward pass with hooks keeps its 24 residual streams and its eight
attention outputs; the fine-tuned model then runs every patch as one row of a batch (the same input repeated after the frozen
convolutional feature encoder, which every run shares with the base), forward hooks replacing that row's tensor in place. Scores
(gpu_score.score, the paper's error score, each reading aligned on its own posteriors), AUCs and 1000 paired draws as
window_eval.py; R = [a(patched) - a(ft)] / [a(base) - a(ft)] within each draw (paper 3's Eq. 3). L2-ARCTIC (24 learners) and the
Archive's 972 learners.
Known answers: the unpatched row equals the fine-tuned model's own forward pass on the first utterances (within 1e-3 in the
logits); the unpatched and base readings give the cached scores of logits.py's outputs again (largest difference reported, AUCs
within 1e-3).

Usage (run.sh): python patch_eval.py /data /out   Writes <out>/saa/patching.json.
"""
import json
import sys
import time

sys.argv = sys.argv[:3]
import numpy as np
import torch

import gpu_audio
from core_eval import L2A, can, data, out, units, utt
from gpu_score import score, vocab_and_merger
from layer_probe import load_ctc
from window_eval import ids, interval, two_aucs

BASE, FT = "facebook/wav2vec2-xlsr-53-espeak-cv-ft", "k-neutral-cl11-s0"
MIDDLE = list(range(9, 17))
PATCHES = [("fine-tuned", None)] + [(f"residual after layer {l}", ("residual", l)) for l in range(1, 25)] \
    + [("attention 9-16", ("attention", tuple(MIDDLE)))] + [(f"attention {l}", ("attention", (l,))) for l in MIDDLE]
ROW_FRAMES = 30000  # frames per batch of patch rows (a row of T frames costs about T x 50 kB in the widest step)

base = load_ctc(BASE).to("cuda").eval()
ft = load_ctc(out / "asr" / "runs" / FT / "ckpt-best").to("cuda").eval()
assert not getattr(ft.config, "layer_weighted", False) and len(ft.wav2vec2.encoder.layers) == 24
first = lambda o: o[0] if isinstance(o, tuple) else o
kept, rows_now, fired = {}, [], []


def keep(key):
    def hook(module, args, output):
        kept[key] = first(output).detach().clone()
    return hook


for l in range(1, 25):
    base.wav2vec2.encoder.layers[l - 1].register_forward_hook(keep(("residual", l)))
for l in MIDDLE:
    base.wav2vec2.encoder.layers[l - 1].attention.register_forward_hook(keep(("attention", l)))


def patch(kind, l):
    def hook(module, args, output):
        rows = [r for r, p in enumerate(rows_now) if p is not None and p[0] == kind and l in (p[1] if kind == "attention" else (p[1],))]
        if rows:
            t = first(output)
            t[rows] = kept[(kind, l)].to(t.dtype)
            fired.append((kind, l, len(rows)))
        return output
    return hook


for l in range(1, 25):
    ft.wav2vec2.encoder.layers[l - 1].register_forward_hook(patch("residual", l))
for l in MIDDLE:
    ft.wav2vec2.encoder.layers[l - 1].attention.register_forward_hook(patch("attention", l))


@torch.no_grad()
def readings(x):
    """Every patch's logits (patches x T x V) and the base's (T x V) for one utterance x (samples, on the GPU)."""
    kept.clear()
    base_logits = base(x[None]).logits[0]
    feats = ft.wav2vec2.feature_extractor(x[None]).transpose(1, 2)
    hidden = ft.wav2vec2.feature_projection(feats)[0]
    T = hidden.shape[1]
    per = max(1, ROW_FRAMES // T)
    result = []
    for start in range(0, len(PATCHES), per):
        rows_now[:] = [p for _, p in PATCHES[start:start + per]]
        fired.clear()
        h = ft.wav2vec2.encoder(hidden.expand(len(rows_now), -1, -1).contiguous())
        result.append(ft.lm_head(h.last_hidden_state if hasattr(h, "last_hidden_state") else h[0]))
        want = sum((len(p[1]) if p[0] == "attention" else 1) for p in rows_now if p is not None)
        assert sum(n for *_, n in fired) == want, f"patch hooks replaced {sum(n for *_, n in fired)} rows, not {want}"
    rows_now.clear()
    return torch.cat(result), base_logits


_, _, merge = vocab_and_merger(data, out, "base")
_, _, merge_ft = vocab_and_merger(data, out, FT)
assert merge.names == merge_ft.names


def corpus(items, block):
    """items: (wav path, expected reading). Per patch (and « base ») a list of unit-score arrays, None for a recording too short."""
    got = {name: [None] * len(items) for name, _ in PATCHES + [("base", None)]}
    t0 = time.time()
    for start in range(0, len(items), block):
        idx, lps = [], {name: [] for name in got}
        for i in range(start, min(start + block, len(items))):
            x = gpu_audio.load(items[i][0])
            if len(x) < 1600:
                continue
            patched, base_logits = readings(x)
            if i < 3:  # known answer: the unpatched row is the fine-tuned model's own forward pass
                with torch.no_grad():
                    gap = float((patched[0] - ft(x[None]).logits[0]).abs().max())
                checks.setdefault("unpatched row - fine-tuned forward, largest |logit| difference", []).append(round(gap, 6))
                assert gap < 1e-3, gap
            idx.append(i)
            for (name, _), lg in zip(PATCHES, patched):  # gpu_score.log_post's: float32 logits, log_softmax in float64
                lps[name].append(merge(lg.float().double().log_softmax(-1)))
            lps["base"].append(merge(base_logits.float().double().log_softmax(-1)))
        if not idx:
            continue
        names = list(got)  # every reading of the block in one call: each aligned on its own posteriors, as score() does
        flat = score([lp for name in names for lp in lps[name]], [items[i][1] for _ in names for i in idx], merge.names,
                     block=len(names) * len(idx))[0]
        for k, name in enumerate(names):
            for i, s in zip(idx, flat[k * len(idx):(k + 1) * len(idx)]):
                got[name][i] = s[:, 0]
        print(f"{min(start + block, len(items))} of {len(items)} recordings, {time.time() - t0:.0f} s", flush=True)
    return got


checks = {}
l2a_ids = sorted({u for u, _, _ in L2A})
arctic = corpus([(out / "l2a" / "wav" / f"{u}.wav", can[utt[u]["utt"]]) for u in l2a_ids], 32)
arctic = {name: (lambda by: np.array([by[u][k] for u, k, _ in L2A]))(dict(zip(l2a_ids, v))) for name, v in arctic.items()}
there = corpus([(out / "saa-others" / "wav" / f"{s}.wav", units) for s in ids], 8)
there = {name: np.array([np.full(len(units), np.nan) if r is None else r for r in v]) for name, v in there.items()}

# Known answers: the readings of the base and of the unpatched fine-tuned model against logits.py's cached outputs' scores.
for name, run in (("base", "base"), ("fine-tuned", FT)):
    a_cached, o_cached = np.load(out / "core" / f"{run}.npz")["l2a"], np.load(out / "saa-others" / "scores" / f"{run}.npy")
    checks[f"{name}: largest score difference from the cached one (L2-ARCTIC, 972 learners)"] = [
        round(float(np.nanmax(np.abs(arctic[name] - a_cached))), 6), round(float(np.nanmax(np.abs(there[name] - o_cached))), 6)]
    checks[f"{name}: units scored here and not in the cache, or the reverse"] = [
        int((np.isnan(arctic[name]) != np.isnan(a_cached)).sum()), int((np.isnan(there[name]) != np.isnan(o_cached)).sum())]
    mine, theirs = two_aucs(arctic[name], there[name]), two_aucs(a_cached, o_cached)
    checks[f"{name}: AUC point estimate here - from the cached scores"] = {c: round(float(mine[c][0] - theirs[c][0]), 6) for c in mine}
    assert all(abs(mine[c][0] - theirs[c][0]) < 1e-3 for c in mine), checks
print(json.dumps(checks), flush=True)

auc = {name: two_aucs(arctic[name], there[name]) for name in arctic}
b, f = auc["base"], auc["fine-tuned"]
report = {"run": FT, "AUC": {name: {c: interval(v) for c, v in values.items()} for name, values in auc.items()}, "patches": {}}
for name, _ in PATCHES[1:]:
    p = auc[name]
    report["patches"][name] = {c: {"patched - fine-tuned": interval(p[c] - f[c]), "patched - base": interval(p[c] - b[c]),
                                   "R": interval(np.divide(p[c] - f[c], b[c] - f[c], out=np.full(len(p[c]), np.nan), where=b[c] != f[c]))}
                               for c in p}
    print(f"{name:26}", " | ".join(f"{c}: R {v['R'][0]:+.3f} [{v['R'][1]:+.3f}, {v['R'][2]:+.3f}]" for c, v in report["patches"][name].items()), flush=True)
R = lambda name: report["patches"][name]["L2-ARCTIC"]["R"][0]
report["predictions"] = {
    "1. R < 0.5 at the point estimate for every residual patch l <= 16 on L2-ARCTIC": all(R(f"residual after layer {l}") < 0.5 for l in range(1, 17)),
    "2. R for the attention outputs of 9-16 all at once below 0.5 on L2-ARCTIC (point estimate)": R("attention 9-16") < 0.5,
    "3. R for the residual patch l = 24 above 0.5 on L2-ARCTIC (point estimate)": R("residual after layer 24") > 0.5}
report["checks"] = checks
(out / "saa" / "patching.json").write_text(json.dumps(report, indent=1), encoding="utf8")
print(json.dumps(report["predictions"], indent=1), flush=True)
