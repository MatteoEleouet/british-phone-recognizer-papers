# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED
"""How far each layer's attention reaches from a learner's sound (paper_mech, a descriptive figure; attention weights are
not a faithful account of what a model uses, so this only describes them).

For a fixed sample of L2-ARCTIC utterances, at the centre frame of each scored consonant (core_eval.py's positions,
placed by the base's CTC alignment as unit_scores does), the attention row of every layer, averaged over heads: its
profile over offsets -R..R frames, the share of its mass more than 3 frames away (outside the window of §4.43) and its
mean distance in frames. Recognizers: the base, the dictionary-label run (seed 0), that run read with layers 9-16
limited to 3 frames (@a3-9-16), and the run trained with that limit, read with it.

On the GPU: the CTC forced alignment of the base's stored outputs (gpu_score.frame_tokens, saa_common.viterbi's recursion; the
centre is the middle frame of each unit's first token), the attention rows and their summaries, and the resampling of the 24
speakers (2000 draws of numpy's generator, seed 0, as before, applied as weights).

Usage (run.sh): python mech_attention.py /data /out
Writes <out>/saa/mech-attention.json (summaries with 95 % intervals over 2000 draws of the 24 speakers) and
<out>/saa/mech-attention.npz (every position's numbers).
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from gpu_score import frame_tokens, log_post, raw_logits, tokens_of, vocab_and_merger
from l2a_positions import l2a_positions
from layer_probe import limit_attention, load_ctc
from saa_common import broad

DEV = "cuda"
BASE = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
UTTERANCES, R, K, DRAWS = 300, 20, 3, 2000
RUNS = ["base", "k-neutral-cl11-s0", "k-neutral-cl11-s0@a3-9-16", "k-plain-a3m-cl11-s0@a3-9-16"]

data, out = Path(sys.argv[1]), Path(sys.argv[2])
meta = json.loads((out / "l2a" / "utterances.json").read_text(encoding="utf8"))
utt, can = meta["utterances"], meta["canonical"]
positions = l2a_positions(utt, can, meta["american"])
with_error = sorted(u for u in utt if any(e for _, e in positions[u]) and (out / "l2a" / "wav" / f"{u}.wav").exists())
sample = sorted(random.Random(0).sample(with_error, UTTERANCES))
assert all(sf.info(str(out / "l2a" / "wav" / f"{u}.wav")).samplerate == 16000 for u in sample), "expected 16 kHz recordings"


def centres():
    """For each utterance of the sample, the centre frame of each scored unit (the middle frame of its first token under the
    forced alignment of the base's stored, merged outputs; None without frames), and its number of frames."""
    _, blank, merge = vocab_and_merger(data, out, "base")
    lps = [merge(log_post(raw_logits(out / "logits" / "base" / "l2a" / f"{uid}.bin"))) for uid in sample]
    spelled = [tokens_of([broad(u) for u in can[utt[uid]["utt"]]], merge.names) for uid in sample]
    owners = frame_tokens(lps, [flat for _, flat, _ in spelled])
    result = []
    for (_, flat, owner), aligned, uid in zip(spelled, owners, sample):
        n_tok = len(flat)
        on = aligned >= 0
        tok, frame = aligned[on], torch.nonzero(on)[:, 0]
        count = torch.zeros(n_tok, dtype=torch.long, device=DEV).index_add_(0, tok, torch.ones_like(tok))
        first = torch.full((n_tok,), len(aligned), dtype=torch.long, device=DEV).scatter_reduce_(0, tok, frame, "amin")
        middle = (first + count // 2).tolist()  # a token's frames are contiguous: the middle of its sorted frames
        count = count.tolist()
        first_token = {}
        for j, k in enumerate(owner):
            first_token.setdefault(k, j)
        result.append(({k: (middle[first_token[k]] if k in first_token and count[first_token[k]] else None) for k, _ in positions[uid]}, len(aligned)))
    return result


def load_wav(path):
    wav = torch.as_tensor(sf.read(path, dtype="float32")[0], device=DEV)
    if wav.ndim > 1:
        wav = wav.mean(1)
    return (wav - wav.mean()) / torch.sqrt(wav.var(unbiased=False) + 1e-7)


def model_of(name):
    run, _, suffix = name.partition("@")
    source = BASE if run == "base" else out / "asr" / "runs" / run / "ckpt-best"
    model = load_ctc(source, attn_implementation="eager").to(DEV).eval()
    if suffix:
        k, first, last = map(int, suffix[1:].split("-"))
        limit_attention(model.wav2vec2.encoder, k, first, last)
    return model


items = []  # (speaker, error, utterance index, centre frame)
places = {}
for i, (uid, (c, frames)) in enumerate(zip(sample, centres())):
    places[uid] = frames
    for k, e in positions[uid]:
        if c[k] is not None:
            items.append((uid.split("_")[0], bool(e), i, c[k]))
print(len(sample), "utterances,", len(items), "positions,", sum(e for _, e, _, _ in items), "wrong", flush=True)

offsets = torch.arange(-R, R + 1, device=DEV)
by_utt = {}
for j, (_, _, i, c) in enumerate(items):
    by_utt.setdefault(i, []).append((j, c))
store = {}
for name in RUNS:
    model = model_of(name)
    profile = torch.full((len(items), 24, 2 * R + 1), torch.nan, dtype=torch.float32, device=DEV)
    beyond = torch.zeros((len(items), 24), dtype=torch.float32, device=DEV)
    reach = torch.zeros((len(items), 24), dtype=torch.float32, device=DEV)
    with torch.no_grad():
        for i, uid in enumerate(sample):
            if i not in by_utt:
                continue
            o = model(load_wav(out / "l2a" / "wav" / f"{uid}.wav")[None], output_attentions=True)
            assert o.logits.shape[1] == places[uid], (uid, o.logits.shape, places[uid])
            att = torch.stack([a[0].float().mean(0) for a in o.attentions])  # layers x T x T, head mean
            T = att.shape[1]
            js = torch.tensor([j for j, _ in by_utt[i]], device=DEV)
            cs = torch.tensor([c for _, c in by_utt[i]], device=DEV)
            rows = att[:, cs].transpose(0, 1)  # positions x layers x T
            dist = (cs[:, None] - torch.arange(T, device=DEV)[None]).abs()  # positions x T
            beyond[js] = (rows * (dist > K)[:, None]).sum(-1)
            reach[js] = (rows * dist[:, None]).sum(-1)
            at = cs[:, None] + offsets[None]  # positions x offsets
            inside = (at >= 0) & (at < T)
            window = rows.gather(2, at.clamp(0, T - 1)[:, None].expand(-1, 24, -1))
            profile[js] = torch.where(inside[:, None], window, torch.nan)
    store[name] = (profile, beyond, reach)
    del model
    torch.cuda.empty_cache()
    print(name, "share beyond 3 frames, layers 1, 6, 12, 18, 24:", [round(float(beyond[:, l].mean()), 3) for l in (0, 5, 11, 17, 23)], flush=True)

speakers = sorted({s for s, _, _, _ in items})
owner = np.array([speakers.index(s) for s, _, _, _ in items])
wrong_host = np.array([e for _, e, _, _ in items])
wrong = torch.as_tensor(wrong_host, device=DEV)
rng = np.random.default_rng(0)
draws = np.concatenate([np.ones((1, len(speakers))), rng.multinomial(len(speakers), np.full(len(speakers), 1 / len(speakers)), DRAWS)])  # index generation
weights = torch.as_tensor(draws, dtype=torch.float64, device=DEV)[:, torch.as_tensor(owner, device=DEV)]  # draws x positions
QUANTILES = torch.tensor([0.025, 0.975], dtype=torch.float64, device=DEV)


def summary(m):
    lo, hi = torch.quantile(m[1:], QUANTILES, dim=0)
    return [[round(a, 4), round(b, 4), round(c, 4)] for a, b, c in zip(m[0].tolist(), lo.tolist(), hi.tolist())]


def mean_iv(values, mask):
    """Mean over the positions in mask (values positions x layers) under every draw of speakers: estimate and interval."""
    w = weights * mask
    return summary((w @ values.double()) / w.sum(1, keepdim=True))  # draws x layers


def gap_iv(values, a, b):
    """Mean over the positions in a minus mean over those in b, under the same draws of speakers."""
    wa, wb = weights * a, weights * b
    return summary((wa @ values.double()) / wa.sum(1, keepdim=True) - (wb @ values.double()) / wb.sum(1, keepdim=True))


everyone = torch.ones(len(items), dtype=torch.bool, device=DEV)
masks = (("all", everyone), ("wrong", wrong), ("right", ~wrong))
result = {}
for name, (profile, beyond, reach) in store.items():
    result[name] = {}
    for label, mask in masks:
        result[name][label] = {"share beyond 3 frames": mean_iv(beyond, mask), "mean distance (frames)": mean_iv(reach, mask),
                               "profile": torch.round(torch.nanmean(profile[mask], 0), decimals=5).tolist()}
for name in RUNS[1:]:
    for label, mask in masks:
        result[name][label]["share beyond 3 frames, minus base"] = mean_iv(store[name][1] - store["base"][1], mask)
for name in RUNS:
    result[name]["wrong - right, share beyond 3 frames"] = gap_iv(store[name][1], wrong, ~wrong)
result["setting"] = {"utterances": len(sample), "positions": len(items), "wrong": int(wrong_host.sum()), "speakers": len(speakers),
                     "offsets": offsets.tolist(), "window": K, "draws": DRAWS,
                     "note": "attention rows at the centre frame of each scored consonant, mean over heads; layers 1-24"}
(out / "saa").mkdir(exist_ok=True)
(out / "saa" / "mech-attention.json").write_text(json.dumps(result), encoding="utf8")
np.savez_compressed(out / "saa" / "mech-attention.npz", owner=owner, wrong=wrong_host,
                    **{f"{n}|{k}": a.cpu().numpy() for n, arrs in store.items() for k, a in zip(("profile", "beyond", "reach"), arrs)})
print("written", out / "saa" / "mech-attention.json", flush=True)
