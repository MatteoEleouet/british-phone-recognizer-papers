# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): every array computation below runs on CUDA; the CPU only reads files.
# GPU-VERIFIED: supervised first run (GPU_VERIFY=1, 2026-12-14) completed under the watchdog; every tensor on CUDA.
"""Context mixing through the whole layer: value zeroing (Mohebbi, Zuidema, Chrupala and Alishahi, EACL 2023) at the positions of
mech_attention_norm.py (METHODOLOGY.md §4.65).

Same utterances, centre frames, recognizers (base and dictionary labels seed 0, both without limit) and speaker resampling as
mech_attention_norm.py (whose shared code is repeated here: that file runs at import). In a layer with input h (before its layer
norm) and attention output y_t = sum_s c_ts + b_O (c_ts: the norm-based contribution of frame s, Kobayashi et al. 2020), zeroing
the value vector of frame s changes the attention output at t by exactly -c_ts, so the layer output at t without s is
g(h_t + y_t - c_ts), with g(u) = u + FFN(final_layer_norm(u)) (transformers' Wav2Vec2EncoderLayerStableLayerNorm). Score of s
for t: 1 - cos(output_t, output_t without s), normalised over s to sum to one; the measure is the share of frames |t - s| > 3.
Also the group score: 1 - cos(output_t, output_t with every frame beyond 3 zeroed at once).

Check before any number: g(h_t + y_t) equals the layer's output at the read frames (largest absolute difference below 1e-3 of the
output's largest value), every layer and utterance.

Usage (run.sh): python mech_value_zeroing.py /data /out   Writes <out>/saa/mech-value-zeroing.json.
"""
import json
import random
import sys
from pathlib import Path

import soundfile as sf
import torch

from gpu_score import log_post, raw_logits, tokens_of, vocab_and_merger
from l2a_positions import l2a_positions
from layer_probe import load_ctc
from saa_common import broad

DEV = "cuda"
BASE = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
UTTERANCES, K, DRAWS = 300, 3, 2000
RUNS = ["base", "k-neutral-cl11-s0"]
MID = list(range(8, 16))  # layers 9-16, from 0

data, out = Path(sys.argv[1]), Path(sys.argv[2])
meta = json.loads((out / "l2a" / "utterances.json").read_text(encoding="utf8"))
utt, can = meta["utterances"], meta["canonical"]
positions = l2a_positions(utt, can, meta["american"])
with_error = sorted(u for u in utt if any(e for _, e in positions[u]) and (out / "l2a" / "wav" / f"{u}.wav").exists())
sample = sorted(random.Random(0).sample(with_error, UTTERANCES))  # the sample of mech_attention.py
assert all(sf.info(str(out / "l2a" / "wav" / f"{u}.wav")).samplerate == 16000 for u in sample), "expected 16 kHz recordings"


@torch.no_grad()
def first_token_centres(lps, readings, names, block=48):
    """For each utterance, the middle frame of each unit's first token under CTC forced alignment (None without frames):
    gpu_score.score's batched recursion and backtrace. A token's frames are contiguous, so the middle of its sorted frames is
    its first frame + count // 2."""
    result = []
    for begin in range(0, len(lps), block):
        idx = list(range(begin, min(begin + block, len(lps))))
        spelled = [tokens_of(readings[i], names) for i in idx]
        B, T = len(idx), max(lps[i].shape[0] for i in idx)
        S = max(2 * len(flat) + 1 for _, flat, _ in spelled)
        J = lps[idx[0]].shape[1]
        ext = torch.full((B, S), J, dtype=torch.long, device=DEV)
        ext_n = torch.zeros(B, dtype=torch.long, device=DEV)
        lens = torch.tensor([lps[i].shape[0] for i in idx], device=DEV)
        lp = torch.full((B, T, J + 1), -torch.inf, dtype=torch.float64, device=DEV)  # column J: -inf, for padded states
        for b, i in enumerate(idx):
            e = [0]
            for t in spelled[b][1]:
                e += [t, 0]
            ext[b, :len(e)] = torch.tensor(e, device=DEV); ext_n[b] = len(e)
            lp[b, :lps[i].shape[0], :J] = lps[i]
        emit = lp.gather(2, ext[:, None, :].expand(B, T, S))  # B x T x S
        prev2 = torch.cat([torch.full((B, 2), -1, device=DEV, dtype=torch.long), ext[:, :-2]], 1)
        can_skip = (torch.arange(S, device=DEV)[None] >= 2) & (ext != 0) & (ext != J) & (ext != prev2)
        dp = torch.full((B, S), -torch.inf, dtype=torch.float64, device=DEV)
        dp[:, 0] = emit[:, 0, 0]; dp[:, 1] = emit[:, 0, 1]
        end = dp.clone()
        bp = torch.zeros((T, B, S), dtype=torch.int8, device=DEV)
        ninf = torch.full((B, 1), -torch.inf, dtype=torch.float64, device=DEV)
        for t in range(1, T):
            step = torch.cat([ninf, dp[:, :-1]], 1)
            skip = torch.where(can_skip, torch.cat([ninf, ninf, dp[:, :-2]], 1), -torch.inf)
            best = torch.stack([dp, step, skip])
            arg = best.argmax(0)  # the first maximum, as numpy's argmax
            dp = best.gather(0, arg[None])[0] + emit[:, t]
            bp[t] = arg.to(torch.int8)
            end = torch.where((lens - 1 == t)[:, None], dp, end)
        rows = torch.arange(B, device=DEV)
        s = torch.where(end[rows, ext_n - 1] >= end[rows, ext_n - 2], ext_n - 1, ext_n - 2)
        n_tok = S // 2
        count = torch.zeros((B, n_tok), dtype=torch.long, device=DEV)
        start = torch.zeros((B, n_tok), dtype=torch.long, device=DEV)
        for t in range(T - 1, -1, -1):
            active = t <= lens - 1
            on = active & (s % 2 == 1)
            b, k_tok = rows[on], s[on] // 2
            count.index_put_((b, k_tok), torch.ones_like(k_tok), accumulate=True)
            start.index_put_((b, k_tok), torch.full_like(k_tok, t))  # t falls: the last write is the first frame
            s = torch.where(active, s - bp[t, rows, s].long(), s)
        centre, count = (start + count // 2).tolist(), count.tolist()
        for b in range(B):
            first = {}
            for j, o in enumerate(spelled[b][2]):
                first.setdefault(o, j)
            result.append({k: (centre[b][j] if count[b][j] else None) for k, j in first.items()})
    return result

_, _, merge = vocab_and_merger(data, out, "base")
lps = [merge(log_post(raw_logits(out / "logits" / "base" / "l2a" / f"{uid}.bin"))) for uid in sample]
centres = first_token_centres(lps, [[broad(u) for u in can[utt[uid]["utt"]]] for uid in sample], merge.names)
places = {uid: lp.shape[0] for uid, lp in zip(sample, lps)}
del lps

items = []  # (speaker, error, utterance index, centre frame)
for i, uid in enumerate(sample):
    for k, e in positions[uid]:
        if centres[i].get(k) is not None:
            items.append((uid.split("_")[0], bool(e), i, centres[i][k]))
print(len(sample), "utterances,", len(items), "positions,", sum(e for _, e, _, _ in items), "wrong", flush=True)
by_utt = {}
for j, (_, _, i, c) in enumerate(items):
    by_utt.setdefault(i, []).append((j, c))


def load_wav(path):
    wav = torch.as_tensor(sf.read(path, dtype="float32")[0], device=DEV)
    if wav.ndim > 1:
        wav = wav.mean(1)
    return (wav - wav.mean()) / torch.sqrt(wav.var(unbiased=False) + 1e-7)


store, worst = {}, {}
for name in RUNS:
    source = BASE if name == "base" else out / "asr" / "runs" / name / "ckpt-best"
    model = load_ctc(source, attn_implementation="eager").to(DEV).eval()
    layers = model.wav2vec2.encoder.layers
    seen = {}

    def keep(index):
        def pre(module, args, kwargs):
            seen[index] = [args[0] if args else kwargs["hidden_states"]]

        def post(module, args, kwargs, output):
            seen[index].append(output[0])
        return pre, post
    for n, layer in enumerate(layers):
        pre, post = keep(n)
        layer.register_forward_pre_hook(pre, with_kwargs=True)  # the layer's input h and its output
        layer.register_forward_hook(post, with_kwargs=True)
    share = torch.zeros((len(items), 24), device=DEV, dtype=torch.float64)
    group = torch.zeros((len(items), 24), device=DEV, dtype=torch.float64)
    check = torch.zeros((), device=DEV)
    with torch.no_grad():
        for i, uid in enumerate(sample):
            if i not in by_utt:
                continue
            o = model(load_wav(out / "l2a" / "wav" / f"{uid}.wav")[None], output_attentions=True)
            assert o.logits.shape[1] == places[uid], (uid, o.logits.shape, places[uid])
            T = o.logits.shape[1]
            js = torch.tensor([j for j, _ in by_utt[i]], device=DEV)
            cs = torch.tensor([c for _, c in by_utt[i]], device=DEV)
            far = ((cs[:, None] - torch.arange(T, device=DEV)[None, :]).abs() > K).double()  # positions x T
            for n, layer in enumerate(layers):
                att, ln, ff, ln1 = layer.attention, layer.final_layer_norm, layer.feed_forward, layer.layer_norm
                h, out_layer = seen[n][0][0].double(), seen[n][1][0].double()  # T x D: the layer's input and output
                x = torch.nn.functional.layer_norm(h, ln1.normalized_shape, ln1.weight.double(), ln1.bias.double(), ln1.eps)
                A = o.attentions[n][0].double()  # heads x T x T
                H, hd = att.num_heads, att.head_dim
                v = (x @ att.v_proj.weight.double().T + att.v_proj.bias.double()).view(T, H, hd).transpose(0, 1)
                Wo = att.out_proj.weight.double().view(-1, H, hd).permute(1, 2, 0)
                c = torch.einsum("hpt,htd->ptd", A[:, cs, :], torch.bmm(v, Wo))  # P x T x D
                y = c.sum(1) + att.out_proj.bias.double()  # the attention output at the read frames

                def rest(u):  # g(u) = u + FFN(final_layer_norm(u)), in float64
                    z = torch.nn.functional.layer_norm(u, ln.normalized_shape, ln.weight.double(), ln.bias.double(), ln.eps)
                    z = ff.intermediate_act_fn(z @ ff.intermediate_dense.weight.double().T + ff.intermediate_dense.bias.double())
                    return u + z @ ff.output_dense.weight.double().T + ff.output_dense.bias.double()
                whole = rest(h[cs] + y)  # P x D
                check = torch.maximum(check, ((whole - out_layer[cs]).abs().max() / out_layer[cs].abs().max()).float())
                without = rest((h[cs] + y)[:, None, :] - c)  # P x T x D: the output at t with frame s's value zeroed
                d = 1 - torch.nn.functional.cosine_similarity(without, whole[:, None, :], dim=-1)  # P x T
                share[js, n] = (d * far).sum(1) / d.sum(1)
                beyond = rest(h[cs] + y - (c * far[..., None]).sum(1))
                group[js, n] = 1 - torch.nn.functional.cosine_similarity(beyond, whole, dim=-1)
            seen.clear()
    check = float(check)
    assert check < 1e-3, f"{name}: g(h + y) does not rebuild the layer output ({check:.2e})"
    worst[name] = check
    store[name] = (share, group)
    del model
    torch.cuda.empty_cache()
    print(name, "rebuilt within", f"{check:.1e};", "layers 9-16, value-zeroing share beyond 3:", [round(float(share[:, l].mean()), 3) for l in MID],
          "group:", [round(float(group[:, l].mean()), 4) for l in MID], flush=True)

# Resampling on the GPU: 2000 draws of the 24 speakers (multinomial counts, seed 0), each position weighted by its speaker's count.
speakers = sorted({s for s, _, _, _ in items})
owner = torch.tensor([speakers.index(s) for s, _, _, _ in items], device=DEV)
wrong = torch.tensor([e for _, e, _, _ in items], device=DEV, dtype=torch.float64)
gen = torch.Generator(device=DEV).manual_seed(0)
picks = torch.randint(len(speakers), (DRAWS, len(speakers)), generator=gen, device=DEV)
counts = torch.zeros(DRAWS, len(speakers), device=DEV, dtype=torch.float64).scatter_add_(1, picks, torch.ones_like(picks, dtype=torch.float64))
weights = torch.cat([torch.ones(1, len(speakers), device=DEV, dtype=torch.float64), counts])[:, owner]  # draws x positions


def with_mid(values):
    """positions x 24 -> positions x 25: the 24 layers, then the mean over layers 9-16."""
    return torch.cat([values, values[:, MID].mean(1, keepdim=True)], 1)


def summary(m):
    lo, hi = torch.quantile(m[1:], torch.tensor([0.025, 0.975], device=DEV, dtype=m.dtype), dim=0)
    return [[round(float(a), 4), round(float(b), 4), round(float(c), 4)] for a, b, c in zip(m[0].tolist(), lo.tolist(), hi.tolist())]


def mean_iv(values, mask):
    w = weights * mask
    return summary((w @ values) / w.sum(1, keepdim=True))


def gap_iv(values, a, b):
    wa, wb = weights * a, weights * b
    return summary((wa @ values) / wa.sum(1, keepdim=True) - (wb @ values) / wb.sum(1, keepdim=True))




everyone = torch.ones(len(items), device=DEV, dtype=torch.float64)
result = {}
for name, (share, group) in store.items():
    share, group = with_mid(share), with_mid(group)
    result[name] = {"value-zeroing share beyond 3 frames": mean_iv(share, everyone), "group score beyond 3 frames": mean_iv(group, everyone),
                    "wrong - right, value-zeroing share beyond 3 frames": gap_iv(share, wrong, 1 - wrong)}
ft = RUNS[1]
result[ft]["value-zeroing share beyond 3 frames, minus base"] = mean_iv(with_mid(store[ft][0] - store["base"][0]), everyone)
result[ft]["group score beyond 3 frames, minus base"] = mean_iv(with_mid(store[ft][1] - store["base"][1]), everyone)
result["setting"] = {"utterances": len(sample), "positions": len(items), "wrong": int(wrong.sum().item()), "speakers": len(speakers),
                     "window": K, "draws": DRAWS, "rebuilt, largest relative difference": worst,
                     "note": "index 0-23: layers 1-24; index 24: mean over layers 9-16. Value zeroing (Mohebbi et al. 2023): "
                             "1 - cos of the layer output at t with frame s's value vector zeroed, normalised over s"}
(out / "saa").mkdir(exist_ok=True)
(out / "saa" / "mech-value-zeroing.json").write_text(json.dumps(result), encoding="utf8")
print("written", out / "saa" / "mech-value-zeroing.json", flush=True)
