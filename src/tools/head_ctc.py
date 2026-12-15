# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: the frozen base, the head, CTC and the validation PER (gpu_score.edit_distances) on CUDA; supervised run 2026-12-14.
"""The paper's distilled head trained directly on TIMIT's hand labels (METHODOLOGY.md §4.68): no second encoder.

second_head.py's « tf » head unchanged (a learned softmax mixture of the frozen base's 25 hidden states, narrowed to 384, two
transformer layers), its output layer over the base's vocabulary, trained with CTC on the label-only control's `timithand` set
(TIMIT's hand transcriptions in the base's symbols, asr/timithand_labels.json, audio-timithand-train.npz) instead of the KL to the
TIMIT recognizer's posteriors. The distilled head's budget: 9 608 steps of 16 utterances of near lengths, AdamW at 1e-3 (1e-2 for the
mixture weights), one-cycle schedule (5 % warm-up, linear decay), seed 0, the final weights kept. CTC loss divided by the number of
labels, as finetune.py. The validation CTC loss and greedy PER on audio-timithand-val are logged 8 times, for the record.

Usage (run.sh): python head_ctc.py /data /out <name, e.g. hc-timithand> [steps, default 9608]
Writes <out>/asr/heads2/<name>.safetensors and <name>.log.jsonl, then the head's outputs in logits.py's format under
<out>/logits/<name>-tf/{saa,l2a,saa-others}/, vocabulary as x-xlsr-timithand-s0's. Weights trained on TIMIT stay internal.
"""
import json
import math
import random
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file, save_file
from scipy.signal import resample_poly

from gpu_score import edit_distances
from layer_probe import load_ctc
from saa_common import output_path

data, out, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
STEPS = int(sys.argv[4]) if len(sys.argv) > 4 else 9608  # the distilled head's: 8 passes over 19 204 utterances in batches of 16
BATCH = 16
torch.manual_seed(0); random.seed(0)
base = load_ctc("facebook/wav2vec2-xlsr-53-espeak-cv-ft").to("cuda").eval()
V, H, L = base.config.vocab_size, base.config.hidden_size, base.config.num_hidden_layers


class Narrow(torch.nn.Module):  # second_head.py's
    def __init__(self):
        super().__init__()
        self.down = torch.nn.Linear(H, 384)
        self.layers = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(384, 6, 1536, dropout=0.1, batch_first=True, norm_first=True), 2)

    def forward(self, x, pad):
        return self.layers(self.down(x), src_key_padding_mask=pad)


class Mix(torch.nn.Module):  # second_head.py's, with its Narrow body
    def __init__(self):
        super().__init__()
        self.weights = torch.nn.Parameter(torch.zeros(L + 1))
        self.body = Narrow()
        self.out = torch.nn.Linear(384, V)

    def forward(self, layers, pad):
        x = torch.einsum("l,lbth->bth", torch.softmax(self.weights, 0), layers)
        return self.out(self.body(x, pad))


head = Mix().to("cuda")


def padded(wavs):
    n = max(map(len, wavs))
    x, mask = np.zeros((len(wavs), n), np.float32), np.zeros((len(wavs), n), np.int64)
    for i, w in enumerate(wavs):
        x[i, :len(w)] = w; mask[i, :len(w)] = 1
    return torch.from_numpy(x).to("cuda", non_blocking=True), torch.from_numpy(mask).to("cuda", non_blocking=True)


def hear(x, mask):
    """second_head.py's: the base's hidden layers in the output layer's space ([L + 1, B, T, H]) and the padding ([B, T])."""
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        hs = base.wav2vec2(x, attention_mask=mask, output_hidden_states=True).hidden_states
        norm = base.wav2vec2.encoder.layer_norm
        layers = torch.stack([norm(h) for h in hs[:-1]] + [hs[-1]], 0).float()
    frames = base._get_feat_extract_output_lengths(mask.sum(1))
    return layers, torch.arange(layers.shape[2], device="cuda")[None] >= frames[:, None]


by_id = {l["id"]: l["ids"] for l in json.loads((out / "asr" / "timithand_labels.json").read_text(encoding="utf8"))}


def stored(split):
    z = np.load(out / "asr" / f"audio-timithand-{split}.npz", allow_pickle=False)
    flat, off, keys = z["audio"], z["offsets"], [str(k) for k in z["keys"]]
    rows = []
    for i, k in enumerate(keys):
        ids = by_id.get(k, by_id.get(k.split("/")[-1]))
        if ids:
            rows.append((flat, off, i, np.array(ids, dtype="int64")))
    return rows


def audio(item):  # the stores are already normalised (finetune.py's cached_audio); second_head.py normalises again, as here
    flat, off, i, _ = item
    w = flat[off[i]:off[i + 1]].astype(np.float32)
    return (w - w.mean()) / np.sqrt(w.var() + 1e-7)


train, val = stored("train"), stored("val")
print(len(train), "training utterances,", len(val), "validation;", STEPS, "steps of", BATCH, flush=True)
params = [{"params": [p for n, p in head.named_parameters() if n != "weights"], "lr": 1e-3}, {"params": [head.weights], "lr": 1e-2}]
opt = torch.optim.AdamW(params, weight_decay=0.0)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in params], total_steps=STEPS, pct_start=0.05, anneal_strategy="linear")


def batches(items):
    """second_head.py's: batches of near lengths, in a random order (sorted inside random pools of 50 batches)."""
    items = random.sample(items, len(items)); res = []
    for i in range(0, len(items), 50 * BATCH):
        pool = sorted(items[i:i + 50 * BATCH], key=lambda it: it[1][it[2] + 1] - it[1][it[2]])
        res += [pool[j:j + BATCH] for j in range(0, len(pool), BATCH)]
    return random.sample(res, len(res))


def heard(groups):
    with ThreadPoolExecutor(4) as ahead:
        jobs = [ahead.submit(lambda g: [audio(it) for it in g], g) for g in groups[:8]]
        for i, g in enumerate(groups):
            if i + 8 < len(groups):
                jobs.append(ahead.submit(lambda g: [audio(it) for it in g], groups[i + 8]))
            x, mask = padded(jobs[i].result()); jobs[i] = None
            layers, pad = hear(x, mask)
            yield g, layers, pad


def ctc(g, layers, pad):
    """CTC per utterance, divided by its number of labels ([B]), and the log posteriors."""
    lp = torch.log_softmax(head(layers, pad).float(), -1)
    lens = (~pad).sum(1)
    targets = torch.cat([torch.as_tensor(it[3], device="cuda") for it in g])
    tl = torch.as_tensor([len(it[3]) for it in g], device="cuda")
    loss = torch.nn.functional.ctc_loss(lp.transpose(0, 1), targets, lens, tl, blank=0, reduction="none", zero_infinity=True)
    return loss / tl, lp, lens


log = out / "asr" / "heads2"; log.mkdir(parents=True, exist_ok=True)


def validate():
    head.eval(); tot, hyps, refs = 0.0, [], []
    with torch.no_grad():
        for g, layers, pad in heard([val[i:i + BATCH] for i in range(0, len(val), BATCH)]):
            loss, lp, lens = ctc(g, layers, pad)
            tot += float(loss.sum())
            best = lp.argmax(-1)
            for b, it in enumerate(g):
                s = best[b, :lens[b]]
                keep = torch.ones_like(s, dtype=torch.bool); keep[1:] = s[1:] != s[:-1]
                hyps.append(s[keep & (s != 0)].tolist()); refs.append(it[3].tolist())
    head.train()
    errors = float(edit_distances(hyps, refs).sum())
    return {"val_loss": round(tot / len(val), 4), "val_per": round(errors / sum(len(r) for r in refs), 5)}


weights = log / f"{name}.safetensors"
if weights.exists():
    head.load_state_dict(load_file(weights)); STEPS = 0
else:
    print("before:", validate(), flush=True)
step, every = 0, math.ceil(STEPS / 8)
while step < STEPS:
    for g, layers, pad in heard(batches(train)):
        opt.zero_grad()
        loss, _, _ = ctc(g, layers, pad)
        loss.mean().backward()
        opt.step(); sched.step(); step += 1
        if step % every == 0 or step == STEPS:
            res = {"step": step, **validate()}
            print(res, flush=True)
            (log / f"{name}.log.jsonl").open("a", encoding="utf8").write(json.dumps(res) + "\n")
        if step == STEPS:
            break
if STEPS:
    save_file({n: p.detach().cpu().contiguous() for n, p in head.state_dict().items()}, weights)
print("layer weights:", [round(float(x), 3) for x in torch.softmax(head.weights, 0)], flush=True)

# Outputs on the test corpora, in logits.py's format, with x-xlsr-timithand-s0's vocabulary file.
head.eval()
vocab = (out / "logits" / "x-xlsr-timithand-s0" / "vocab.json").read_text(encoding="utf8")
paths = [p for c in ("saa", "l2a", "saa-others") for p in sorted((out / c / "wav").glob("*.wav"))]
done = 0
for p in paths:
    target = output_path(data, out / "logits" / f"{name}-tf", p)
    if target.exists():
        continue
    wav, sr = sf.read(p, dtype="float32")
    wav = wav.mean(axis=1) if wav.ndim > 1 else wav
    if sr != 16000:
        g = math.gcd(sr, 16000)
        wav = resample_poly(wav, 16000 // g, sr // g).astype("float32")
    if len(wav) < 1600:
        continue
    layers, pad = hear(*padded([(wav - wav.mean()) / np.sqrt(wav.var() + 1e-7)]))
    with torch.no_grad():
        logits = head(layers, pad)[0].float().cpu().numpy().astype("float32")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(struct.pack("<II", *logits.shape) + logits.tobytes())
    done += 1
(out / "logits" / f"{name}-tf" / "vocab.json").write_text(vocab, encoding="utf8")
print(name, "outputs written:", done, flush=True)
