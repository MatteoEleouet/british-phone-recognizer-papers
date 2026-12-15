# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""A second opinion without a second recognizer (METHODOLOGY.md §4.37): small output heads on the frozen base encoder,
taught to give the frame posteriors of a recognizer trained on TIMIT's hand labels (distillation: Hinton et al. 2015),
from speech alone. No transcription is read: British natives (the 10.9 h set) and the 12 training learners of §4.32
(their 60 left-out sentences excluded). The base's own outputs do not move: the encoder is frozen.

Three heads, trained in the same pass (the two frozen recognizers run once per utterance):
  linear  a linear layer on the last hidden layer, where the base's own output layer reads
  mix     a linear layer on a learned softmax-weighted sum of every hidden layer (SUPERB, Yang et al. 2021)
  tf      that sum, narrowed to 384, through two transformer layers (3.9 M parameters)
Loss: KL(teacher ‖ head) per frame over the teacher's vocabulary, blank included; the two recognizers share the frame grid.

Usage (run_free.sh): python second_head.py /data /out <prefix> <teacher's name under logits/> <teacher's hub id> [epochs, default 3]
Writes <out>/asr/heads2/<prefix>.safetensors and log, then the heads' outputs on the two test corpora in logits.py's
format: <out>/logits/<prefix>-{linear,mix,tf}/{saa,l2a}/ with the teacher's vocabulary. When the weights are there, nothing
is trained: with ALL=<head> the named head's outputs are written for everything the app bench reads (logits.py's list).
SETS=<store>,… trains on other audio stores of <out>/asr (audio-<store>.npz) than the default two.
"""
import json
import math
import os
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
from transformers import AutoModelForCTC

from layer_probe import load_ctc
from saa_common import evaluation_paths, output_path

data, out, prefix, teacher_name, teacher_id = Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:6]
EPOCHS = int(sys.argv[6]) if len(sys.argv) > 6 else 3
BATCH = 16  # utterances of near lengths per step, padded with an attention mask (the test corpora are read one at a time)
torch.manual_seed(0); random.seed(0)
base = load_ctc("facebook/wav2vec2-xlsr-53-espeak-cv-ft").to("cuda").eval()
teacher = AutoModelForCTC.from_pretrained(teacher_id).to("cuda").eval()
V, H, L = teacher.config.vocab_size, base.config.hidden_size, base.config.num_hidden_layers


class Mix(torch.nn.Module):
    def __init__(self, width, body=None):
        super().__init__()
        self.weights = torch.nn.Parameter(torch.zeros(L + 1))  # uniform at the start
        self.body = body or torch.nn.Identity()
        self.out = torch.nn.Linear(width, V)

    def forward(self, layers, pad):  # [L + 1, B, T, H]
        x = torch.einsum("l,lbth->bth", torch.softmax(self.weights, 0), layers)
        return self.out(self.body(x, pad) if isinstance(self.body, Narrow) else x)


class Narrow(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.down = torch.nn.Linear(H, 384)
        self.layers = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(384, 6, 1536, dropout=0.1, batch_first=True, norm_first=True), 2)

    def forward(self, x, pad):
        return self.layers(self.down(x), src_key_padding_mask=pad)


heads = {"linear": torch.nn.Linear(H, V), "mix": Mix(H), "tf": Mix(384, Narrow())}
for h in heads.values():
    h.to("cuda")


def padded(wavs):
    """[B, samples] and its attention mask, on the GPU."""
    n = max(map(len, wavs))
    x, mask = np.zeros((len(wavs), n), np.float32), np.zeros((len(wavs), n), np.int64)
    for i, w in enumerate(wavs):
        x[i, :len(w)] = w; mask[i, :len(w)] = 1
    return torch.from_numpy(x).to("cuda", non_blocking=True), torch.from_numpy(mask).to("cuda", non_blocking=True)


def hear(x, mask):
    """The base's hidden layers, each in the output layer's space ([L + 1, B, T, H]), and the padding ([B, T])."""
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        hs = base.wav2vec2(x, attention_mask=mask, output_hidden_states=True).hidden_states
        norm = base.wav2vec2.encoder.layer_norm  # the stable-layer-norm encoder applies it after the last block only
        layers = torch.stack([norm(h) for h in hs[:-1]] + [hs[-1]], 0).float()
    frames = base._get_feat_extract_output_lengths(mask.sum(1))
    return layers, torch.arange(layers.shape[2], device="cuda")[None] >= frames[:, None]


known = {}  # the teacher's log posteriors of every utterance, kept from its first hearing on (44 numbers a frame)


def answers(items, x, mask, T):
    if any(it[:2] not in known for it in items):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            y = torch.log_softmax(teacher(x, attention_mask=mask).logits.float(), -1)
        for it, p, n in zip(items, y, teacher._get_feat_extract_output_lengths(mask.sum(1)).tolist()):
            known[it[:2]] = p[:n].half().cpu()
    target = torch.zeros(len(items), T, V)
    for i, it in enumerate(items):
        target[i, :len(known[it[:2]])] = known[it[:2]]
    return target.to("cuda")


def run(k, layers, pad):
    return heads[k](layers[-1]) if k == "linear" else heads[k](layers, pad)


def stored(name):
    z = np.load(out / "asr" / f"audio-{name}.npz", allow_pickle=False)
    flat, off = z["audio"], z["offsets"]
    return [(name, i, flat, off) for i in range(len(off) - 1)]


def audio(item):
    _, i, flat, off = item
    w = flat[off[i]:off[i + 1]].astype(np.float32)
    return (w - w.mean()) / np.sqrt(w.var() + 1e-7)


train = [it for name in os.environ.get("SETS", "cl11-train,l2a12-train").split(",") for it in stored(name)]  # SETS: other audio stores
val = {"natives": stored("cl11-val")[:300], "learners": stored("l2a12-val")}
params = [{"params": [p for n, p in h.named_parameters() if n != "weights"], "lr": 1e-3} for h in heads.values()]
params += [{"params": [h.weights], "lr": 1e-2} for h in heads.values() if isinstance(h, Mix)]
opt = torch.optim.AdamW(params, weight_decay=0.0)
steps = EPOCHS * math.ceil(len(train) / BATCH)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in params], total_steps=steps, pct_start=0.05, anneal_strategy="linear")


def kl(k, layers, pad, target):
    """KL(teacher ‖ head), averaged over each utterance's frames ([B])."""
    d = (target.exp() * (target - torch.log_softmax(run(k, layers, pad), -1))).sum(-1).masked_fill(pad, 0)
    return d.sum(1) / (~pad).sum(1)


def batches(items):
    """Batches of near lengths, in a random order: sorted inside random pools of 50 batches."""
    items = random.sample(items, len(items)); res = []
    for i in range(0, len(items), 50 * BATCH):
        pool = sorted(items[i:i + 50 * BATCH], key=lambda it: it[3][it[1] + 1] - it[3][it[1]])
        res += [pool[j:j + BATCH] for j in range(0, len(pool), BATCH)]
    return random.sample(res, len(res))


def heard(groups):
    """Each batch with its padded audio, prepared ahead on other threads."""
    with ThreadPoolExecutor(4) as ahead:
        jobs = [ahead.submit(lambda g: [audio(it) for it in g], g) for g in groups[:8]]
        for i, g in enumerate(groups):
            if i + 8 < len(groups):
                jobs.append(ahead.submit(lambda g: [audio(it) for it in g], groups[i + 8]))
            x, mask = padded(jobs[i].result()); jobs[i] = None
            layers, pad = hear(x, mask)
            yield layers, pad, answers(g, x, mask, layers.shape[2])


log = (out / "asr" / "heads2"); log.mkdir(parents=True, exist_ok=True)


def validate():
    for h in heads.values():
        h.eval()
    res = {}
    with torch.no_grad():
        for name, items in val.items():
            tot = {k: 0.0 for k in heads}
            for layers, pad, target in heard([items[i:i + BATCH] for i in range(0, len(items), BATCH)]):
                for k in heads:
                    tot[k] += float(kl(k, layers, pad, target).sum())
            res[name] = {k: round(v / len(items), 4) for k, v in tot.items()}
    for h in heads.values():
        h.train()
    return res


weights = log / f"{prefix}.safetensors"
if weights.exists():
    saved = load_file(weights)
    for k, h in heads.items():
        h.load_state_dict({n[len(k) + 1:]: p for n, p in saved.items() if n.startswith(k + ".")})
    EPOCHS = 0
else:
    print(len(train), "training utterances,", steps, "steps; before:", validate(), flush=True)
step = 0
for epoch in range(EPOCHS):
    for layers, pad, target in heard(batches(train)):
        opt.zero_grad()
        sum(kl(k, layers, pad, target).mean() for k in heads).backward()
        opt.step(); sched.step(); step += 1
        if step % 200 == 0:
            print("step", step, "of", steps, flush=True)
    res = validate()
    print("epoch", epoch + 1, res, flush=True)
    (log / f"{prefix}.log.jsonl").open("a", encoding="utf8").write(json.dumps({"epoch": epoch + 1, "kl": res}) + "\n")
if EPOCHS:
    save_file({f"{k}.{n}": p.detach().cpu() for k, h in heads.items() for n, p in h.state_dict().items()}, weights)
print("layer weights (mix):", [round(float(x), 3) for x in torch.softmax(heads["mix"].weights, 0)], flush=True)

# The heads' outputs on the two test corpora, in logits.py's format and the teacher's vocabulary.
for h in heads.values():
    h.eval()
vocab = (out / "logits" / teacher_name / "vocab.json").read_text(encoding="utf8")
done = 0
only = os.environ.get("ALL")
paths = evaluation_paths(data, out) if only else sorted((out / "saa" / "wav").glob("*.wav")) + sorted((out / "l2a" / "wav").glob("*.wav"))
for p in paths:
    wav, sr = sf.read(p, dtype="float32")
    wav = wav.mean(axis=1) if wav.ndim > 1 else wav
    if sr != 16000:
        g = math.gcd(sr, 16000)
        wav = resample_poly(wav, 16000 // g, sr // g).astype("float32")
    if len(wav) < 1600:
        continue
    layers, pad = hear(*padded([(wav - wav.mean()) / np.sqrt(wav.var() + 1e-7)]))
    for k in heads:
        target = output_path(data, out / "logits" / f"{prefix}-{k}", p)
        if (only and k != only) or target.exists():
            continue
        with torch.no_grad():
            logits = run(k, layers, pad)[0].cpu().numpy().astype("float32")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(struct.pack("<II", *logits.shape) + logits.tobytes())
    done += 1
for k in heads:
    (out / "logits" / f"{prefix}-{k}" / "vocab.json").write_text(vocab, encoding="utf8")
print(prefix, "heads' outputs written:", done, flush=True)
