# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED
"""Which weights the base recognizer's outputs depend on, on learners' speech and on natives', and how far fine-tuning
moved them (METHODOLOGY.md §4.42): diagonal Fisher information of the base.

Estimator (Kunstner et al. 2019; van de Ven 2025): for each utterance, one symbol per frame drawn from the frame posteriors
(blank included), the gradient of the summed log-probability of the drawn symbols, squared per utterance; DRAWS draws
per utterance; divided by the number of frames, so that half the Fisher-weighted squared displacement of a fine-tuned
recognizer predicts its mean frame-level KL divergence from the base (drift_kl.py measures it).

Two halves of each set are kept apart: the overlap of two halves of one set is the ceiling against which the overlap
of learners and natives is read. Overlap of two Fishers over a group of weights (Kirkpatrick et al. 2017): each scaled
to sum to one, then the sum of the square roots of their products (1: same weights matter; 0: disjoint).

Usage (run.sh): python fisher.py /data /out [fine-tuned runs whose displacement is read]
Writes <out>/asr/fisher-base.pt (the four diagonal Fishers, for a later penalty) and <out>/saa/fisher.json.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from layer_probe import load_ctc

data, out, RUNS = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
BASE, UTTERANCES, DRAWS = "facebook/wav2vec2-xlsr-53-espeak-cv-ft", 500, 2
HELD_OUT = {"ABA", "ASI", "HJK", "BWC", "EBVS", "HQTV"}  # L2-ARCTIC's test learners: not read here
dev = "cuda"


def learners():
    meta = json.loads((out / "l2a" / "utterances.json").read_text(encoding="utf8"))["utterances"]
    for uid in random.Random(0).sample(sorted(u for u, v in meta.items() if v["speaker"] not in HELD_OUT), UTTERANCES):
        x, rate = sf.read(out / "l2a" / "wav" / f"{uid}.wav", dtype="float32")
        assert rate == 16000
        x = x if x.ndim == 1 else x.mean(axis=1)
        x = torch.as_tensor(x, device=dev)
        yield (x - x.mean()) / torch.sqrt(x.var(unbiased=False) + 1e-7)


def natives():
    z = np.load(out / "asr" / "audio-cl11-train.npz", allow_pickle=False)
    audio, offsets = z["audio"], z["offsets"]
    for i in random.Random(0).sample(range(len(offsets) - 1), UTTERANCES):
        yield torch.as_tensor(audio[offsets[i]:offsets[i + 1]], device=dev).float()


def group_of(name):
    """The part of the network a weight belongs to: a transformer layer (1 to 24) or a named part."""
    if ".encoder.layers." in name:
        return str(int(name.split(".encoder.layers.")[1].split(".")[0]) + 1)
    for part, label in (("feature_projection", "projection"), ("pos_conv_embed", "positional convolution"), ("encoder.layer_norm", "final norm"),
                        ("lm_head", "output layer"), ("masked_spec_embed", None), ("feature_extractor", None)):
        if part in name:
            return label
    return "other"


model = load_ctc(BASE).to(dev).eval()
weights = {n: p for n, p in model.named_parameters() if group_of(n)}  # all but the convolutional front end, frozen in every run
for p in model.parameters():
    p.requires_grad_(False)
for p in weights.values():
    p.requires_grad_(True)
stored = out / "asr" / "fisher-base.pt"
if stored.exists():  # computed by an earlier call: only the displacements are read again
    fisher = {half: {n: f.to(dev) for n, f in values.items()} for half, values in torch.load(stored, weights_only=True).items()}
    frames = None
else:
    fisher = {half: {n: torch.zeros_like(p) for n, p in weights.items()} for half in ("learners 1", "learners 2", "natives 1", "natives 2")}
    frames = dict.fromkeys(fisher, 0)
    generator = torch.Generator(device=dev).manual_seed(0)
    for name, utterances in (("learners", learners()), ("natives", natives())):
        for k, x in enumerate(utterances):
            half = f"{name} {1 + k % 2}"
            logp = model(x[None]).logits[0].log_softmax(-1)
            for draw in range(DRAWS):
                drawn = torch.multinomial(logp.detach().exp(), 1, generator=generator)
                gradients = torch.autograd.grad(logp.gather(1, drawn).sum(), list(weights.values()), retain_graph=draw + 1 < DRAWS)
                for n, g in zip(weights, gradients):
                    fisher[half][n] += g ** 2 / DRAWS
            frames[half] += len(logp)
            if k % 100 == 0:
                print(name, k, flush=True)
    for half in fisher:
        for n in fisher[half]:
            fisher[half][n] /= frames[half]
    torch.save({half: {n: f.cpu() for n, f in fisher[half].items()} for half in fisher}, stored)  # float32: these values are far below half precision's range

groups = sorted({group_of(n) for n in weights}, key=lambda g: (not g.isdigit(), int(g) if g.isdigit() else 0, g))
both = {name: {n: (fisher[f"{name} 1"][n] + fisher[f"{name} 2"][n]) / 2 for n in weights} for name in ("learners", "natives")}


def overlap(a, b, group):
    names = [n for n in weights if group_of(n) == group]
    total_a, total_b = sum(a[n].sum() for n in names), sum(b[n].sum() for n in names)
    return float(sum((a[n] * b[n]).sqrt().sum() for n in names) / (total_a * total_b).sqrt())


def across(g):
    """Learners against natives at the size of the ceilings: one half of each, the four pairs averaged."""
    return sum(overlap(fisher[f"learners {a}"], fisher[f"natives {b}"], g) for a in (1, 2) for b in (1, 2)) / 4


report = {"utterances": UTTERANCES, "draws": DRAWS, "frames": frames, "groups": groups,
          "overlap": {g: {"learners and natives": round(across(g), 4),
                          "learners, two halves": round(overlap(fisher["learners 1"], fisher["learners 2"], g), 4),
                          "natives, two halves": round(overlap(fisher["natives 1"], fisher["natives 2"], g), 4)} for g in groups},
          "share of the Fisher": {name: {g: round(float(sum(both[name][n].sum() for n in weights if group_of(n) == g) / sum(f.sum() for f in both[name].values())), 4)
                                         for g in groups} for name in both},
          "displacement": {}}
base = {n: p.detach().clone() for n, p in weights.items()}
del model
for run in RUNS:
    if not any((out / "asr" / "runs" / run / "ckpt-best").glob("*.safetensors")):
        print(run, "has no stored weights: skipped", flush=True)
        continue
    moved = load_ctc(str(out / "asr" / "runs" / run / "ckpt-best")).state_dict()
    if any(n not in moved or moved[n].shape != base[n].shape for n in base):
        print(run, "has other weights: skipped", flush=True)
        continue
    rows = {}
    for g in groups:
        delta2 = {n: (moved[n].to(dev).float() - base[n]) ** 2 for n in base if group_of(n) == g}
        rows[g] = {"squared displacement": float(sum(d.sum() for d in delta2.values())),
                   "half Fisher-weighted, learners": float(sum((both["learners"][n] * d).sum() for n, d in delta2.items()) / 2),
                   "half Fisher-weighted, natives": float(sum((both["natives"][n] * d).sum() for n, d in delta2.items()) / 2)}
    report["displacement"][run] = rows
    print(run, "predicted KL on learners:", round(sum(r["half Fisher-weighted, learners"] for r in rows.values()), 4),
          "on natives:", round(sum(r["half Fisher-weighted, natives"] for r in rows.values()), 4), flush=True)
(out / "saa" / "fisher.json").write_text(json.dumps(report, indent=1), encoding="utf8")
print("overlap, learners and natives (two halves of the learners; of the natives):")
for g in groups:
    o = report["overlap"][g]
    print(f"  {g:24} {o['learners and natives']:.3f}  ({o['learners, two halves']:.3f}; {o['natives, two halves']:.3f})", flush=True)
