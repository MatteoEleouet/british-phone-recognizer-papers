# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised first run (q0150, 2026-12-14) finished unstopped; masks and the traced finetune.py runs on CUDA.
"""Checks that the options added for METHODOLOGY.md §4.72, §4.74 and §4.76 leave every existing run unchanged when unused.

1. layer_probe: the attention masks of random_attention without keep_self (logits.py's @r, §4.63) equal, bit for bit, those of the
   code before the change (copied below), for several lengths, layers 9-16 and draws 0-2, on the GPU; keep_self's masks keep the
   frame itself and the same number of keys per row; shifted_band keeps exactly the keys at 4 <= |t - s| <= 7.
2. finetune.py: the same command (k-plain-cl11-s0's recipe, 3 steps, a validation after 2) run with the file before the change
   (a copy, <src>/.gpuq/tmp/finetune_before.py, run twice) and with finetune.py, neither new option given, each in its own
   process with deterministic algorithms asked for (warn only): every CTC loss call (the batches' label sums, lengths and frame
   counts, and the loss value) and the final states of the four random generators are compared. Losses must be identical up to
   the first optimiser step (the same weights); after it, the difference between before and after is set beside the one between
   the two runs of the same code (CTC and memory-efficient attention backward are not deterministic on the GPU). The runs'
   folders are removed afterwards.

Usage (run.sh): python option_checks.py /data /out   Writes <out>/saa/option-checks.json.
"""
import hashlib
import json
import os
import random
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

if len(sys.argv) > 2 and sys.argv[1] == "trace":  # one traced finetune.py process: trace <script> <trace file> <finetune args>
    torch.use_deterministic_algorithms(True, warn_only=True)
    script, trace_file, rest = sys.argv[2], sys.argv[3], sys.argv[4:]
    calls = []
    ctc = torch.nn.functional.ctc_loss

    def traced(log_probs, targets, input_lengths, target_lengths, *a, **k):
        loss = ctc(log_probs, targets, input_lengths, target_lengths, *a, **k)
        calls.append([int(targets.sum()), int(targets.numel()), [int(v) for v in input_lengths], [int(v) for v in target_lengths],
                      float(loss.detach()), torch.is_grad_enabled()])  # grad enabled: a training batch
        return loss
    torch.nn.functional.ctc_loss = traced
    sys.argv = [script] + rest
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as e:
        assert not e.code, f"{script} exited with {e.code}"
    digest = lambda b: hashlib.sha256(b).hexdigest()
    rng = {"python": digest(repr(random.getstate()).encode()), "numpy": digest(repr(np.random.get_state()[2:]).encode() + np.random.get_state()[1].tobytes()),
           "torch": digest(torch.get_rng_state().numpy().tobytes()), "cuda": digest(torch.cuda.get_rng_state().cpu().numpy().tobytes())}
    Path(trace_file).write_text(json.dumps({"calls": calls, "rng": rng}), encoding="utf8")
    sys.exit(0)

from layer_probe import random_attention, shifted_band

data, out = Path(sys.argv[1]), Path(sys.argv[2])
report = {}


def old_random_attention(encoder, k, first, last, draw):
    """layer_probe.random_attention as it was before §4.72 (verbatim but for its docstring)."""
    calls = []

    def hook(number):
        def rand(layer, args, kwargs):
            calls.append(layer)
            hidden, padding = args[0], kwargs.get("attention_mask")
            dtype = hidden.dtype if padding is None else padding.dtype
            lowest, T, dev = torch.finfo(dtype).min, hidden.shape[1], hidden.device
            at = torch.arange(T, device=dev)
            keep = (torch.clamp(at, max=k) + torch.clamp(T - 1 - at, max=k) + 1)
            g = torch.Generator(device=dev).manual_seed(1000 * draw + number)
            order = torch.rand((T, T), generator=g, device=dev).argsort(1)[:, :2 * k + 1]
            chosen = torch.arange(order.shape[1], device=dev)[None] < keep[:, None]
            far = torch.full((T, T), lowest, device=dev, dtype=dtype)
            far[at[:, None].expand_as(order)[chosen], order[chosen]] = 0
            far = far[None, None]
            kwargs["attention_mask"] = far if padding is None else (padding + far).clamp(min=lowest)
            return args, kwargs
        return rand
    for number in range(first, last + 1):
        encoder.layers[number - 1].register_forward_pre_hook(hook(number), with_kwargs=True)
    return calls


class Layer(torch.nn.Module):
    def forward(self, hidden, attention_mask=None):
        self.seen = attention_mask
        return hidden


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(Layer() for _ in range(24))

    def masks(self, T):
        h = torch.zeros(1, T, 4, device="cuda")
        for layer in self.layers:
            layer(h, attention_mask=None)
        return [layer.seen for layer in self.layers]


masks = {"lengths": [5, 9, 37, 150, 1200], "draws": [0, 1, 2]}
same = keep_ok = band_ok = True
for T in masks["lengths"]:
    at = torch.arange(T, device="cuda")
    d = (at[:, None] - at[None, :]).abs()
    n_t = torch.clamp(at, max=3) + torch.clamp(T - 1 - at, max=3) + 1
    for draw in masks["draws"]:
        a, b, c = Encoder(), Encoder(), Encoder()
        old_random_attention(a, 3, 9, 16, draw); random_attention(b, 3, 9, 16, draw); random_attention(c, 3, 9, 16, draw, keep_self=True)
        for x, y, z in zip(a.masks(T)[8:16], b.masks(T)[8:16], c.masks(T)[8:16]):
            same &= bool(torch.equal(x, y))
            kept = z[0, 0] == 0
            keep_ok &= bool(kept.diagonal().all()) and bool((kept.sum(1) == n_t).all())
    e = Encoder()
    shifted_band(e, 4, 7, 9, 16)
    for i, m in enumerate(e.masks(T)):
        want = ((d >= 4) & (d <= 7)) if 8 <= i < 16 else None
        band_ok &= (m is None) if want is None else bool(torch.equal(m[0, 0] == 0, want))
masks |= {"@r masks equal to the code before the change": same, "@s keeps itself and n_t keys per row": keep_ok,
          "@n keeps exactly 4 <= |t - s| <= 7 in layers 9-16, nothing elsewhere": band_ok}
report["layer_probe"] = masks
print(json.dumps(masks), flush=True)

# 2. finetune.py before and after, neither new option given; the file before run twice, so that the differences that GPU
# nondeterminism makes between two runs of the same code (CTC and memory-efficient attention backward) are known.
src = Path(__file__).resolve().parents[2]
before = src / ".gpuq" / "tmp" / "finetune_before.py"
assert before.exists(), f"missing {before}"
args = ["--fp32", "--batch-seconds", "100", "--no-augment", "--no-export", "--lr", "5e-6", "--steps", "3", "--eval-every", "2", "--seed", "0",
        "--init", "k-head-cl11-s0", "--native-set", "cl11"]
traces = {}
env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8")
for label, script in (("before", before), ("before, again", before), ("after", src / "src" / "finetune.py")):
    name = "chk-opt-" + label.replace(", ", "-")
    trace = out / "asr" / f"{name}-trace.json"
    subprocess.run([sys.executable, "-u", __file__, "trace", str(script), str(trace), str(data), str(out), "--name", name, *args],
                   check=True, env=env, cwd=str(src))
    traces[label] = json.loads(trace.read_text(encoding="utf8"))
    trace.unlink()
    shutil.rmtree(out / "asr" / "runs" / name, ignore_errors=True)


def compare(x, y):
    """Two traces: the batches, the losses up to the first optimiser step (the first validation and the first training batch,
    computed from the same weights), the largest relative difference after it, and the random generators' final states."""
    bx, by = [c[:4] for c in x["calls"]], [c[:4] for c in y["calls"]]
    lx, ly = np.array([c[4] for c in x["calls"]]), np.array([c[4] for c in y["calls"]])
    train = [k for k, c in enumerate(x["calls"]) if c[5]]
    upto = train[0] + 1 if train else len(lx)
    rel = np.abs(lx - ly) / np.abs(lx) if len(lx) == len(ly) else np.array([np.inf])
    return {"ctc calls": [len(lx), len(ly)], "batches (label sums, lengths, frames) identical": bx == by,
            "losses identical up to the first optimiser step": bool(len(lx) == len(ly) and (lx[:upto] == ly[:upto]).all()),
            "calls up to the first optimiser step": upto,
            "largest relative loss difference after it": float(rel[upto:].max()) if len(rel) > upto else 0.0,
            "random generators' final states identical": x["rng"] == y["rng"]}


report["finetune"] = {"command": "finetune.py " + " ".join(args),
                      "before against after": compare(traces["before"], traces["after"]),
                      "before against before (the same code twice: GPU nondeterminism)": compare(traces["before"], traces["before, again"])}
print(json.dumps(report["finetune"], indent=1), flush=True)
(out / "saa" / "option-checks.json").write_text(json.dumps(report, indent=1), encoding="utf8")
c = report["finetune"]["before against after"]
assert same and keep_ok and band_ok and c["batches (label sums, lengths, frames) identical"] and c["losses identical up to the first optimiser step"] \
    and c["random generators' final states identical"], "a check failed"
