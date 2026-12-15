# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised run (GPU_VERIFY=1) finished unstopped 2026-12-14; 8 recordings at 48 kHz, largest difference 3.3e-06.
"""Checks gpu_audio.load against the CPU loading it replaced in finetune.py (soundfile, scipy.signal.resample_poly, numpy in
float32) on a few recordings of every corpus and sample rate of asr/labels.json: largest absolute difference, and share of samples
equal bit for bit. The CPU side runs on these few files only, as the reference.

Usage (run.sh): python gpu_audio_check.py /data /out [recordings per corpus and rate, default 4]
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from gpu_audio import load

data, out = Path(sys.argv[1]), Path(sys.argv[2])
per = int(sys.argv[3]) if len(sys.argv) > 3 else 4


def load_cpu(path):  # finetune.py's former load()
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        g = math.gcd(sr, 16000)
        wav = resample_poly(wav, 16000 // g, sr // g).astype("float32")
    return ((wav - wav.mean()) / np.sqrt(wav.var() + 1e-7)).astype("float32")


labels = json.loads((out / "asr" / "labels.json").read_text(encoding="utf8"))
picked = {}
for lab in labels:
    corpus = lab["corpus"]
    if sum(1 for c, _ in picked if c == corpus) >= 3 * per:
        continue
    sr = sf.info(data / lab["wav"]).samplerate
    if len(picked.setdefault((corpus, sr), [])) < per:
        picked[corpus, sr].append(data / lab["wav"])
worst = 0.0
for (corpus, sr), paths in sorted(picked.items()):
    for p in paths:
        a = torch.from_numpy(load_cpu(p)).cuda()
        b = load(p)
        assert a.shape == b.shape, f"{p}: {tuple(a.shape)} against {tuple(b.shape)}"
        d = (a - b).abs().max().item()
        worst = max(worst, d)
        print(f"{corpus} {sr} Hz {p.name}: max |diff| {d:.2e}, equal samples {(a == b).float().mean().item():.4f}", flush=True)
print(f"largest difference {worst:.2e} (samples have unit variance)")
