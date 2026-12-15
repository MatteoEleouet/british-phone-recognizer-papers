# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Test A (METHODOLOGY.md §4.13): does sentence context cause over-normalisation? Recognizer outputs computed with a
limited view: the audio is cut into windows of W seconds, each window run alone, and only the frames of its central
part kept (the windows' centres tile the utterance), so that no frame's posterior can use more than about W of
context — the word and the sentence are out of reach at small W. Same per-utterance normalisation as logits.py.

Usage (run.sh): [CORPORA=saa,l2a,live,cal] python windowed_logits.py /data /out <recognizer: base | run>[=<output name>] <window ms> …
Writes logits/<recognizer>-w<ms>/<corpus>/*.bin, or logits/<output name>/ (default: the Speech Accent Archive speakers
only; « cal »: core_eval.py's calibration speakers, under their own folders).
"""
import json
import math
import os
import struct
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from layer_probe import load_ctc

data, out, windows = Path(sys.argv[1]), Path(sys.argv[2]), [int(w) for w in sys.argv[4:]]
name, _, output = sys.argv[3].partition("=")
BASE = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
STRIDE, HALF = 320, 200  # wav2vec2: one frame per 20 ms; a frame's centre sits about 12.5 ms into it
model = load_ctc(BASE if name == "base" else out / "asr" / "runs" / name / "ckpt-best").to("cuda").eval()


def load(path):
    wav, sr = sf.read(path, dtype="float32")
    wav = wav if wav.ndim == 1 else wav.mean(axis=1)
    if sr != 16000:
        g = math.gcd(sr, 16000)
        wav = resample_poly(wav, 16000 // g, sr // g).astype("float32")
    return ((wav - wav.mean()) / np.sqrt(wav.var() + 1e-7)).astype("float32")


corpora = os.environ.get("CORPORA", "saa").split(",")
folders = {"saa": out / "saa" / "wav", "l2a": out / "l2a" / "wav", "live": data / "live"}
paths = [(c, p) for c in corpora if c != "cal" for p in sorted(folders[c].glob("*_uk.wav" if c == "live" else "*.wav"))]
if "cal" in corpora:
    calibration = [Path(l["wav"]) for l in json.loads((out / "asr" / "calibration.json").read_text(encoding="utf8"))]
    paths += [(p.parent.as_posix(), data / p) for p in calibration]
for ms in windows:
    W = ms * 16
    hop = max(STRIDE, (W // 3) // STRIDE * STRIDE)
    root = out / "logits" / (output or f"{name}-w{ms}")
    for c in {c for c, _ in paths}:
        (root / c).mkdir(parents=True, exist_ok=True)
    for c, p in paths:
        wav = load(p)
        n = len(wav)
        if n <= W:  # shorter than the window: the whole utterance is its context
            with torch.no_grad():
                lg = model(torch.from_numpy(wav[None]).to("cuda")).logits[0].float().cpu().numpy()
            (root / c / f"{p.stem}.bin").write_bytes(struct.pack("<II", *lg.shape) + lg.astype("<f4").tobytes())
            continue
        centres = list(range(0, n, hop))
        starts = [min(max(0, c + hop // 2 - W // 2), max(0, n - W)) for c in centres]
        frames = []
        with torch.no_grad():
            for b in range(0, len(starts), 64):
                batch = starts[b:b + 64]
                x = torch.from_numpy(np.stack([wav[s:s + W] for s in batch])).to("cuda")
                logits = model(x).logits.float().cpu().numpy()
                for (s, centre), lg in zip(zip(batch, centres[b:b + 64]), logits):
                    t = s + np.arange(len(lg)) * STRIDE + HALF  # sample at the centre of each frame
                    keep = (t >= centre) & (t < centre + hop)
                    frames.append(lg[keep])
        lg = np.concatenate(frames)
        (root / c / f"{p.stem}.bin").write_bytes(struct.pack("<II", *lg.shape) + lg.astype("<f4").tobytes())
    print(f"{root.name} at {ms} ms: {len(paths)} files", flush=True)
