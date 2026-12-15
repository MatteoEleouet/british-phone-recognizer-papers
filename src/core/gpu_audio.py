"""finetune.py's audio loading with its arithmetic on the GPU: a recording read (soundfile: decoding only), made mono, resampled to
16 kHz with scipy.signal.resample_poly's filter (Kaiser window, beta 5, zero padding: the same taps, designed by scipy) and
normalised as the processor's do_normalize, the resampling and the normalisation in float64 on CUDA. Equal to the former CPU
version (scipy and numpy in float32) to float32 rounding: gpu_audio_check.py measures the difference.
"""
import math

import numpy as np
import soundfile as sf
import torch
from scipy.signal import firwin

DEV = "cuda"
_filters = {}


def resample_poly(x, up, down, chunk=1 << 20):
    """scipy.signal.resample_poly(x, up, down) of a 1-D float64 CUDA tensor: each output sample the dot product of the input
    with its polyphase taps (only the taps that meet input samples, never the zeros of the upsampled signal)."""
    if (up, down) not in _filters:
        half = 10 * max(up, down)
        h = firwin(2 * half + 1, 1.0 / max(up, down), window=("kaiser", 5.0)) * up
        pre = down - half % down
        _filters[up, down] = (torch.tensor(np.concatenate([np.zeros(pre), h]), dtype=torch.float64, device=DEV),
                              (half + pre) // down)
    h, skip = _filters[up, down]
    n_in = len(x)
    n_out = n_in * up // down + bool(n_in * up % down)
    taps = math.ceil(len(h) / up) + 1
    k = torch.arange(taps, device=DEV)
    y = torch.empty(n_out, dtype=torch.float64, device=DEV)
    for m0 in range(0, n_out, chunk):  # output m sits at position (m + skip) * down of the upsampled, filtered signal
        p = (torch.arange(m0, min(n_out, m0 + chunk), device=DEV) + skip) * down
        j = p[:, None] // up - k[None]  # the input samples that meet a tap
        t = p[:, None] - j * up
        ok = (j >= 0) & (j < n_in) & (t < len(h))
        y[m0:m0 + len(p)] = (x[j.clamp(0, n_in - 1)] * h[t.clamp(max=len(h) - 1)] * ok).sum(1)
    return y


def load(path):
    """A recording as finetune.py trains on it: mono, 16 kHz, zero mean and unit variance; float32 on the GPU."""
    wav, sr = sf.read(path, dtype="float32")
    x = torch.from_numpy(wav).to(DEV)
    if x.ndim > 1:
        x = x.mean(1)
    x = x.double()
    if sr != 16000:
        g = math.gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).float().double()  # scipy's output is cast to float32 before normalising
    return ((x - x.mean()) / torch.sqrt(x.var(unbiased=False) + 1e-7)).float()
