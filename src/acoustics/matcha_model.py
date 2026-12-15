# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Matcha-TTS (Mehta et al. 2024, MIT; multi-speaker VCTK checkpoint, 109 mostly British voices, espeak-ng en-us
phonemes) loaded for scoring, not synthesis (tts_counterfactual.py): its text encoder and flow-matching decoder from
the project's own code, its weights from the safetensors file extracted from the checkpoint with PyTorch's
weights-only reader (data/matcha-tts/SOURCE.txt). The project's `matcha.utils` pulls in its training stack; only its
logger and masking helpers are needed, so the logger is a standard one.
"""
import logging
import re
import subprocess
import sys
import types
from types import SimpleNamespace as N

import huggingface_hub
import numpy as np
import torch
from safetensors.torch import load_file

MEL_MEAN, MEL_STD, RATE, HOP = -6.630575, 2.482914, 22050, 256  # configs/data/vctk.yaml
PUNCTUATION = ';:,.!?¡¿—…"«»“” '
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
IPA = ("ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ")
SYMBOLS = ["_"] + list(PUNCTUATION) + list(LETTERS) + list(IPA)
ID = {}
for k, s in enumerate(SYMBOLS):
    ID[s] = k  # later duplicates win, as in the project's dictionary


def load(folder, device="cuda"):
    root = str(folder / "code" / "Matcha-TTS-main")
    if not hasattr(huggingface_hub, "cached_download"):  # diffusers 0.25 imports a name newer hubs dropped
        huggingface_hub.cached_download = huggingface_hub.hf_hub_download
    sys.path.insert(0, root)
    for name in ("matcha.utils", "matcha.utils.pylogger"):
        m = types.ModuleType(name); m.get_pylogger = logging.getLogger
        if name == "matcha.utils":
            m.__path__ = [root + "/matcha/utils"]
        sys.modules[name] = m
    from matcha.models.components.flow_matching import CFM
    from matcha.models.components.text_encoder import TextEncoder
    enc = TextEncoder("RoPE Encoder", N(n_feats=80, n_channels=192, filter_channels=768, filter_channels_dp=256, n_heads=2,
                                        n_layers=6, kernel_size=3, p_dropout=0.1, spk_emb_dim=64, n_spks=109, prenet=True),
                      N(filter_channels_dp=256, kernel_size=3, p_dropout=0.1), 178, 109, 64)
    dec = CFM(160, 80, N(name="CFM", solver="euler", sigma_min=1e-4),
              dict(channels=[256, 256], dropout=0.05, attention_head_dim=64, n_blocks=1, num_mid_blocks=2, num_heads=2,
                   act_fn="snakebeta"), 109, 64)
    sd = load_file(str(folder / "weights" / "matcha_vctk.safetensors"))
    enc.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("encoder.")})
    dec.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("decoder.")})
    return enc.to(device).eval(), dec.estimator.to(device).eval(), sd["spk_emb.weight"].to(device)


def phonemes(text):
    """espeak-ng en-us IPA with stress, punctuation kept, as the project's english_cleaners2."""
    out = []
    for piece in re.findall(r"[^,.;:!?]+|[,.;:!?]", text.lower()):
        if piece in ",.;:!?":
            out.append(piece)
        elif piece.strip():
            ipa = subprocess.run(["espeak-ng", "-v", "en-us", "-q", "--ipa", piece.strip()], capture_output=True, text=True, check=True).stdout
            out.append((" " if out else "") + re.sub(r"\s+", " ", ipa).strip())
    return "".join(out)


def sequence(ipa):
    """Token ids with the model's blank between symbols, and for each symbol kept its position among the tokens."""
    kept = [c for c in ipa if c in ID]
    ids = [0] * (2 * len(kept) + 1)
    ids[1::2] = [ID[c] for c in kept]
    return ids, kept, [2 * k + 1 for k in range(len(kept))]


_BASIS = None
_FIR = {}


@torch.no_grad()
def resample(wav16, up=441, down=320, device="cuda"):
    """scipy.signal.resample_poly(wav16, up, down) (Kaiser 5.0 low-pass of 20 * max(up, down) + 1 taps, float32 as scipy for a
    float32 input) on the GPU: each output sample is the sum of its few polyphase taps, gathered at once."""
    from scipy.signal import firwin
    x = torch.as_tensor(np.asarray(wav16, dtype=np.float32), device=device)
    half = 10 * max(up, down)
    if (up, down) not in _FIR:  # the filter's design, once
        h = torch.as_tensor(firwin(2 * half + 1, 1.0 / max(up, down), window=("kaiser", 5.0)).astype(np.float32), device=device) * up
        _FIR[up, down] = torch.cat([torch.zeros(down - half % down, dtype=torch.float32, device=device), h])
    h = _FIR[up, down]
    n_in = len(x)
    n_out = -(-n_in * up // down)
    first = (half + down - half % down) // down  # scipy's n_pre_remove
    t = (torch.arange(n_out, device=device) + first) * down  # position of each kept output in the upsampled signal
    j = t[:, None] // up - torch.arange(-(-len(h) // up) + 1, device=device)[None]  # the input samples that can reach it
    k = t[:, None] - j * up
    ok = (j >= 0) & (j < n_in) & (k >= 0) & (k < len(h))
    return (torch.where(ok, x[j.clamp(0, n_in - 1)] * h[k.clamp(0, len(h) - 1)], 0.0)).sum(1)


def mel(wav16, device="cuda"):
    """The project's log-mel spectrogram (22 050 Hz, hop 256), in the checkpoint's units, the level set so that its
    mean is the training data's (recordings differ in gain)."""
    global _BASIS
    from transformers.audio_utils import mel_filter_bank
    if _BASIS is None:
        _BASIS = torch.tensor(mel_filter_bank(513, 80, 0, 8000, RATE, norm="slaney", mel_scale="slaney").T, dtype=torch.float32, device=device)
    y = resample(wav16, device=device)
    y = y / (y.abs().max() + 1e-9) * 0.95

    def log_mel(x):
        x = torch.nn.functional.pad(x[None, None], (384, 384), mode="reflect")[0, 0]
        s = torch.stft(x, 1024, hop_length=HOP, win_length=1024, window=torch.hann_window(1024, device=device), center=False, return_complex=True)
        return torch.log(torch.clamp(_BASIS @ torch.sqrt(s.real ** 2 + s.imag ** 2 + 1e-9), min=1e-5))
    m = log_mel(y)
    gain = float(torch.exp(MEL_MEAN - m.mean()).clamp(0.1, 10))
    return (log_mel(y * gain) - MEL_MEAN) / MEL_STD


@torch.no_grad()
def align(mu, y):
    """Monotonic alignment search (the model's own training alignment): the token of each mel frame. The recursion on the GPU
    (float64, the same sums and comparisons as before), the walk back, which only reads its table, on the host."""
    score = (-0.5 * (y ** 2).sum(0)[None] + mu.T @ y - 0.5 * (mu ** 2).sum(0)[:, None]).double()  # tokens x frames
    X, T = score.shape
    back = torch.zeros((T, X), dtype=torch.bool, device=score.device)
    best = torch.full((X,), -torch.inf, dtype=torch.float64, device=score.device)
    best[0] = score[0, 0]
    ninf = torch.full((1,), -torch.inf, dtype=torch.float64, device=score.device)
    for t in range(1, T):
        step = torch.cat([ninf, best[:-1]])
        back[t] = step > best
        best = torch.where(back[t], step, best) + score[:, t]
    back = back.cpu().numpy()
    path = np.zeros(T, dtype=int)
    k = X - 1
    for t in range(T - 1, -1, -1):
        path[t] = k
        k -= int(back[t, k])
    return path
