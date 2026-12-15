# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Outputs of external 2025-2026 phone recognizers (METHODOLOGY.md §4.2) on the human-ground-truth evaluation sets
(Speech Accent Archive speakers, L2-ARCTIC utterances), in the format of logits.py: log posteriors per frame
(uint32 T, uint32 V, float32 T x V) under <out>/logits/<name>/{saa,l2a}/<id>.bin, and the recognizer's vocabulary
(<out>/logits/<name>/vocab.json: phone symbol -> column, blank column) for saa_eval.py and saa_common.

Each model runs as the application's pronunciation bench ran it in November (research/pronunciation-bench/bench/gop.py), on the
raw 16 kHz waveform:
- zipa: ZIPA-large CR-CTC 500k (Zhu et al. 2025), the ONNX export in data/onnx, lhotse 80-bin filterbank; its word
  boundary token is kept as a column named « | » (ignored when decoding, never a phone).
- xeus: PhoneticXEUS (changelinglab/PhoneticXeus; Bharadwaj et al. 2026).
- powsm: POWSM-CTC (espnet/powsm_ctc), task « phone recognition », language unknown; trained on fixed 20 s inputs, so
  longer recordings are cut into 20 s pieces (each padded to 20 s) whose outputs are concatenated; its 25 frames/s are
  doubled to 50 as the bench does. Only its phone tokens and the blank are kept (its 40 000-piece vocabulary is mostly
  words), renormalised over phones; its 6 405 narrow phones are then summed into 192 broad ones (diacritics, length and
  secondary articulations dropped, aspiration kept: the convention-neutral scoring of saa_common.broad).

Usage (run_external.sh): [CORPORA=saa,l2a] python external_logits.py /data /out <zipa|xeus|powsm>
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

data, out, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
dev = "cuda"


def load(path):
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        g = math.gcd(sr, 16000)
        wav = resample_poly(wav, 16000 // g, sr // g).astype("float32")
    return np.ascontiguousarray(wav)


if name == "zipa":
    import onnxruntime as ort
    from lhotse.features.kaldi.extractors import Fbank, FbankConfig
    session = ort.InferenceSession(str(data / "onnx" / "zipa-large-crctc-500k.onnx"),
                                   providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    vocab = {}
    for line in (data / "onnx" / "zipa-large-crctc-500k.tokens.txt").read_text(encoding="utf8").splitlines():
        parts = line.split()
        if parts:
            vocab["|" if parts[0] == "▁" else parts[0]] = int(parts[1])
    blank = vocab["<blk>"]
    columns = None
    fbank = Fbank(FbankConfig(num_filters=80, dither=0.0, snip_edges=False))

    def forward(wav):
        feats = fbank.extract_batch([torch.from_numpy(wav).unsqueeze(0)], sampling_rate=16000)[0]
        x = (feats if isinstance(feats, torch.Tensor) else torch.from_numpy(feats)).unsqueeze(0).numpy()
        lp = session.run(None, {"x": x, "x_lens": np.array([x.shape[1]], dtype=np.int64)})[0][0]
        return torch.from_numpy(lp).float().log_softmax(-1)
elif name == "xeus":
    from huggingface_hub import hf_hub_download
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    repo = "changelinglab/PhoneticXeus"
    cls = get_class_from_dynamic_module("modeling_phoneticxeus.PhoneticXeusModel", repo)
    if not hasattr(cls, "all_tied_weights_keys"):
        cls.all_tied_weights_keys = {}
    model = cls.from_pretrained(repo).to(dev).eval()
    vocab = json.loads(Path(hf_hub_download(repo, "ipa_vocab.json")).read_text(encoding="utf8"))
    blank = vocab["<blank>"]
    columns = None

    def forward(wav):
        with torch.inference_mode():
            return model(torch.from_numpy(wav).to(dev)[None]).logits[0].float().log_softmax(-1).cpu()
elif name == "powsm":
    # POWSM-CTC is an OWSM-CTC model (encoder e_branchformer_ctc): ESPnet's CTC-only s2t inference.
    # Needs PyTorch >= 2.6 (external/Dockerfile): ESPnet loads checkpoints with weights_only=True, which is only a
    # safety boundary from PyTorch 2.6 on (CVE-2025-32434).
    from espnet2.bin.s2t_inference_ctc import Speech2Text
    s2t = Speech2Text.from_pretrained("espnet/powsm_ctc", device=dev, lang_sym="<unk>", task_sym="<pr>")
    token_list = s2t.converter.token_list
    import unicodedata
    SECONDARY = set("ʲʷˠˤ˺˞ˀ̚ʼⁿˡᶣᵝː")

    def broad_symbol(p):
        d = unicodedata.normalize("NFD", p)
        return unicodedata.normalize("NFC", "".join(c for c in d if unicodedata.category(c) != "Mn" and c not in SECONDARY))
    phones = [(i, t[1:-1]) for i, t in enumerate(token_list) if len(t) > 2 and t.startswith("/") and t.endswith("/")]
    columns = [token_list.index("<blank>")] + [i for i, _ in phones]
    keys = sorted({broad_symbol(p) for _, p in phones})
    vocab = {k: g + 1 for g, k in enumerate(keys)}
    blank = 0
    # group index of each kept column (0 = blank)
    group_of = torch.tensor([0] + [vocab[broad_symbol(p)] for _, p in phones])
    L = 20 * 16000

    def forward(wav):
        pieces = []
        for start in range(0, max(1, len(wav)), L):
            piece = torch.from_numpy(wav[start:start + L]).float()
            n = piece.shape[0]
            speech = torch.nn.functional.pad(piece, (0, L - n))[None].to(dev)
            batch = {"speech": speech, "speech_lengths": torch.tensor([L], device=dev),
                     "text_prev": torch.tensor([[s2t.s2t_model.na]], device=dev), "text_prev_lengths": torch.tensor([1], device=dev),
                     "prefix": torch.tensor([[s2t.converter.token2id["<unk>"], s2t.converter.token2id["<pr>"]]], device=dev),
                     "prefix_lengths": torch.tensor([2], device=dev)}
            with torch.inference_mode():
                enc, _ = s2t.s2t_model.encode(**batch)
                if isinstance(enc, tuple):
                    enc = enc[0]
                lp = s2t.s2t_model.ctc.log_softmax(enc)[0]
            frames = max(1, int(np.ceil(lp.shape[0] * n / L)))
            repeat = max(1, round(50 * 20 / lp.shape[0]))  # to 50 frames/s, as the other recognizers
            pieces.append(lp[:frames].repeat_interleave(repeat, dim=0).float().cpu())
        lp = torch.cat(pieces)[:, columns].log_softmax(-1)
        grouped = torch.full((lp.shape[0], len(vocab) + 1), -float("inf"))
        for g in range(len(vocab) + 1):
            grouped[:, g] = torch.logsumexp(lp[:, group_of == g], -1)
        return grouped
else:
    raise SystemExit(f"unknown recognizer {name}")

root = out / "logits" / name
root.mkdir(parents=True, exist_ok=True)
(root / "vocab.json").write_text(json.dumps({"vocab": vocab, "blank": blank}, ensure_ascii=False), encoding="utf8")
paths = [p for c in os.environ.get("CORPORA", "saa,l2a").split(",") for p in sorted((out / c / "wav").glob("*.wav"))]
done = 0
for p in paths:
    target = root / p.parent.parent.name / p.with_suffix(".bin").name
    if target.exists():
        continue
    lp = forward(load(p)).numpy()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(struct.pack("<II", *lp.shape) + lp.astype("float32").tobytes())
    done += 1
print(name, "logits written:", done, "of", len(paths), flush=True)
