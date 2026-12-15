# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""WiSE-FT (Wortsman et al. 2022): weight-space interpolation between the base model and a fine-tuned run,
theta(a) = (1 - a) theta_0 + a theta_1, saved as runs/wise-<run>-<a>/ckpt-best (Hugging Face format), so that
logits.py and the app bench evaluate each mixture like any other run. Buffers and integer tensors come from the run.

Usage (run.sh): python wise.py /data /out <run> 0.25,0.5,0.75 [checkpoint, default ckpt-best]
"""
import json
import sys
from pathlib import Path

import torch
from transformers import Wav2Vec2ForCTC

data, out, run = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
alphas = [float(a) for a in sys.argv[4].split(",")]
ckpt = sys.argv[5] if len(sys.argv) > 5 else "ckpt-best"
BASE = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
runs = out / "asr" / "runs"
theta0 = Wav2Vec2ForCTC.from_pretrained(BASE).state_dict()
tuned = Wav2Vec2ForCTC.from_pretrained(runs / run / ckpt)
theta1 = {k: v.detach().clone() for k, v in tuned.state_dict().items()}
for a in alphas:
    name = f"wise-{run}-{a:g}"
    tuned.load_state_dict({k: (1 - a) * theta0[k] + a * theta1[k] if theta1[k].is_floating_point() else theta1[k]
                           for k in theta1})
    (runs / name).mkdir(parents=True, exist_ok=True)
    tuned.save_pretrained(runs / name / "ckpt-best")
    (runs / name / "config.json").write_text(json.dumps({"strategy": "wise-ft", "run": run, "checkpoint": ckpt, "alpha": a}))
    print("saved", name, flush=True)
