# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Bounded context for a wav2vec2 recognizer (METHODOLOGY.md §4.15): the encoder (its convolutional position
embedding and every transformer layer) runs on blocks of `frames` consecutive frames, independently, so no output
frame can use more than one block of speech. Limiting the attention of each layer instead would not bound it: over 24
layers a ±0.25 s window still reaches ±6 s. During training the block boundaries shift by a random offset at every
batch, so every frame is seen at every position of its block; in evaluation they are fixed (offset 0), and the final
outputs come from windowed_logits.py, where each frame sits at the centre of its own window.
"""
import random

import torch
from transformers.modeling_outputs import BaseModelOutput


def bound_context(model, frames):
    encoder = model.wav2vec2.encoder
    whole = encoder.forward

    def blocks(hidden_states, attention_mask=None, output_attentions=False, output_hidden_states=False, return_dict=True):
        B, T, D = hidden_states.shape
        shift = random.randrange(frames) if encoder.training else 0
        right = (-(shift + T)) % frames
        h = torch.nn.functional.pad(hidden_states, (0, 0, shift, right))
        m = torch.ones(B, T, dtype=torch.bool, device=h.device) if attention_mask is None else attention_mask.bool()
        m = torch.nn.functional.pad(m, (shift, right), value=False)
        h, m = h.reshape(-1, frames, D), m.reshape(-1, frames)
        keep = m.any(1)
        o = whole(h[keep], attention_mask=m[keep].long(), return_dict=True).last_hidden_state
        out = torch.zeros_like(h, dtype=o.dtype)
        out[keep] = o
        out = out.reshape(B, shift + T + right, D)[:, shift:shift + T]
        return BaseModelOutput(last_hidden_state=out) if return_dict else (out,)
    encoder.forward = blocks
    model.config.bounded_context_frames = frames
