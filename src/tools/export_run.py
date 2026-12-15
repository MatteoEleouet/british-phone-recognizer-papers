# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""model.onnx (fp32) of a run trained with --no-export, for the live bench and the application: the run as it is, or with
the attention limit it was trained and read with written into the graph (METHODOLOGY.md §4.49), so that the file needs
nothing else. Checked against the PyTorch model, with the same limit, on two lengths.

Usage (run.sh): python export_run.py /data /out <run>[@a<k>-<first>-<last>] …   Writes asr/runs/<run>/model.onnx.
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from layer_probe import limit_attention, load_ctc

out = Path(sys.argv[2])


def limit_for_export(encoder, k, first, last):
    """layer_probe.limit_attention with the band built from tensor shapes only, so that the exported graph follows the
    length of its input (no padding: the bench and the application judge one take at a time)."""
    def band(layer, args, kwargs):
        hidden = args[0]
        at = torch.arange(hidden.shape[1], device=hidden.device)
        far = ((at[:, None] - at[None, :]).abs() > k).to(hidden.dtype) * torch.finfo(hidden.dtype).min
        kwargs["attention_mask"] = far[None, None]
        return args, kwargs
    for layer in encoder.layers[first - 1:last]:
        layer.register_forward_pre_hook(band, with_kwargs=True)


class Logits(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_values):
        return self.m(input_values).logits


for spec in sys.argv[3:]:
    run, _, window = spec.partition("@a")
    folder = out / "asr" / "runs" / run
    model = load_ctc(folder / "ckpt-best", attn_implementation="eager").eval()
    reference = load_ctc(folder / "ckpt-best").eval()
    if window:
        k, first, last = map(int, window.split("-"))
        limit_for_export(model.wav2vec2.encoder, k, first, last)
        limit_attention(reference.wav2vec2.encoder, k, first, last)
    target = folder / "model.onnx"
    torch.onnx.export(Logits(model), (torch.randn(1, 16000 * 3),), str(target), input_names=["input_values"], output_names=["logits"],
                      dynamic_axes={"input_values": {1: "samples"}, "logits": {1: "frames"}}, opset_version=17)
    ort.preload_dlls()  # the image's CUDA libraries are PyTorch's pip packages
    session = ort.InferenceSession(str(target), providers=["CUDAExecutionProvider"])  # the check on the GPU, both sides
    reference = reference.to("cuda")
    worst = 0.0
    for seconds in (1.7, 6.3):  # neither is the traced length
        x = torch.randn(1, int(16000 * seconds), generator=torch.Generator().manual_seed(int(seconds * 10)))
        with torch.no_grad():
            want = reference(x.to("cuda")).logits.cpu().numpy()
        got = session.run(None, {"input_values": x.numpy()})[0]
        assert got.shape == want.shape, (got.shape, want.shape)
        worst = max(worst, float(np.abs(got - want).max()))
    assert worst < 1e-2, f"{spec}: the exported graph differs from the model by {worst}"
    print(f"{spec} exported, largest difference from the model {worst:.5f}, {target.stat().st_size / 2**20:.0f} MiB", flush=True)
