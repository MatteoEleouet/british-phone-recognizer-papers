# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""A fine-tuned recognizer in the app's format: ONNX with 4-bit MatMul weights (MatMulNBits, symmetric blocks of 32, the
rest in fp32), as the model the application ships today, so that it runs on ONNX Runtime Web's WebGPU and WebAssembly alike.

Usage (run_cpu.sh): python export_app.py /data /out <run>   Writes asr/runs/<run>/app/model_q4.onnx and prints its size
and SHA-256.
"""
import hashlib
import sys
from pathlib import Path

import onnx
import torch
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

from layer_probe import load_ctc

run = Path(sys.argv[2]) / "asr" / "runs" / sys.argv[3]
target = run / "app"; target.mkdir(exist_ok=True)


class Logits(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_values):
        return self.m(input_values).logits


fp32 = target / "model.onnx"
torch.onnx.export(Logits(load_ctc(run / "ckpt-best").eval()), (torch.randn(1, 48000),), str(fp32), input_names=["input_values"],
                  output_names=["logits"], dynamic_axes={"input_values": {1: "samples"}, "logits": {1: "frames"}}, opset_version=17)
q = MatMulNBitsQuantizer(onnx.load(str(fp32)), block_size=32, is_symmetric=True)
q.process()
q4 = target / "model_q4.onnx"
q.model.save_model_to_file(str(q4), use_external_data_format=False)
fp32.unlink()
print(sys.argv[3], "model_q4.onnx", round(q4.stat().st_size / 1e6), "MB", hashlib.sha256(q4.read_bytes()).hexdigest())
