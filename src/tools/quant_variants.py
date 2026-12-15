# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Two smarter 4-bit copies of a run for the app (METHODOLOGY.md §4.55), beside the current one (export_app.py's model_q4.onnx),
both MatMulNBits with uint8 zero points or none, 4 or 8 bits, which onnxruntime-web's WebGPU kernel accepts:
- model_q4_mse.onnx: 4 bits, blocks of 32, asymmetric; each block's range from the data-free search of GPTQ's reference
  quantizer (find_params, mse=True: [min(w, 0), max(w, 0)] shrunk by p = 1, 0.99, ..., 0.21, least sum of |w - ŵ|^2.4);
- model_q4_mix8.onnx: the current file with its most sensitive matrices in 8 bits (symmetric, blocks of 32). Sensitivity:
  ‖X(W - Ŵ)ᵀ‖ / ‖XWᵀ + b‖ per matrix, Ŵ the current file's weights, X its full-precision inputs on eight OpenSLR 83 « head »
  utterances (the first of the first eight speakers); matrices in decreasing order until 8 bits would add more than 24 MB.
Reads the run's fp32 model.onnx (export_run.py) and ckpt-best; writes app/sensitivity.json and the two files; prints sizes
and SHA-256 of the three.

Usage (run.sh): python quant_variants.py /data /out <run>
"""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
import torch
from onnx import numpy_helper
from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer
from scipy.signal import resample_poly

from layer_probe import load_ctc

data, out, run = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
folder = out / "asr" / "runs" / run
app = folder / "app"
BLOCK, BUDGET, UTTERANCES = 32, 24e6, 8


def onnx_name(module):
    """The ONNX MatMul of a PyTorch Linear: wav2vec2.encoder.layers.0.attention.q_proj -> /m/wav2vec2/encoder/layers.0/attention/q_proj/MatMul."""
    return "/m/" + re.sub(r"layers\.(\d+)", r"layers#\1", module).replace(".", "/").replace("#", ".") + "/MatMul"


def dequantize(model):
    """{MatMul name: Ŵ (N x K)} from a file's MatMulNBits nodes (packed (N, blocks, bytes), low nibble first; zero point
    2^(bits-1) when absent)."""
    init = {i.name: i for i in model.graph.initializer}
    res = {}
    for node in model.graph.node:
        if node.op_type != "MatMulNBits":
            continue
        a = {x.name: x.i for x in node.attribute}
        K, N, bits, bs = a["K"], a["N"], a["bits"], a["block_size"]
        packed = numpy_helper.to_array(init[node.input[1]]).reshape(N, -1)
        scales = numpy_helper.to_array(init[node.input[2]]).reshape(N, -1)
        if bits == 4:
            q = np.stack([packed & 15, packed >> 4], -1).reshape(N, -1).astype(np.float32)
        else:
            q = packed.astype(np.float32)
        kb = scales.shape[1]
        if len(node.input) > 3 and node.input[3]:
            zp = numpy_helper.to_array(init[node.input[3]]).reshape(N, -1)
            zp = (np.stack([zp & 15, zp >> 4], -1).reshape(N, -1) if bits == 4 else zp)[:, :kb].astype(np.float32)
        else:
            zp = np.full((N, kb), 2 ** (bits - 1), np.float32)
        w = (q.reshape(N, kb, bs) - zp[:, :, None]) * scales[:, :, None]
        res[node.name.rsplit("_Q", 1)[0]] = w.reshape(N, kb * bs)[:, :K]
    return res


def report(path):
    print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB, SHA-256 {hashlib.sha256(path.read_bytes()).hexdigest()}", flush=True)


def wav(path):
    x, sr = sf.read(path, dtype="float32")
    x = x if x.ndim == 1 else x.mean(axis=1)
    if sr != 16000:
        g = math.gcd(sr, 16000); x = resample_poly(x, 16000 // g, sr // g).astype("float32")
    return ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype("float32")


def sensitivity(current):
    """Relative output error of each quantized matrix of the current file, on full-precision inputs."""
    labels = [l for l in json.loads((out / "asr" / "labels.json").read_text(encoding="utf8")) if l["split"] == "head"]
    first = {}
    for l in sorted(labels, key=lambda l: l["id"]):
        first.setdefault("_".join(l["id"].split("_")[:2]), l)
    chosen = [first[s] for s in sorted(first)[:UTTERANCES]]
    model = load_ctc(folder / "ckpt-best").to("cuda").eval()
    hat = dequantize(current)
    stats, hooks = {}, []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and onnx_name(name) in hat:
            delta = (module.weight - torch.from_numpy(hat[onnx_name(name)]).to("cuda")).detach()
            stats[onnx_name(name)] = [0.0, 0.0, delta.shape[0] * delta.shape[1]]

            def hook(m, inp, outp, key=onnx_name(name), d=delta):
                x = inp[0].reshape(-1, d.shape[1]).float()
                stats[key][0] += float((x @ d.T).pow(2).sum()); stats[key][1] += float(outp.float().pow(2).sum())
            hooks.append(module.register_forward_hook(hook))
    assert len(stats) == len(hat), f"{len(stats)} Linear layers matched of {len(hat)} quantized matrices"
    with torch.no_grad():
        for l in chosen:
            model(torch.from_numpy(wav(data / l["wav"]))[None].to("cuda"))
    rel = {k: math.sqrt(e / r) for k, (e, r, _) in stats.items()}
    weight_err = {k: float(np.linalg.norm(hat[k] - m.weight.detach().cpu().numpy()) / np.linalg.norm(m.weight.detach().cpu().numpy()))
                  for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) for k in [onnx_name(n)] if k in hat}
    order = sorted(rel, key=rel.get, reverse=True)
    kept, extra = [], 0.0
    for k in order:
        if extra + stats[k][2] / 2 > BUDGET:
            break
        kept.append(k); extra += stats[k][2] / 2
    del model; torch.cuda.empty_cache()
    return {"utterances": [l["id"] for l in chosen], "relative output error": {k: round(rel[k], 5) for k in order},
            "relative weight error": {k: round(weight_err[k], 5) for k in order}, "kept in 8 bits": kept,
            "bytes added": int(extra)}


def mse_blocks(w):
    """GPTQ's find_params with mse=True (norm 2.4, grid 100, max shrink 0.8), asymmetric 4 bits, on blocks of 32 of the
    columns of B (K x N): returns q (N, blocks, 32) uint8, scales (N, blocks), zero points (N, blocks)."""
    x = torch.from_numpy(np.ascontiguousarray(w.T)).to("cuda").reshape(w.shape[1], -1, BLOCK)
    xmin = x.amin(-1).clamp(max=0); xmax = x.amax(-1).clamp(min=0)
    both = (xmin == 0) & (xmax == 0); xmin[both], xmax[both] = -1, 1
    best = torch.full(xmin.shape, float("inf"), device="cuda"); scale = torch.zeros_like(xmin); zero = torch.zeros_like(xmin)
    for i in range(80):
        p = 1 - i / 100
        s = (p * xmax - p * xmin) / 15; z = torch.round(-p * xmin / s)
        q = torch.clamp(torch.round(x / s[..., None]) + z[..., None], 0, 15)
        err = ((s[..., None] * (q - z[..., None]) - x).abs() ** 2.4).sum(-1)
        better = err < best
        best[better], scale[better], zero[better] = err[better], s[better], z[better]
    q = torch.clamp(torch.round(x / scale[..., None]) + zero[..., None], 0, 15)
    return q.to(torch.uint8).cpu().numpy(), scale.cpu().numpy(), zero.to(torch.uint8).cpu().numpy()


def mse_file(fp32):
    weights = {i.name: numpy_helper.to_array(i) for i in fp32.graph.initializer}
    q = MatMulNBitsQuantizer(onnx.ModelProto.FromString(fp32.SerializeToString()),
                             algo_config=DefaultWeightOnlyQuantConfig(block_size=BLOCK, is_symmetric=False, bits=4))
    q.process()
    model = q.model.model
    init = {i.name: i for i in model.graph.initializer}
    same = total = 0
    for node in model.graph.node:
        if node.op_type != "MatMulNBits":
            continue
        w = weights[node.input[1].removesuffix("_Q4")]
        qq, s, z = mse_blocks(w)
        N, kb = s.shape
        packed = (qq[..., 0::2] | (qq[..., 1::2] << 4)).astype(np.uint8)
        zz = np.concatenate([z, np.zeros((N, kb % 2), np.uint8)], 1)
        zpack = (zz[:, 0::2] | (zz[:, 1::2] << 4)).astype(np.uint8).reshape(-1)
        old = numpy_helper.to_array(init[node.input[1]])
        assert old.shape == packed.shape and numpy_helper.to_array(init[node.input[3]]).shape == zpack.shape, node.name
        if total < 3:  # layout check: ONNX Runtime's own asymmetric bytes against ours where our p is 1
            p1 = np.isclose(s, (np.maximum(w.T.reshape(N, kb, BLOCK).max(-1), 0) - np.minimum(w.T.reshape(N, kb, BLOCK).min(-1), 0)) / 15)
            same += float((old[p1] == packed[p1]).mean()); total += 1
        for name, value in ((node.input[1], packed), (node.input[2], s.reshape(-1).astype(np.float32)), (node.input[3], zpack)):
            init[name].CopyFrom(numpy_helper.from_array(value, name))
    print(f"layout check, bytes equal to ONNX Runtime's where the range is not shrunk: {same / max(total, 1):.4f}", flush=True)
    return q


def check(path, fp32_path):
    """Mean KL(fp32 ‖ file) per frame on one Archive recording, CUDA, as a guard before the full reading."""
    ort.preload_dlls()
    x = wav(sorted((out / "saa-others" / "wav").glob("*.wav"))[0])[None]
    lp = lambda f: torch.log_softmax(torch.from_numpy(ort.InferenceSession(str(f), providers=["CUDAExecutionProvider", "CPUExecutionProvider"]).run(None, {"input_values": x})[0][0]).double(), -1)
    a, b = lp(fp32_path), lp(path)
    print(f"{path.name}: KL to fp32 on one recording {float((a.exp() * (a - b)).sum(-1).mean()):.4f}, argmax agreement {float((a.argmax(-1) == b.argmax(-1)).double().mean()):.4f}", flush=True)


if __name__ == "__main__":
    fp32_path, current_path = folder / "model.onnx", app / "model_q4.onnx"
    fp32, current = onnx.load(str(fp32_path)), onnx.load(str(current_path))
    sens = sensitivity(current)
    (app / "sensitivity.json").write_text(json.dumps(sens, indent=1), encoding="utf8")
    print("kept in 8 bits:", len(sens["kept in 8 bits"]), "matrices,", sens["bytes added"], "bytes;", sens["kept in 8 bits"], flush=True)
    print("ten largest relative output errors:", list(sens["relative output error"].items())[:10], flush=True)

    every = [n.name for n in fp32.graph.node if n.op_type == "MatMul"]
    q8 = MatMulNBitsQuantizer(onnx.ModelProto.FromString(fp32.SerializeToString()), nodes_to_exclude=[n for n in every if n not in sens["kept in 8 bits"]],
                              algo_config=DefaultWeightOnlyQuantConfig(block_size=BLOCK, is_symmetric=True, bits=8))
    q8.process()
    q4 = MatMulNBitsQuantizer(q8.model.model, block_size=BLOCK, is_symmetric=True)
    q4.process()
    mix = app / "model_q4_mix8.onnx"
    q4.model.save_model_to_file(str(mix), use_external_data_format=False)
    a, b = dequantize(current), dequantize(onnx.load(str(mix)))
    four = [k for k in a if k not in sens["kept in 8 bits"]]
    print(f"mix8: {sum(np.array_equal(a[k], b[k]) for k in four)} of {len(four)} 4-bit matrices identical to the current file's; "
          f"8-bit matrices' mean ‖Ŵ8 - Ŵ4‖ {np.mean([np.linalg.norm(b[k] - a[k]) for k in sens['kept in 8 bits']] or [0]):.4g} from the 4-bit ones", flush=True)

    mse = app / "model_q4_mse.onnx"
    mse_file(fp32).model.save_model_to_file(str(mse), use_external_data_format=False)
    del fp32, current
    for p in (current_path, mse, mix):
        report(p)
        check(p, fp32_path)
