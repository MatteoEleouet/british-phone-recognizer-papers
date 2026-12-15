# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""logits.py's outputs from an ONNX recognizer (the app's 4-bit file), so that every evaluation also reads the model that
ships. On the GPU (ONNX Runtime's CUDA provider, one process; the CPU provider is refused). CORPORA keeps only some corpora, as
in logits.py. The audio is read and normalised as logits.py reads it (the same resampling), so the outputs are comparable.

Usage (run.sh): [CORPORA=saa,l2a,saa-others] python onnx_logits.py /data /out <name> <model.onnx> [more recordings, DIR:CORPUS]
"""
import math
import os
import struct
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

from saa_common import evaluation_paths, output_path

data, out, name, model = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
root = out / "logits" / name


def start():
    o = ort.SessionOptions(); o.intra_op_num_threads = 2; o.log_severity_level = 3
    ort.preload_dlls()  # the image's CUDA libraries are PyTorch's pip packages, not on the loader's path
    # Heuristic convolution algorithms: every recording has its own length, an exhaustive search per length is slower than reading.
    session = ort.InferenceSession(model, o, providers=[("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"})])
    assert session.get_providers()[0] == "CUDAExecutionProvider", session.get_providers()
    return session


def write(session, job):
    wav_path, target = job
    x, sr = sf.read(wav_path, dtype="float32")
    x = x if x.ndim == 1 else x.mean(axis=1)
    if sr != 16000:  # logits.py's resampling, so that both readers see the same samples
        g = math.gcd(sr, 16000); x = resample_poly(x, 16000 // g, sr // g).astype("float32")
    if len(x) < 1600:
        return 0
    x = ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype("float32")
    lg = session.run(None, {"input_values": x[None]})[0][0].astype("<f4")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(struct.pack("<II", *lg.shape) + lg.tobytes())
    return 1


if __name__ == "__main__":
    paths = evaluation_paths(data, out)
    if os.environ.get("CORPORA"):  # as logits.py: a test corpus under <out>, or a folder of the data
        wanted = os.environ["CORPORA"].split(",")
        paths = [p for p in paths if (p.parent.parent.name if p.is_relative_to(out) else p.relative_to(data).parts[0]) in wanted]
    jobs = [(p, output_path(data, root, p)) for p in paths]
    for extra in sys.argv[5:]:
        folder, corpus = extra.rsplit(":", 1)
        jobs += [(p, root / corpus / f"{p.stem}.bin") for p in sorted(Path(folder).glob("*.wav"))]
    todo = [j for j in jobs if not j[1].exists()]
    session = start()
    done = sum(write(session, j) for j in todo)
    print(name, "logits written:", done, "of", len(jobs), flush=True)
