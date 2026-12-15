# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED (measure.sh, 2026-12-14): normalisation, recognizers, greedy decoding and edit distances on CUDA.
"""Outputs of external recognizers for the 900 L2-ARCTIC test files of the usual split (METHODOLOGY.md §4.48, amendment of
2026-12-13 21:50), from the copy f1_public.py scores (l2arctic-manual/test.parquet), decoded as logits.py decodes: the hub model
in fp32 on the GPU, one file at a time, the waveform normalised to zero mean and unit variance.

logits.py had read 781 of these files from another copy (l2a_prepare.py's, which keeps only sentences read by eight learners or
more): same recordings and lengths, but not the same samples (correlation about 0.9995). So every file is decoded again here,
from the copy whose annotations and base outputs the paper uses; as a check, the greedy outputs are compared with those of the
stored files (share of files whose token sequence is identical, and token edits over tokens, on the GPU).

Writes <out>/logits/<name>/l2a-test/<speaker>_<utterance>.bin (logits.py's format: uint32 T, uint32 V, float32 T x V).
Usage (run.sh): python l2a_test_logits.py /data /out <name>=<hub id> [<name>=<hub id> ...]
"""
import io
import struct
import sys
from pathlib import Path

try:
    from gpu_bootstrap import blocking_sync
    blocking_sync()  # the CPU sleeps while it waits for the GPU
except ImportError:
    pass
import pyarrow.parquet as pq
import soundfile as sf
import torch
from transformers import AutoModelForCTC

from logits_store import keys_of, logits_gpu

data, out = Path(sys.argv[1]), Path(sys.argv[2])
test = pq.read_table(data / "l2arctic-manual" / "test.parquet", columns=["speaker_id", "utterance_id", "audio"]).to_pylist()
key = lambda r: f"{r['speaker_id']}_{r['utterance_id']}"


def read(path):
    return logits_gpu(path)  # its pack, else its own file


def greedy(lg, blank):
    """Greedy CTC tokens of T x V logits on the GPU: the best token of each frame, repeats merged, blank dropped."""
    best = lg.argmax(1)
    return best[(best != blank) & (best != torch.cat([best.new_full((1,), -1), best[:-1]]))].tolist()


for arg in sys.argv[3:]:
    name, hub = arg.split("=", 1)
    model = AutoModelForCTC.from_pretrained(hub).to("cuda").eval(); blank = model.config.pad_token_id
    stored = {k.rsplit("-", 1)[0]: out / "logits" / name / "l2a" / f"{k}.bin" for k in keys_of(out / "logits" / name, "l2a")}
    target = out / "logits" / name / "l2a-test"; target.mkdir(parents=True, exist_ok=True)
    done, same, tok, pairs = 0, 0, 0, []
    with torch.no_grad():
        for r in test:
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32"); assert sr == 16000, sr
            x = torch.from_numpy(x).to("cuda"); x = x if x.ndim == 1 else x.mean(1)
            x = (x - x.mean()) / torch.sqrt(x.var(correction=0) + 1e-7)  # numpy's variance, as logits.py
            lg = model(x[None]).logits[0].float()
            (target / f"{key(r)}.bin").write_bytes(struct.pack("<II", *lg.shape) + lg.cpu().numpy().tobytes()); done += 1
            if key(r) in stored:
                a, b = greedy(read(stored[key(r)]), blank), greedy(lg, blank)
                same += a == b; tok += len(a); pairs.append((a, b))
    ed = 0
    if pairs:
        from gpu_score import edit_distances
        ed = int(edit_distances([a for a, _ in pairs], [b for _, b in pairs]).sum())
    n = sum(key(r) in stored for r in test)
    print(name, hub, "written:", done, f"| against the {n} stored files: identical greedy outputs {same}, token edits / tokens {ed / max(1, tok):.4f}", flush=True)
    del model; torch.cuda.empty_cache()
