# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised run (GPU_VERIFY=1) finished unstopped 2026-12-14; reads, log posteriors and comparisons on CUDA.
"""What reading a run's outputs costs, per-recording files against logits_store's packs, and whether half precision would keep
them: for every recording of the given corpora of a run, its raw logits to the GPU, float64 log posteriors, greedy tokens and the
mean best log posterior (a readout's pattern), timed for the packs (loaded in one call each) and for the files (one read each).
The two must agree bit for bit. Then the packs rounded to float16: largest change of a log posterior, share of frames whose greedy
token changes, largest change of a recording's mean best log posterior.

Usage (run.sh): python logits_bench.py /data /out <run> <corpus,corpus>   (a run whose corpora are packed and still have their files)
"""
import json
import sys
import time
from pathlib import Path

import torch

import logits_store as ls

out, run, corpora = Path(sys.argv[2]), sys.argv[3], sys.argv[4].split(",")
run_dir = out / "logits" / run
paths = [p for c in corpora for p in sorted((run_dir / c).rglob("*.bin"))]


def readout(get):
    t0 = time.time()
    res = []
    for p in paths:
        lp = get(p).double().log_softmax(-1)
        best = lp.max(-1)
        res.append((best.indices, best.values.mean()))
    torch.cuda.synchronize()
    return time.time() - t0, res


ls._packs.clear()
t_pack, a = readout(ls.logits_gpu)
t_file, b = readout(lambda p: torch.from_numpy(ls.read_file(p).copy()).to("cuda"))
same = all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(a, b))
worst_lp = changed = frames = worst_mean = 0.0
for c in corpora:
    pack = ls.pack_of(run_dir / f"{c}.pt")
    for i in range(len(pack.offsets) - 1):
        lg = pack.flat[pack.offsets[i]:pack.offsets[i + 1]]
        p32, p16 = lg.double().log_softmax(-1), lg.half().double().log_softmax(-1)
        worst_lp = max(worst_lp, (p32 - p16).abs().max().item())
        changed += (p32.argmax(-1) != p16.argmax(-1)).sum().item(); frames += len(lg)
        worst_mean = max(worst_mean, (p32.max(-1).values.mean() - p16.max(-1).values.mean()).abs().item())
print(json.dumps({"run": run, "corpora": corpora, "recordings": len(paths), "seconds_packs": round(t_pack, 2),
                  "seconds_files": round(t_file, 2), "identical": same, "fp16_max_abs_logpost_change": worst_lp,
                  "fp16_greedy_frames_changed": changed / frames, "fp16_max_mean_best_logpost_change": worst_mean}), flush=True)
