# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: comparisons on CUDA; supervised run 2026-12-14.
"""Where maxlogit_eval.py's recomputed paper score differs from the cached one (<cache>/<run>.three.npz), per canonical unit of the
Archive's paragraph and per L2-ARCTIC expected phone: which units, how many sounds, how large. Diagnostic for METHODOLOGY.md §4.67.

Usage (through run.sh, RESULTS_DIR=paper/results CACHE_DIR=paper/data/scores): python paper/maxlogit_check.py /data /out /results /cache <run>...
"""
import sys
from pathlib import Path

import numpy as np
import torch

runs = sys.argv[5:]; sys.argv = sys.argv[:5]
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "core")); sys.path.insert(1, str(Path(__file__).resolve().parent))
import second_opinion as so  # noqa: E402

for run in runs:
    mine, cached = dict(np.load(so.cache / f"{run}.maxlogit.npz")), so.load(run)[0]
    for c in ("saa", "l2a"):
        a = torch.as_tensor(mine[c][..., 1], device="cuda"); b = torch.as_tensor(cached[c][..., 0], device="cuda")
        bad = ((a - b).abs() > 1e-6) & ~a.isnan() & ~b.isnan()
        if c == "saa":
            per = bad.sum(0).cpu().numpy()
            where = {f"{i} {so.units[i]}": int(n) for i, n in enumerate(per) if n}
        else:
            ph = so.l_ph
            idx = torch.nonzero(bad).flatten().cpu().numpy()
            where = {p: int((ph[idx] == p).sum()) for p in sorted(set(ph[idx]))}
        print(run, c, "sounds differing:", int(bad.sum()), "of", int((~a.isnan()).sum()), "| by unit:", str(where)[:300], flush=True)
        if c == "l2a":  # second_opinion.py's own scoring today, against the cache and against these alignments
            fresh = np.full(len(so.L2A), np.nan)
            for u, (s, _) in zip(so.UTT, so.scored(run, "l2a", so.where(run, "l2a"), so.UTT)):
                for n, k in so.POS.get(u, []):
                    fresh[n] = s[k][0]
            f = torch.as_tensor(fresh, device="cuda")
            for name, other in (("cache", b), ("maxlogit_eval.py", a)):
                ok = ~f.isnan() & ~other.isnan()
                d = (f - other).abs()[ok]
                print(run, "l2a: second_opinion.scored today vs", name, "| largest", float(d.max()), "| differing", int((d > 1e-6).sum()), flush=True)
