# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""L2-ARCTIC position scores of a run whose outputs cover L2-ARCTIC and the 972 learners only (logits.py with
CORPORA=l2a,saa-others, as METHODOLOGY.md §4.72-§4.76 read them): core_eval.scores' « l2a » entry without its Archive and
calibration parts, which those readings lack. A module, imported by the readouts of those protocols.

arctic_scores(run): core_eval's cached scores (<out>/core/<run>.npz) when present, else from_outputs(run).
from_outputs(run): the same items and the same computation as core_eval.scores (gpu_score.error_scores on each L2-ARCTIC
recording's expected reading, then the scored positions), on the GPU, cached in <out>/core/l2a-only/<run>.npy.
"""
import numpy as np

from core_eval import L2A, can, data, out, utt
from gpu_score import error_scores


def from_outputs(run, cache=True):
    f = out / "core" / "l2a-only" / f"{run}.npy"
    if cache and f.exists():
        return np.load(f)
    ids = sorted({u for u, _, _ in L2A})
    got = error_scores(data, out, run, [("l2a", uid, can[utt[uid]["utt"]]) for uid in ids])
    missing = [u for u, s in zip(ids, got) if s is None]
    assert not missing, f"{run}: {len(missing)} L2-ARCTIC recordings without outputs"
    by = dict(zip(ids, got))
    result = np.array([by[u][k] for u, k, _ in L2A])
    if cache:
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, result)
    return result


def arctic_scores(run):
    f = out / "core" / f"{run}.npz"
    return np.load(f)["l2a"] if f.exists() else from_outputs(run)
