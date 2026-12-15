# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised run (GPU_VERIFY=1) finished unstopped 2026-12-14; scores, alignments and every draw's AUC on CUDA; output identical to the saved JSON (GPU_PORT.md).
"""Recognizers changed at inference, against the free ones: attention limited to a window (METHODOLOGY.md §4.43) and
layers put back to the base's (§4.46). What each change does to the detection of learners' errors.

For each suffix (logits.py's @a<k>-<first>-<last> or @b<first>-<last>[h]) and each recognizer: the paper's AUC on
L2-ARCTIC (24 learners) and on the Archive's 972 learners of other first languages. For a window, the AUC with and without
the limit and, for a fine-tuned recognizer, (its change under the limit) minus (the base's change under the same limit).
For layers put back (fine-tuned recognizers only: the base with the base's layers is the base), the variant minus the
run, the variant minus the base, and the share of the loss recovered, (variant - run) / (base - run) within each draw.
95 % over DRAWS resamplings of speakers and of prompts (words on the Archive), the same for every recognizer and suffix.

On the GPU: scores (gpu_score.error_scores) and every draw's AUC (gpu_bootstrap.StrataGPU). The draws are the same numpy draws as
before (core_eval.py's, and here the 972 learners' speaker counts, seed 0), so that the published intervals are reproduced exactly.
Also the shared pieces of the evaluations that read the same two test sets (attend_eval.py, contrast_eval.py …): others_scores,
SPEAKER_DRAWS, two_aucs.

Usage (run.sh): python window_eval.py /data /out <suffix, e.g. @a12-17-24 or @b17-24h; a bare 12-17-24 is @a12-17-24> …
  [-- <fine-tuned run> …]
Writes <out>/saa/windows.json (@a) and <out>/saa/swaps.json (@b). Scores are cached like core_eval.py's and others_eval.py's.
"""
import json
import sys

arguments = sys.argv[3:]
sys.argv = sys.argv[:3]
import numpy as np

from core_eval import SETS, U, WL, WU, WW, data, l_err, l_ph, li, out, scores, ui, unit_errors_many, unit_w, units
from gpu_bootstrap import StrataGPU, grid_factors
from gpu_score import error_scores

SUFFIXES = [s if s.startswith("@") else f"@a{s}" for s in (arguments[:arguments.index("--")] if "--" in arguments else arguments)]
assert all(s[1:2] in ("a", "b") for s in SUFFIXES), f"suffixes are @a… or @b…: {SUFFIXES}"
TUNED = arguments[arguments.index("--") + 1:] if "--" in arguments else ["k-neutral-cl11-s0", "k-synth-cl11-s0"]
DRAWS = 1000
others = json.loads((out / "saa-others" / "speakers.json").read_text(encoding="utf8"))
ids = sorted(others)
heard = unit_errors_many([others[s]["transcript"] for s in ids])
cache = out / "saa-others" / "scores"
_rng = np.random.default_rng(0)  # the 972 learners' speaker draws, as every script drew them (seed 0, nothing drawn before)
SPEAKER_DRAWS = np.array([np.ones(len(ids))] + [np.bincount(_rng.integers(0, len(ids), len(ids)), minlength=len(ids)).astype(float)
                                                  for _ in range(DRAWS)])
ARCTIC = [(WL[:DRAWS + 1], li), (WU[:DRAWS + 1], ui)]  # a position's weight: its speaker's count times its prompt's
LEARNERS = grid_factors(SPEAKER_DRAWS, WW[:DRAWS + 1], unit_w)  # a sound's weight: its speaker's count times its word's


def others_scores(run):
    """The 972 learners' scores of a run (speakers x sounds), cached in others_eval.py's place and format."""
    f = cache / f"{run}.npy"
    if not f.exists():
        got = error_scores(data, out, run, [("saa-others", s, units) for s in ids])
        cache.mkdir(parents=True, exist_ok=True)
        np.save(f, np.array([np.full(len(units), np.nan) if r is None else r for r in got]))
    return np.load(f)


def two_aucs(arctic, there, reliable=True):
    """The paper's AUC of every draw on L2-ARCTIC (scores at its positions) and on the 972 learners (speakers x sounds; the
    reliable sounds, or every sound of the mask `reliable` when it is an array)."""
    mask = SETS["reliable"] if reliable is True else reliable
    return {"L2-ARCTIC": StrataGPU(arctic, l_err, l_ph).auc(ARCTIC),
            "new learners": StrataGPU(np.where(mask, there, np.nan).ravel(), heard.ravel(), np.tile(U, len(ids))).auc(LEARNERS)}


def interval(values):
    return [round(float(v), 4) for v in (values[0], *np.nanpercentile(values[1:], [2.5, 97.5]))]


def window_rows(auc, spec):
    """Attention limited (@a<spec>): each recognizer limited against free, and a fine-tuned one's change beyond the base's."""
    rows = {}
    for model in ["base"] + TUNED:
        free, limited = auc.get(model), auc.get(f"{model}@a{spec}")
        if free is None or limited is None:
            continue
        row = rows[model] = {}
        for corpus in free:
            row[corpus] = {"free": interval(free[corpus]), "limited": interval(limited[corpus]), "limited - free": interval(limited[corpus] - free[corpus])}
            base = auc.get(f"base@a{spec}")
            if model != "base" and base is not None:
                row[corpus]["gain of the limit, beyond the base's"] = interval((limited[corpus] - free[corpus]) - (base[corpus] - auc["base"][corpus]))
                row[corpus]["limited - base, free"] = interval(limited[corpus] - auc["base"][corpus])
    return rows


def swap_rows(auc, spec):
    """Layers put back to the base's (@b<spec>): each fine-tuned run's variant against the run and the base."""
    rows = {}
    for model in TUNED:
        run, variant, base = auc.get(model), auc.get(f"{model}@b{spec}"), auc.get("base")
        if run is None or variant is None or base is None:
            continue
        rows[model] = {}
        for corpus in run:
            v, r, b = variant[corpus], run[corpus], base[corpus]
            share = np.divide(v - r, b - r, out=np.full(len(v), np.nan), where=b != r)
            rows[model][corpus] = {"variant": interval(v), "variant - run": interval(v - r), "variant - base": interval(v - b),
                                   "share of the loss recovered": interval(share)}
    return rows


if __name__ == "__main__":
    runs = [r for model in ["base"] + TUNED
            for r in [model] + [model + s for s in SUFFIXES if model != "base" or s.startswith("@a")]]
    auc = {}
    for run in runs:
        arctic = scores(run)[1]
        if arctic is None:
            print(run, "has no outputs on L2-ARCTIC: left out", flush=True)
            continue
        auc[run] = two_aucs(arctic["l2a"], others_scores(run))
        print(run, {k: round(float(v[0]), 4) for k, v in auc[run].items()}, flush=True)
    for kind, file, rows_of in (("a", "windows.json", window_rows), ("b", "swaps.json", swap_rows)):
        report = {s[2:]: rows_of(auc, s[2:]) for s in SUFFIXES if s[1] == kind}
        if not report:
            continue
        target = out / "saa" / file
        previous = json.loads(target.read_text(encoding="utf8")) if target.exists() else {}
        target.write_text(json.dumps(previous | report, indent=1), encoding="utf8")
        for spec, rows in report.items():
            for model, row in rows.items():
                for corpus, r in row.items():
                    print(f"{kind}{spec:9} {model:20} {corpus:13}", " | ".join(f"{k}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for k, v in r.items() if k != "free"), flush=True)
