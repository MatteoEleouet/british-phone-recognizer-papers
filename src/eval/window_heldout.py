# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED (q0166, supervised, 2026-12-15)
"""Paper 3's window chosen on held-out speakers (METHODOLOGY.md §4.73; reading only, the existing outputs of saa/windows.json).

Selection: among the settings of windows.json (its layer ranges x widths), the one with the largest gain beyond the base's,
G = [a(ft^window) - a(ft)] - [a(base^window) - a(base)], on L2-ARCTIC's 18 speakers outside paper 1's held-out six (ABA, ASI,
HJK, BWC, EBVS, HQTV), seed 0 (k-neutral-cl11-s0 against the base), point estimate (the paper's phone-stratified AUC on those
speakers' positions alone).
Test: the chosen setting's G on the six, for seeds 0, 1, 2 (1000 paired draws of the six speakers, drawn on the GPU, times
core_eval.py's prompt draws; the same draws for every reading), and per speaker with seed 0; on the 972 learners (window_eval.py's
draws), seed 0 (and seeds 1, 2 when their outputs exist).
Checks: the 972 learners' G of seed 0 found again in windows.json (within 1e-4). A seed whose outputs under the chosen setting are
missing stops the script with the logits.py command to run (CORPORA=l2a,saa-others).

Usage (run.sh): python window_heldout.py /data /out   Writes <out>/saa/window-heldout.json.
"""
import json
import sys

sys.argv = sys.argv[:3]
import numpy as np
import torch

from arctic_scores import arctic_scores
from core_eval import WU, l_err, l_ph, l_spk, out, ui
from gpu_bootstrap import StrataGPU
from window_eval import DRAWS, interval, others_scores, two_aucs

HELD = ["ABA", "ASI", "HJK", "BWC", "EBVS", "HQTV"]
SEEDS = ["k-neutral-cl11-s0", "k-neutral-cl11-s1", "k-neutral-cl11-s2"]
windows = json.loads((out / "saa" / "windows.json").read_text(encoding="utf8"))
settings = list(windows)
speakers = sorted(set(l_spk))
assert len(speakers) == 24 and set(HELD) <= set(speakers), speakers
in_held = np.isin(l_spk, HELD)


def auc_on(score, keep, factors):
    """The phone-stratified AUC of every draw on the positions `keep` only."""
    return StrataGPU(np.where(keep, score, np.nan), l_err, l_ph).auc(factors)


ONE = [(np.ones((1, 1)), np.zeros(len(l_spk), dtype=int))]
# The six speakers resampled (counts of 6 draws with replacement), on the GPU, seed 0; draw 0 is the estimate. Prompts: core_eval's.
g = torch.Generator(device="cuda").manual_seed(0)
picks = torch.randint(0, len(HELD), (DRAWS, len(HELD)), generator=g, device="cuda")
counts = torch.cat([torch.ones(1, len(HELD), device="cuda", dtype=torch.float64),
                    torch.nn.functional.one_hot(picks, len(HELD)).sum(1).double()]).cpu().numpy()
SIX = [(counts, np.array([HELD.index(s) if s in HELD else 0 for s in l_spk])), (WU[:DRAWS + 1], ui)]


def gain(ft, spec, keep, factors):
    a = {run: auc_on(arctic_scores(run), keep, factors) for run in ("base", f"base@a{spec}", ft, f"{ft}@a{spec}")}
    return (a[f"{ft}@a{spec}"] - a[ft]) - (a[f"base@a{spec}"] - a["base"])


report = {"settings": settings, "held-out six": HELD, "selection (18 speakers, seed 0, point estimate of G)": {}}
for spec in settings:
    report["selection (18 speakers, seed 0, point estimate of G)"][spec] = round(float(gain(SEEDS[0], spec, ~in_held, ONE)[0]), 4)
    print("selection", spec, report["selection (18 speakers, seed 0, point estimate of G)"][spec], flush=True)
chosen = max(settings, key=lambda s: report["selection (18 speakers, seed 0, point estimate of G)"][s])
report["chosen"] = chosen
print("chosen:", chosen, flush=True)
lack = [f"{ft}@a{chosen}" for ft in SEEDS if not (out / "core" / f"{ft}@a{chosen}.npz").exists()
        and not (out / "logits" / f"{ft}@a{chosen}" / "l2a.pt").exists() and not (out / "core" / "l2a-only" / f"{ft}@a{chosen}.npy").exists()]
if lack:
    print("missing outputs, run first:", *(f"CORPORA=l2a,saa-others ./run.sh logits.py {r}" for r in lack), sep="\n")
    (out / "saa" / "window-heldout.json").write_text(json.dumps(report, indent=1), encoding="utf8")
    sys.exit(2)

test = report["test"] = {}
for ft in SEEDS:
    row = test[ft] = {"G, held-out six": interval(gain(ft, chosen, in_held, SIX))}
    if ft == SEEDS[0]:
        row["G per held-out speaker"] = {s: round(float(gain(ft, chosen, l_spk == s, ONE)[0]), 4) for s in HELD}
    a = {run: two_aucs(arctic_scores(run), others_scores(run))["new learners"] for run in ("base", f"base@a{chosen}", ft, f"{ft}@a{chosen}")}
    row["G, 972 learners"] = interval((a[f"{ft}@a{chosen}"] - a[ft]) - (a[f"base@a{chosen}"] - a["base"]))
    if ft in windows[chosen]:
        stored = windows[chosen][ft]["new learners"]["gain of the limit, beyond the base's"]
        assert np.allclose(row["G, 972 learners"], stored, atol=1e-4), (ft, row["G, 972 learners"], stored)
    print(ft, json.dumps(row), flush=True)
s0 = test[SEEDS[0]]
report["predictions"] = {
    "1. the setting chosen on the 18 is a window over layers 9-16": chosen.endswith("-9-16"),
    "2. G on the six > 0 at the point estimate for all three seeds, and > 0 for at least 5 of the 6 speakers with seed 0":
        all(test[ft]["G, held-out six"][0] > 0 for ft in SEEDS) and sum(v > 0 for v in s0["G per held-out speaker"].values()) >= 5,
    "3. G on the 972 learners > 0 with its interval above zero, seed 0": s0["G, 972 learners"][1] > 0}
report["checks"] = "the 972 learners' G of each seed in windows.json found again within 1e-4"
(out / "saa" / "window-heldout.json").write_text(json.dumps(report, indent=1), encoding="utf8")
print(json.dumps(report["predictions"], indent=1), flush=True)
