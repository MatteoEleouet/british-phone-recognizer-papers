# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised run (GPU_VERIFY=1) finished unstopped 2026-12-14; scores, alignments and every draw's AUC on CUDA; output identical to the saved JSON (GPU_PORT.md).
"""Errors caught against learners' right units flagged on the Speech Accent Archive, at every severity: core_eval.py's
measure (c), « one shift of the per-phone calibration thresholds », swept instead of read at 5 %. On the GPU: every severity of the
grid at once.

Usage (score_cached.sh, through run.sh): python curves.py /data /out <results folder>   Writes curves.json (points, no resampling).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/src")
results = Path(sys.argv[3]); sys.argv = sys.argv[:3]
import numpy as np
import torch

from core_eval import ARMS, ENOUGH, RATE, SETS, U, cal_ph, er, french, out, scores

R = SETS["reliable"]
GRID = [round(x, 3) for x in np.arange(0.005, 0.3001, 0.005)]
g = lambda x: torch.as_tensor(np.asarray(x), device="cuda")
report = {}
for arm in ("base", "KoelLabs", "KoelLabs + base", "neutral 10.87 h", "synth 10.87 h", "wide 10.87 h"):
    rows, used = [], []
    for run in ARMS[arm]:
        if not (out / "core" / f"{run}.npz").exists():
            continue
        _, s = scores(run); used.append(run)
        cal = g(s["cal"])
        everyone = torch.nanquantile(cal, 1 - RATE)
        limit = torch.stack([torch.nanquantile(cal[g(cal_ph == p)], 1 - RATE) if (cal_ph == p).sum() >= ENOUGH else everyone for p in U])
        d = g(s["saa"][: len(french)]) - limit[None]
        right = torch.sort(d[g(R[None] & ~er) & ~torch.isnan(d)]).values
        wrong = d[g(R[None] & er)]
        n = len(right)
        at = torch.searchsorted(torch.arange(1, n + 1, dtype=torch.float64, device="cuda"), (1 - g(GRID)) * n).clamp(max=n - 1)
        rows.append((wrong[None] > right[at][:, None]).double().mean(1))
    if rows:
        report[arm] = {"runs": used, "errors caught": [round(float(x), 4) for x in torch.stack(rows).mean(0)]}
(results / "curves.json").write_text(json.dumps({"right units flagged": GRID, "arms": report}, indent=1), encoding="utf8")

from core_eval import L2A, en, england, l_err, l_spk, meta  # noqa: E402  (the sizes of the two test sets)

S = SETS
counts = {"archive": {"french learners": len(french), "england natives": len(england), "units": int(len(U)), "reliable units": int(R.sum()),
                      "contrast units": int(S["contrasts"].sum()), "learner positions, reliable": int(R.sum()) * len(french),
                      "learner errors, reliable": int(er[:, R].sum()), "learner errors, contrasts": int(er[:, S["contrasts"]].sum()),
                      "learner errors, taught phones": int(er[:, S["taught phones"]].sum()), "learner errors, other phones": int(er[:, S["other phones"]].sum()),
                      "native units heard otherwise, reliable": int(en[:, R].sum())},
          "l2arctic": {"positions": len(L2A), "errors": int(l_err.sum()), "speakers": int(len(np.unique(l_spk))), "utterances": len(meta["utterances"]),
                       "prompts": len({u["utt"] for u in meta["utterances"].values()})}}
(results / "test_counts.json").write_text(json.dumps(counts, indent=1), encoding="utf8")
print(counts)
