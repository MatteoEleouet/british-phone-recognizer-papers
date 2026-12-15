# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED
"""The synthetic bench under degradation (METHODOLOGY.md §4.56), as the paper reads it: per condition, the share of asked errors
flagged by the base, the free run and the limited run, and limited - free with a 95 % interval from a paired bootstrap (voices,
then changes within a voice; the same draws for both recognizers; 2 000 draws, seed 0). Reads the bench's per-change rows; writes a
subset with neutral names and no voice names, for the paper's result folder.

The draws are made on the host as before (numpy's generator, seed 0: voices with replacement, then for each pick of a voice its
changes with replacement, in the same order); they become a draws x changes table of counts, and each draw's mean and the
percentiles are computed on the GPU.

Usage (run.sh): python synth_degraded.py /data /out <prefix>
Reads <out>/saa/<prefix>-deg-<condition>.json (the bench's local reader names the prefix) and writes <out>/saa/synth-degraded.json.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

DEV = "cuda"
out = Path(sys.argv[2])
RUNS = {"base": "base", "free run": "k-synth-cl11-s0", "limited run": "k-synth-a3m-cl11-s0@a3-9-16"}
KEY = "at 5 % flagged in error-free British takes"
DRAWS = 2000
result = {}
for condition in ("clean", "phone", "room", "babble"):
    d = json.loads((out / "saa" / f"{sys.argv[3]}-deg-{condition}.json").read_text(encoding="utf8"))
    entry = {name: d[run][KEY]["asked errors flagged"][:3] for name, run in RUNS.items()}
    rows = {name: {r[0]: (r[1], r[2]) for r in d[run]["rows"]} for name, run in RUNS.items()}
    changes = sorted(rows["limited run"])
    assert changes == sorted(rows["free run"]), condition
    by_voice = defaultdict(list)
    for c in changes:
        assert rows["limited run"][c][0] == rows["free run"][c][0]
        by_voice[rows["limited run"][c][0]].append(rows["limited run"][c][1] - rows["free run"][c][1])
    sizes = [len(v) for v in by_voice.values()]
    start = np.concatenate([[0], np.cumsum(sizes)[:-1]])  # each voice's first change in the concatenation
    values = torch.tensor([x for v in by_voice.values() for x in v], dtype=torch.float64, device=DEV)
    rng = np.random.default_rng(0)
    draw_of, item_of = [], []
    for b in range(DRAWS):  # index generation only: the same calls in the same order as the former loop
        pick = rng.choice(len(sizes), len(sizes))
        items = np.concatenate([start[i] + rng.choice(sizes[i], sizes[i]) for i in pick])
        draw_of.append(np.full(len(items), b))
        item_of.append(items)
    weights = torch.zeros((DRAWS, len(values)), dtype=torch.float64, device=DEV)
    weights.index_put_((torch.as_tensor(np.concatenate(draw_of), device=DEV), torch.as_tensor(np.concatenate(item_of), device=DEV)),
                       torch.ones(sum(map(len, item_of)), dtype=torch.float64, device=DEV), accumulate=True)
    boot = (weights @ values) / weights.sum(1)
    low, high = torch.quantile(boot, torch.tensor([0.025, 0.975], dtype=torch.float64, device=DEV)).tolist()
    entry["limited run - free run"] = [round(float(values.mean()), 4), round(low, 4), round(high, 4)]
    entry["changes"] = len(changes)
    result[condition] = entry
    print(condition, entry)
(out / "saa" / "synth-degraded.json").write_text(json.dumps(result, indent=1), encoding="utf8")
