# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Every training run's configuration and validation curve, in one file: what the paper's run table and precision figure read.
A run whose folder is gone keeps what was read before. Runs named x-* are private trials on synthetic speech, never read.

Usage (score_cached.sh): python training_logs.py <folder of runs> <training_logs.json>
"""
import json
import sys
from pathlib import Path

runs, target = Path(sys.argv[1]), Path(sys.argv[2])
OPTIONS = ("epochs", "steps", "lr", "seed", "unfreeze", "unfreeze_every", "llrd", "l2sp", "batch_seconds", "init", "freeze_bottom", "crctc", "mask_time_prob", "fp32", "train_top", "replay_fr",
           "replay_set", "no_augment", "native_set", "chunk_ms", "no_native", "encoder", "layer_weights", "layer_init", "mix_lr_scale")
kept = json.loads(target.read_text(encoding="utf8")) if target.exists() else {}
for d in sorted(runs.iterdir()):
    if d.name.startswith(("x-", "_")) or not (d / "config.json").exists() or not (d / "log.jsonl").exists():
        continue
    rows = [json.loads(x) for x in (d / "log.jsonl").read_text(encoding="utf8").splitlines()]
    config = json.loads((d / "config.json").read_text(encoding="utf8"))
    kept[d.name] = {"config": {k: config[k] for k in OPTIONS if config.get(k) not in (None, "", False)}, "seconds": sum(x.get("seconds", 0) for x in rows if "epoch" in x),
                    "hours": {x["split"]: x["hours"] for x in rows if "split" in x},
                    "log": [{k: x[k] for k in ("epoch", "step", "total", "val_per", "frame_entropy", "best_val_per", "stopped") if k in x} for x in rows if "val_per" in x or "best_val_per" in x or "stopped" in x]}
target.write_text(json.dumps(kept, indent=0), encoding="utf8")
print(len(kept), "training runs")
