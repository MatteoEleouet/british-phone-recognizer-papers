# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Joins replay sets into one (finetune.py --replay-set), e.g. synthetic errors and L2-ARCTIC's human transcriptions:
python mix_sets.py /data /out <name> <set>[:<hours>] …   (hours: a random share of the set, or the set
repeated when it has fewer). Validation: the first set's.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np

out, name, parts = Path(sys.argv[2]), sys.argv[3], sys.argv[4:]
rng = random.Random(0)
labels, audio, keys = [], [], []
for j, part in enumerate(parts):
    s, _, hours = part.partition(":")
    rows = {l["id"]: l for l in json.loads((out / "asr" / f"{s}_labels.json").read_text(encoding="utf8"))}
    z = np.load(out / "asr" / f"audio-{s}-train.npz", allow_pickle=False)
    flat, off, ks = z["audio"], z["offsets"], [str(k) for k in z["keys"]]
    order = list(range(len(ks))); rng.shuffle(order)
    got, n = 0, 0
    while n < len(order) if not hours else got < float(hours) * 57.6e6:
        i, turn = order[n % len(order)], n // len(order)
        w = flat[off[i]:off[i + 1]].astype(np.float16)
        n += 1
        got += len(w); audio.append(w); keys.append(f"{s}/{ks[i]}/{turn}")
        labels.append({"corpus": s, "id": keys[-1], "ids": rows[ks[i]]["ids"], "split": "fr-train"})
    print(s, round(got / 57.6e6, 2), "h", flush=True)
    if j == 0:
        (out / "asr" / f"audio-{name}-val.npz").write_bytes((out / "asr" / f"audio-{s}-val.npz").read_bytes())
        labels += [l for l in rows.values() if l["split"] == "fr-val"]
np.savez(out / "asr" / f"audio-{name}-train.npz", keys=np.array(keys), audio=np.concatenate(audio), offsets=np.cumsum([0] + [len(w) for w in audio]))
(out / "asr" / f"{name}_labels.json").write_text(json.dumps(labels), encoding="utf8")
