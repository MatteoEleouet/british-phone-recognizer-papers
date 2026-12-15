# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""L2-ARCTIC's human transcriptions from the 12 training learners of METHODOLOGY.md §4.32, as a replay set (finetune.py).
Left out: the six learners recipes are chosen on and the six held-out ones. 120 utterances of the 12 serve as the set's
own validation. A third of the evaluation's sentences (60 of 181) is left out too, whoever reads them: every one of them
is otherwise heard in training (§4.34).

Usage (run_cpu.sh): python learner_sets.py /data /out   Writes l2a/unseen.json, asr/l2a12_labels.json and audio-l2a12-{train,val}.npz.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[2]) / "asr"
CHOOSE = {"ZHAA", "TXHC", "TNI", "YKWK", "NJS", "TLV"}
labels = {l["id"]: l for l in json.loads((out / "l2a_labels.json").read_text(encoding="utf8"))}
sentences = sorted({u["utt"] for u in json.loads((out.parent / "l2a" / "utterances.json").read_text(encoding="utf8"))["utterances"].values()})
unseen = set(random.Random(0).sample(sentences, 60))
(out.parent / "l2a" / "unseen.json").write_text(json.dumps(sorted(unseen)), encoding="utf8")
sentence = lambda uid: uid.split("_", 1)[1].rsplit("-", 1)[0]
rows = []
for split in ("train", "val"):
    z = np.load(out / f"audio-l2a-{split}.npz", allow_pickle=False)
    flat, off = z["audio"], z["offsets"]
    rows += [(str(k), flat[off[i]:off[i + 1]]) for i, k in enumerate(z["keys"]) if str(k).split("_")[0] not in CHOOSE and sentence(str(k)) not in unseen]
random.Random(0).shuffle(rows)
kept = []
for split, part in (("val", rows[:120]), ("train", rows[120:])):
    np.savez(out / f"audio-l2a12-{split}.npz", keys=np.array([k for k, _ in part]), audio=np.concatenate([w for _, w in part]).astype(np.float16),
             offsets=np.cumsum([0] + [len(w) for _, w in part]))
    kept += [{**labels[k], "split": f"fr-{split}"} for k, _ in part]
    print(split, len(part), "utterances,", round(sum(len(w) for _, w in part) / 57.6e6, 2), "h,", sorted({k.split("_")[0] for k, _ in part}))
(out / "l2a12_labels.json").write_text(json.dumps(kept), encoding="utf8")
