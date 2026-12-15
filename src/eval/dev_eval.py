# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised run (GPU_VERIFY=1) finished unstopped 2026-12-14; scores, alignments and every draw's AUC on CUDA; output identical to the saved JSON (GPU_PORT.md).
"""The development set of round L (METHODOLOGY.md §4.24): recipes are chosen here, never on the two test corpora.

speechocean762's official test half (OpenSLR 101: 2 500 sentences, 125 Mandarin-L1 speakers): consonants of the
canonical CMU reading, an error where the experts' majority heard another sound (mispronunciations of the authors'
scores.json). Phone-stratified AUC of minus the log posterior ratio, broad symbols merged (saa_common.merged); 95 %
intervals of the difference from the first run given, over 2 000 resamples of speakers and sentences together.

Usage (run.sh): python dev_eval.py /data /out <run> …   Scores cached in <out>/core/dev-<run>.npz; writes
<out>/core/dev.json. Not valid for recognizers trained on speechocean762 (KoelLabs, r12).
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from l2a_positions import CONSONANTS
from layer_probe import load_ctc
from gpu_bootstrap import StrataGPU
from gpu_score import Merger, score
from saa_common import broad, vocab_of

DECIMALS = int(os.environ.get("DECIMALS", 4))
data, out, runs = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
SO = data / "speechocean762"
ARPA = {"AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ", "EH": "ɛ", "ER": "ɚ", "EY": "eɪ",
        "IH": "ɪ", "IY": "iː", "OW": "oʊ", "OY": "ɔɪ", "UH": "ʊ", "UW": "uː", "B": "b", "CH": "tʃ", "D": "d", "DH": "ð",
        "F": "f", "G": "ɡ", "HH": "h", "JH": "dʒ", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p",
        "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ"}
vocab, blank = vocab_of(data, "base")
sentences = json.loads((SO / "github-update" / "scores.json").read_text(encoding="utf8"))
items, speaker, sentence, phone, error = [], [], [], [], []
for line in (SO / "speechocean762" / "test" / "wav.scp").read_text(encoding="utf8").splitlines():
    uid, rel = line.split()
    units, wrong = [], []
    for w in sentences[uid]["words"]:
        marked = {m["index"] for m in w.get("mispronunciations", [])}
        for k, p in enumerate(w["phones"]):
            units.append(ARPA[re.sub(r"\d", "", p)]); wrong.append(k in marked)
    keep = [k for k, u in enumerate(units) if u in CONSONANTS]
    items.append((SO / "speechocean762" / rel, units, keep))
    speaker += [uid[:5]] * len(keep); sentence += [" ".join(w["text"] for w in sentences[uid]["words"])] * len(keep)
    phone += [broad(units[k]) for k in keep]; error += [wrong[k] for k in keep]
speaker, sentence, phone, error = np.array(speaker), np.array(sentence), np.array(phone), np.array(error)


@torch.no_grad()
def scores(run):
    f = out / "core" / f"dev-{run}.npz"
    if f.exists():
        return np.load(f)["score"]
    source = "facebook/wav2vec2-xlsr-53-espeak-cv-ft" if run == "base" else out / "asr" / "runs" / run / "ckpt-best"
    model = load_ctc(source).to("cuda").eval()
    merge = Merger(vocab, blank, ("base", len(vocab)))
    res = []
    for start in range(0, len(items), 48):
        block, lps = items[start:start + 48], []
        for path, _, _ in block:
            wav, sr = sf.read(path, dtype="float32")
            assert sr == 16000, path
            wav = torch.from_numpy(wav).to("cuda")
            wav = (wav - wav.mean()) / torch.sqrt(wav.var(unbiased=False) + 1e-7)
            lps.append(merge(model(wav[None]).logits[0].double().log_softmax(-1)))
        for (_, _, keep), s in zip(block, score(lps, [[broad(u) for u in units] for _, units, _ in block], merge.names)[0]):
            res.append(s[keep, 0])
    del model; torch.cuda.empty_cache()
    res = np.concatenate(res); f.parent.mkdir(exist_ok=True); np.savez(f, score=res)
    return res


all_scores = {r: scores(r) for r in runs}
rng = np.random.default_rng(0)  # the published draws: numpy's generator, seed 0, the same order (counts only; the AUCs on the GPU)
(su, si), (tu, ti) = np.unique(speaker, return_inverse=True), np.unique(sentence, return_inverse=True)
count = lambda n: np.bincount(rng.integers(0, n, n), minlength=n)
draws = [(np.ones(len(su)), np.ones(len(tu)))] + [(count(len(su)), count(len(tu))) for _ in range(2000)]
factors = [(np.array([d[0] for d in draws], dtype=float), si), (np.array([d[1] for d in draws], dtype=float), ti)]
A = {r: StrataGPU(s, error, phone).auc(factors) for r, s in all_scores.items()}
print(len(items), "sentences,", len(su), "speakers,", len(error), "consonants,", int(error.sum()), "errors")
report = {}
for r in runs:
    d = A[r] - A[runs[0]]
    report[r] = {"AUC": round(float(A[r][0]), DECIMALS), f"minus {runs[0]}": [round(float(d[0]), DECIMALS)] + [round(float(x), DECIMALS) for x in np.percentile(d[1:], [2.5, 97.5])]}
    print(r, report[r], flush=True)
(out / "core" / "dev.json").write_text(json.dumps(report, indent=1), encoding="utf8")
