# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Scores of recognizers whose raw outputs are still on disk, with the final notation (saa_common.merged) for every one of
them, and what each writes on the Speech Accent Archive. Reads precomputed/logits, writes to its own cache.

Per run, in <cache>/<run>.npz: « l2a », the log posterior ratio of every canonical unit of every L2-ARCTIC utterance
(utterances in sorted order, flat); « saa », the same for the Archive (French learners, then England natives). In
<cache>/<run>.decoded.json: the greedy output of every Archive speaker, in the recognizer's own symbols.
A recognizer's Archive scores are only computed when it is in CLEAN: those of recognizers trained on OpenSLR 83 before
the filter are contaminated by the Archive's paragraph and must never be read.

On the GPU: the scores (gpu_score.score_fast, as gpu_score.error_scores: saa_common.unit_scores' « lpr », equal to the former CPU ones to rounding) and
the greedy outputs (argmax on CUDA).

Usage (extra.sh): CACHE_DIR=<cache> ./run.sh paper/rescore.py /cache [run …]   Runs already in the cache are skipped.
       CACHE_DIR=<cache> ./run.sh paper/rescore.py /cache decode <run>   Only the greedy output, for a run whose scores core_eval.py cached.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from gpu_score import log_post, raw_logits, score_fast, vocab_and_merger
from logits_store import has_logits
from saa_common import GBPHONE_ARPA, paragraph_reading, recognizer_vocab

data, out = Path(sys.argv[1]), Path(sys.argv[2])
cache = Path(sys.argv[3]) if len(sys.argv) > 3 else None  # imported by extra_eval.py and scoring_checks.py for its lists
PUBLIC = ["base", "koel", "gbphone", "zipa", "xeus", "powsm"]
HUMAN = ["r11-head-l2a-only", "r11-lpft-l2a-only", "r12-head-human", "r12-lpft-human"]
LATE = ["l-asr-s0", "app-base", "app-synth"]
WINDOWS = ["base-w2000", "base-w1000", "base-w500", "base-w300"]
CLEAN = PUBLIC + HUMAN + LATE + WINDOWS + ["base-broad", "kb-fused", "kb-arith"]
EARLIER = ["f1-lpft", "f1-lpft-s1", "f1-lpft-s2", "r5-lpft-l2a", "r5-lpft-l2a-s1", "r5-lpft-l2a-s2", "f1-head", "f1-head-s1", "f1-head-s2", "f1-full-8ep",
           "f1-lpft-llrd", "f1-lpft-llrd-fr20", "f1-lpft-llrd-ml20", "f1-head-fr20", "wise-f1-lpft-0.25", "wise-f1-lpft-0.5", "wise-f1-lpft-0.75",
           "c1-lpft-b500-w500", "c1-lpft-b1000-w1000", "w2vbert-probe", "d1-lpft-synth", "d1-lpft-synth-s1", "f1-lw2-head", "f1-lw2-head-l2a", "r5-head-l2a",
           "r5-head-l2a-s1", "r5-head-l2a-s2", "r5-lpft-llrd-l2a", "r1-full-fp32", "r1-full", "r1-head", "r1-llrd", "r1-lpft", "r1-lpft-llrd", "r1-lpft-llrd-fr20"]
speakers = json.loads((out / "saa" / "speakers.json").read_text(encoding="utf8"))
units = paragraph_reading(data)[0]
PEOPLE = [s for g in ("french", "england") for s in sorted(s for s, v in speakers.items() if g in v["groups"])]
meta = json.loads((out / "l2a" / "utterances.json").read_text(encoding="utf8"))
UTT = sorted(meta["utterances"])


def names_of(run):
    """Token id -> symbol written (empty for special tokens), and the blank id; as saa_eval.py."""
    vocab, blank = recognizer_vocab(data, out, run)
    return {i: ("" if t.startswith("<") or t in ("|", "[PAD]", "[UNK]", "sil") else GBPHONE_ARPA.get(t, t) if run == "gbphone" else t) for t, i in vocab.items()}, blank


@torch.no_grad()
def decode(run, sid, names=None):
    """The greedy output of one Archive recording: the argmax of its raw outputs on the GPU, repeats and blanks dropped."""
    names, blank = names or names_of(run)
    b = torch.as_tensor(raw_logits(out / "logits" / run / "saa" / f"{sid}.bin"), device="cuda").argmax(-1)
    b = b[(b != torch.cat([b.new_full((1,), -1), b[:-1]])) & (b != blank)].tolist()
    return "".join(names.get(int(k), "") for k in b)


@torch.no_grad()
def lpr(run, corpus, ids, block=128):
    """saa_common.unit_scores' « lpr » of every recording (merged posteriors), on the GPU: gpu_score.score_fast's first ratio, negated
    back (gpu_score.error_scores' computation, in larger blocks)."""
    readings = [units if corpus == "saa" else meta["canonical"][meta["utterances"][u]["utt"]] for u in ids]
    files = [out / "logits" / run / corpus / f"{u}.bin" for u in ids]
    for u, f in zip(ids, files):
        if not has_logits(f):
            raise SystemExit(f"{run}: no output for {corpus}/{u}")
    _, _, merge = vocab_and_merger(data, out, run)
    res = []
    for start in range(0, len(ids), block):
        lps = [merge(log_post(raw_logits(f))) for f in files[start:start + block]]
        res += [-x[:, 0] for x in score_fast(lps, readings[start:start + block], merge.names, block=block)[0]]
    return res


if __name__ == "__main__":
    cache.mkdir(parents=True, exist_ok=True)
    if sys.argv[4:5] == ["decode"]:
        named = names_of(sys.argv[5])
        (cache / f"{sys.argv[5].removeprefix('sf-')}.decoded.json").write_text(json.dumps({s: decode(sys.argv[5], s, named) for s in PEOPLE}, ensure_ascii=False, indent=0), encoding="utf8")
        sys.exit()
    for run in sys.argv[4:] or CLEAN + EARLIER:
        if (cache / f"{run}.npz").exists():
            continue
        t, res = time.time(), {}
        if run in CLEAN:
            res["saa"] = np.array(lpr(run, "saa", PEOPLE))
            named = names_of(run)
            (cache / f"{run}.decoded.json").write_text(json.dumps({s: decode(run, s, named) for s in PEOPLE}, ensure_ascii=False, indent=0), encoding="utf8")
        if run != "koel" and not run.startswith(("kb-", "base-w")):  # KoelLabs was trained on L2-ARCTIC
            res["l2a"] = np.concatenate(lpr(run, "l2a", UTT)).astype(np.float32)
        np.savez(cache / f"{run}.npz", **res)
        print(run, {k: v.shape for k, v in res.items()}, f"{time.time() - t:.0f} s", flush=True)
