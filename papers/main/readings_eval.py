# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED (2026-12-15, supervised run q0172, 9 min, not stopped by the watchdog): forward passes with patches, KL, alignments and shares on CUDA.
"""Two descriptive readings for the merged paper (paper_main), asked by its independent review; no training, nothing chosen.
Writes paper_main/results/readings.json, read by make_tables.py.

1. « drift »: how far the outputs of the base fine-tuned on TIMIT (hand or dictionary labels, two seeds each; METHODOLOGY.md §4.77)
   moved from the base's, as mech/drift_kl.py measures it: the mean over frames of KL(base || run) on the same 400 L2-ARCTIC
   utterances (random.Random(0), drift_kl.py's sample), from the stored outputs; the British runs (dictionary labels and
   contradictions, three seeds each; the output layer trained alone) are read the same way for comparison.
2. « patched »: what the fine-tuned recognizer (dictionary labels, seed 0) writes at the 972 new learners' errors when the base's
   activations are patched in (eval/patch_eval.py's patches, METHODOLOGY.md §4.75): the residual stream after layer 4, 8, 12, 16,
   20 or 24, or the attention outputs of layers 9-16 together. The greedy output of each patched forward pass (argmax per frame,
   repeats merged, blank dropped, the base's symbols), then paper/second_opinion.py's « written » shares (dictionary phone, phone
   heard) on the reliable places, with 1000 draws of learners and words (seed: second_opinion.py's generator after its test sets).
   Known answers: the unpatched row and the base reproduce the greedy outputs cached by second_opinion.py (share of identical
   strings reported).

On the GPU: the forward passes and hooks (as patch_eval.py), the KL, the alignments (align_many) and the shares over draws.

Usage: RESULTS_DIR=<papers/main/results> CACHE_DIR=<papers/v1/data/scores> ./gpuq.sh submit -- papers/main/readings_eval.py /results /cache
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, "/src/papers/v1")
import second_opinion as so  # noqa: E402  (reads /data /out /results /cache from argv; its test sets and draws)
import numpy as np  # noqa: E402
import torch  # noqa: E402

import gpu_audio  # noqa: E402
from core_eval import L2A, data, out  # noqa: E402
from gpu_bootstrap import align_many  # noqa: E402
from gpu_score import log_post, raw_logits, vocab_and_merger  # noqa: E402
from layer_probe import load_ctc  # noqa: E402
from logits_store import has_logits  # noqa: E402
from saa_common import segs  # noqa: E402

DEV = "cuda"
results = so.results


def refuse(*_a, **_k):
    raise SystemExit("a run is missing from the cache; readings_eval.py reads cached outputs only")


so.scored = refuse
report = {"note": "descriptive, asked after every result was known"}

# ---- 1. Output drift of the TIMIT fine-tunings -----------------------------------------------------------------------------------
sample = random.Random(0).sample(sorted({u for u, _, _ in L2A}), 400)  # drift_kl.py's sample
logits = out / "logits"
BASE = {}


@torch.no_grad()
def kl_from_base(run):
    total = torch.zeros((), dtype=torch.float64, device=DEV); frames = 0
    for u in sample:
        path = logits / run / "l2a" / f"{u}.bin"
        if not has_logits(path):
            return None
        if u not in BASE:
            BASE[u] = log_post(raw_logits(logits / "base" / "l2a" / f"{u}.bin"))
        p, q = BASE[u], log_post(raw_logits(path))
        if p.shape != q.shape:
            return None
        total += (p.exp() * (p - q)).sum(); frames += len(p)
    return float(total) / frames


RUNS = [f"k-timit{k}-s{s}" for k in ("dict", "hand") for s in (0, 1)] + [f"k-{k}-cl11-s{s}" for k in ("neutral", "synth") for s in range(3)] + ["k-head-cl11-s0"]
report["drift, mean frame KL(base || run) on 400 L2-ARCTIC utterances"] = {r: kl_from_base(r) for r in RUNS}
print(json.dumps(report), flush=True)
old = json.loads((out / "saa" / "drift-kl.json").read_text(encoding="utf8"))["recognizers"]
report["check: drift-kl.json's value for the same runs"] = {r: old[r]["learners"] for r in RUNS if r in old}

# ---- 2. What the patched fine-tuned recognizer writes ---------------------------------------------------------------------------
BASE_ID, FT = "facebook/wav2vec2-xlsr-53-espeak-cv-ft", "k-neutral-cl11-s0"
MIDDLE = list(range(9, 17))
PATCHES = [("fine-tuned", None)] + [(f"residual after layer {l}", ("residual", l)) for l in (4, 8, 12, 16, 20, 24)] + [("attention 9-16", ("attention", tuple(MIDDLE)))]
base = load_ctc(BASE_ID).to(DEV).eval()
ft = load_ctc(out / "asr" / "runs" / FT / "ckpt-best").to(DEV).eval()
first = lambda o: o[0] if isinstance(o, tuple) else o
kept, rows_now = {}, []


def keep(key):
    def hook(module, args, output):
        kept[key] = first(output).detach().clone()
    return hook


def patch(kind, l):
    def hook(module, args, output):
        rows = [r for r, p in enumerate(rows_now) if p is not None and p[0] == kind and l in (p[1] if kind == "attention" else (p[1],))]
        if rows:
            t = first(output); t[rows] = kept[(kind, l)].to(t.dtype)
        return output
    return hook


for l in range(1, 25):
    base.wav2vec2.encoder.layers[l - 1].register_forward_hook(keep(("residual", l)))
    ft.wav2vec2.encoder.layers[l - 1].register_forward_hook(patch("residual", l))
for l in MIDDLE:
    base.wav2vec2.encoder.layers[l - 1].attention.register_forward_hook(keep(("attention", l)))
    ft.wav2vec2.encoder.layers[l - 1].attention.register_forward_hook(patch("attention", l))
vocab, blank, _ = vocab_and_merger(data, out, "base")
symbol = {}
for t, i in vocab.items():
    symbol.setdefault(i, "" if t.startswith("<") or t in ("|", "[PAD]", "[UNK]", "sil", " ") else t)


def greedy(lg):
    b = lg.argmax(-1)
    b = b[(b != torch.cat([b.new_full((1,), -1), b[:-1]])) & (b != blank)].tolist()
    return "".join(symbol.get(k, "") for k in b)


@torch.no_grad()
def texts_of(x):
    kept.clear()
    base_logits = base(x[None]).logits[0]
    hidden = ft.wav2vec2.feature_projection(ft.wav2vec2.feature_extractor(x[None]).transpose(1, 2))[0]
    rows_now[:] = [p for _, p in PATCHES]
    h = ft.wav2vec2.encoder(hidden.expand(len(rows_now), -1, -1).contiguous())
    lg = ft.lm_head(h.last_hidden_state if hasattr(h, "last_hidden_state") else h[0])
    rows_now.clear()
    return {name: greedy(lg[k]) for k, (name, _) in enumerate(PATCHES)} | {"base": greedy(base_logits)}


new = so.new
T = {name: {} for name, _ in PATCHES + [("base", None)]}
for n, s in enumerate(new):
    x = gpu_audio.load(out / "saa-others" / "wav" / f"{s}.wav")
    for name, t in texts_of(x).items():
        T[name][s] = t
    if n % 100 == 0:
        print(n, "of", len(new), "learners", flush=True)
_, cached_base = so.load("base"); _, cached_ft = so.load(FT)
report["check: share of greedy strings identical to the cached ones"] = {
    "base": float(np.mean([T["base"][s] == cached_base[s] for s in new])), "fine-tuned": float(np.mean([T["fine-tuned"][s] == cached_ft[s] for s in new]))}
transcripts = [so.others[s]["transcript"] for s in new]
at_heard = align_many(so.canon, [segs(t) for t in transcripts])
d = [(np.ones(len(new)), np.ones(so.nw))] + [(so.count(len(new)), so.count(so.nw)) for _ in range(1000)]
W = {name: so.written_shares(so.written_many(transcripts, [T[name][s] for s in new], at_heard), d, so.PLACES["reliable"]) for name in T}
report["written at the 972 learners' errors (dictionary phone, phone heard)"] = {
    name: {"dictionary phone": so.q(v[:, 0]), "phone heard": so.q(v[:, 1]), "dictionary phone, minus fine-tuned": so.q(v[:, 0] - W["fine-tuned"][:, 0]),
           "dictionary phone, minus base": so.q(v[:, 0] - W["base"][:, 0])} for name, v in W.items()}
(results / "readings.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
print(json.dumps(report, ensure_ascii=False)[:5000], flush=True)
