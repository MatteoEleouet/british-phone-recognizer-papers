# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: posteriors, graph and CTC alignments (gpu_score.graph_scores_many, frame_tokens), every draw's AUC and shares on CUDA; reproduces connected.json bit for bit.
"""Expected readings that accept what natives say, and other scores at a fixed recognizer, on the Archive with merged
spellings: saa_variants.py and saa_scoring.py's questions asked again with the final notation, for recognizers that never
heard the Archive's paragraph. Own code, so that those two scripts stay as they are.

Readings (each unit has a list of acceptable spellings, « left out » included; CTC alignment chooses): citation forms;
« rules », weak forms and connected-speech rules (saa_common.knowledge_alternatives); « synthetic », the rules that at least
two of four synthetic British voices are heard to apply when they read the paragraph; « natives », every realization of at
least three England natives, one native's own left out when he is scored (an oracle: it is the truth's own set).
Truth: a unit is an error when its human realization is neither the citation form nor one of those native realizations.
Measures: the learners' phone-stratified AUC; then, with one limit for all units, set on citation forms so that half of
the learners' errors are caught and kept for every reading: natives' right units flagged, learners' errors caught, learners'
right units flagged. 95 % intervals: learners, natives and words resampled together (2000 draws).

Scores at a fixed recognizer (learners' phone-stratified AUC, reliable units and contrasts): the log posterior ratio minus
its mean over the England natives, or over the synthetic voices, at the same unit; the ratio against French learners' typical
substitutions only.

On the GPU: the posteriors, the alignments over readings with alternatives (gpu_score.graph_scores_many, saa_common.graph_scores'),
the CTC alignment of the citation forms (gpu_score.frame_tokens), the alignments of the transcriptions (gpu_bootstrap.align_many),
every draw's AUC (gpu_bootstrap.StrataGPU) and every draw's shares flagged. The draws are core_eval.py's and the same numpy word
draws as before (seed 3), so that the intervals are reproduced.

Usage (extra.sh): RESULTS_DIR=<results> CACHE_DIR=<cache> ./run.sh paper/connected.py /results /cache [run] …   Writes
<cache>/<run>.connected.json, then puts every cached run together in connected.json.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

results, cache, runs = Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5:]; sys.argv = sys.argv[:3]
from core_eval import ARCHIVE, SETS, U, WE, WF, broad, data, draws, england, er, french, out, speakers  # noqa: E402
from gpu_bootstrap import StrataGPU, align_many  # noqa: E402
from gpu_score import _margins, frame_tokens, graph_scores_many, log_post, raw_logits, vocab_and_merger  # noqa: E402
from logits_store import has_logits  # noqa: E402
from saa_common import PARAGRAPH, knowledge_alternatives, paragraph_reading, segs, spell  # noqa: E402

DEV = "cuda"
gpu = lambda x: torch.as_tensor(np.asarray(x), device=DEV)
VOICES = [f"phonon-{tag}{v}" for tag in ("", "slow-") for v in ("Freya", "Maeve", "Hugh", "Alfie")]
NATIVE_MIN, VOICE_MIN = 3, 2
SUBS = {"θ": ["s", "t", "f"], "ð": ["z", "d", "v"], "h": ["∅"], "ɹ": ["ʁ", "w"], "w": ["v"], "ŋ": ["n"], "z": ["s"], "v": ["f"], "d": ["t"], "ɪ": ["i"], "i": ["ɪ"],
        "ʊ": ["u"], "u": ["ʊ"], "ʌ": ["a", "œ", "ø"], "ɜ": ["œ", "ø", "ɛ"], "ə": ["ø", "œ", "e"], "a": ["ɛ", "e"], "ɒ": ["o", "ɔ"], "ɔ": ["o"], "əʊ": ["o"], "eɪ": ["e", "ɛ"],
        "tʃ": ["ʃ"], "dʒ": ["ʒ"]}  # saa_scoring.py's list, in broad symbols
units, unit_word, canon, seg_unit = paragraph_reading(data)
words = [w.strip(".,:;").lower() for w in PARAGRAPH.split()]; K = len(units)
RULES = knowledge_alternatives(words, [[units[k] for k in range(K) if unit_word[k] == w] for w in range(len(words))])

_people = french + england
_heard = [segs(speakers[s]["transcript"]) for s in _people]
real = {}
for s, h, at in zip(_people, _heard, align_many(canon, _heard)):  # what each speaker said at each unit
    r = [""] * K
    for i, j in enumerate(at):
        if j is not None:
            r[seg_unit[i]] += h[j]
    real[s] = r
CANON = ["".join(segs(u)) for u in units]


def natives(without=None):
    c = [Counter(real[s][k] for s in england if s != without) for k in range(K)]
    return [{r for r, n in c[k].items() if n >= NATIVE_MIN and r != CANON[k]} for k in range(K)]


ALL = natives(); OWN = {s: natives(s) for s in england}
accept = lambda s: OWN.get(s, ALL)
truth = {s: np.array([real[s][k] != CANON[k] and real[s][k] not in accept(s)[k] for k in range(K)]) for s in french + england}
T, N = np.array([truth[s] for s in french]), np.array([truth[s] for s in england])
# core_eval.py's word draws cover the words with a reliable unit; here every unit counts, so words are drawn again.
rng = np.random.default_rng(3); n_w = len(words); uw = np.array(unit_word)
ALLW = np.array([np.ones(K)] + [np.bincount(rng.integers(0, n_w, n_w), minlength=n_w)[uw].astype(float) for _ in draws[1:]])
LEARNERS = [(WF, np.repeat(np.arange(len(french)), K)), (ALLW, np.tile(np.arange(K), len(french)))]  # a learner's unit: speaker count x word count
q = lambda v: [round(float(v[0]), 6)] + [round(float(x), 6) for x in np.nanpercentile(v[1:], [2.5, 97.5])]
report = {"units": K, "units with a rule": sum(map(bool, RULES)),
          "citation forms not used": {g: round(float(np.mean([real[s][k] != CANON[k] for s in ids for k in range(K)])), 6) for g, ids in (("natives", england), ("learners", french))},
          "errors": {"natives": [int(N.sum()), N.size], "learners": [int(T.sum()), T.size]}, "recognizers": {}, "scores": {}}


def mean_rows(x):
    """numpy's mean over the first axis: the rows added in order, then divided."""
    return sum(x[1:], x[0]) / torch.full_like(x[0], len(x))  # an IEEE division, as numpy


def median(x):
    """numpy's median (NaN when x holds one; the two middle values averaged)."""
    if torch.isnan(x).any():
        return float("nan")
    v = torch.sort(x.flatten()).values; n = len(v)
    return float(v[n // 2]) if n % 2 else float((v[n // 2 - 1] + v[n // 2]) / 2)


@torch.no_grad()
def measures(F, E, limit):
    """Per draw: the learners' AUC, natives' right units flagged, learners' errors caught, learners' right units flagged."""
    res = np.zeros((len(draws), 4))
    res[:, 0] = StrataGPU(F.ravel(), T.ravel(), np.tile(U, len(french))).auc(LEARNERS)
    w, wf, we = gpu(ALLW), gpu(WF), gpu(WE)
    share = lambda people, M, D: (((people @ (M * D)) * w).sum(1) / ((people @ M) * w).sum(1)).cpu().numpy()
    above_f, above_e = (gpu(F) > limit).double(), (gpu(E) > limit).double()
    res[:, 1] = share(we, gpu(~N).double(), above_e)
    res[:, 2] = share(wf, gpu(T).double(), above_f)
    res[:, 3] = share(wf, gpu(~T).double(), above_f)
    return res


@torch.no_grad()
def ratios(lps, toks, rivals, owner_unit):
    """Per recording, per unit: the ratio against the best other symbol, and against the unit's typical substitutions (the best
    other symbol when it has none), each the mean over the unit's tokens of the mean over their frames; 0 without frames."""
    J = lps[0].shape[1]
    width = max(1, max(len(r) for r in rivals))
    R = gpu([r + [J] * (width - len(r)) for r in rivals]); has = gpu([bool(r) for r in rivals])
    tok_t, unit_t = gpu(toks), gpu(owner_unit)
    res = []
    for lp, o in zip(lps, frame_tokens(lps, [toks] * len(lps))):
        fr = torch.nonzero(o >= 0).flatten(); j = o[fr]
        x = lp[fr]; tok = tok_t[j]
        a = _margins(x, tok)[:, 0]
        padded = torch.cat([x, torch.full_like(x[:, :1], -torch.inf)], 1)
        b = torch.where(has[j], x.gather(1, tok[:, None])[:, 0] - padded.gather(1, R[j]).max(1).values, a)
        zero = lambda n: torch.zeros(n, dtype=torch.float64, device=DEV)
        count = zero(len(toks)).index_add_(0, j, torch.ones_like(a))
        seen = count > 0
        per = [zero(len(toks)).index_add_(0, j, m) / count.clamp(min=1) for m in (a, b)]
        n = zero(K).index_add_(0, unit_t[seen], torch.ones_like(count[seen]))
        res.append(tuple(zero(K).index_add_(0, unit_t[seen], p[seen]) / n.clamp(min=1) for p in per))
    return res


for run in runs:
    if not has_logits(out / "logits" / run / "saa" / f"{VOICES[0]}.bin"):
        print("no synthetic voices scored:", run); continue
    _, _, merge = vocab_and_merger(data, out, run)
    names = merge.names
    with torch.no_grad():
        outputs = {s: merge(log_post(raw_logits(out / "logits" / run / "saa" / f"{s}.bin"))) for s in french + england + VOICES}
    one = lambda alt: tuple(t for u in alt for t in spell(broad(u), names))

    def slots(reading, s=None, voices=None):
        res = []
        for k in range(K):
            alts = [(units[k],)]
            alts += sorted(RULES[k]) if reading == "rules" else [tuple(segs(r)) for r in sorted(accept(s)[k])] if reading == "natives" else sorted(voices[k]) if reading == "synthetic" else []
            res.append([list(x) for x in dict.fromkeys(map(one, alts))])
        return res

    ruled = slots("rules"); votes = [Counter() for _ in range(K)]
    for _, chosen in graph_scores_many([outputs[v] for v in VOICES[:4]], [ruled] * 4):
        for k, a in enumerate(chosen):
            votes[k][() if a is None else tuple(ruled[k][a])] += 1
    applied = [{a for a in RULES[k] if one(a) != one((units[k],)) and votes[k][one(a)] >= VOICE_MIN} for k in range(K)]
    score, left = {}, {}
    for reading in ("citation", "rules", "synthetic", "natives"):
        fixed = slots(reading, None, applied) if reading != "natives" else None
        people = french + england
        for s, (lpr, chosen) in zip(people, graph_scores_many([outputs[s] for s in people], [fixed or slots(reading, s) for s in people])):
            score[reading, s] = -lpr; left[reading, s] = np.mean([c is None for c in chosen])
    F = {r: np.array([score[r, s] for s in french]) for r in ("citation", "rules", "synthetic", "natives")}
    E = {r: np.array([score[r, s] for s in england]) for r in F}
    limit = median(gpu(F["citation"])[gpu(T)])
    m = {r: measures(F[r], E[r], limit) for r in F}; COL = ("AUC", "natives' right units flagged", "learners' errors caught", "learners' right units flagged")
    report["recognizers"][run] = {"rules applied by the synthetic voices": sum(map(bool, applied)),
                                  **{r: {"left out, natives": round(float(np.mean([left[r, s] for s in england])), 6), "left out, learners": round(float(np.mean([left[r, s] for s in french])), 6),
                                         **{c: {"value": q(m[r][:, i]), "minus citation": q(m[r][:, i] - m["citation"][:, i])} for i, c in enumerate(COL)}} for r in F}}
    print(run, {r: {c: v[c]["minus citation"] for c in COL} for r, v in report["recognizers"][run].items() if isinstance(v, dict)}, flush=True)

    # Other scores, citation forms only.
    flat = [(k, t) for k in range(K) for t in one((units[k],))]; toks = [t for _, t in flat]
    rivals = [sorted({0 if x == "∅" else spell(x, names)[0] for x in SUBS.get(broad(units[k]), []) if x == "∅" or x in names} - {t}) for k, t in flat]
    R = dict(zip(outputs, ratios(list(outputs.values()), toks, rivals, [k for k, _ in flat])))
    with torch.no_grad():
        learner = torch.stack([R[s][0] for s in french])
        S = {"plain ratio": learner, "minus natives' mean": learner - mean_rows([R[s][0] for s in england]), "minus synthetic voices' mean": learner - mean_rows([R[v][0] for v in VOICES]),
             "against typical substitutions": torch.stack([R[s][1] for s in french])}
        S = {k: v.cpu().numpy() for k, v in S.items()}
    report["scores"][run] = {}
    for name in ("reliable", "contrasts"):
        a = {k: StrataGPU(np.where(SETS[name], -v, np.nan).ravel(), er.ravel(), np.tile(U, len(french))).auc(ARCHIVE) for k, v in S.items()}
        report["scores"][run][name] = {k: {"AUC": q(v), "minus plain": q(v - a["plain ratio"])} for k, v in a.items()}
    print(run, report["scores"][run], flush=True)
    (cache / f"{run.removeprefix('sf-')}.connected.json").write_text(json.dumps([report["recognizers"][run], report["scores"][run]], ensure_ascii=False), encoding="utf8")
report["recognizers"], report["scores"] = {}, {}
for f in sorted(cache.glob("*.connected.json")):
    report["recognizers"][f.name.removesuffix(".connected.json")], report["scores"][f.name.removesuffix(".connected.json")] = json.loads(f.read_text(encoding="utf8"))
(results / "connected.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
