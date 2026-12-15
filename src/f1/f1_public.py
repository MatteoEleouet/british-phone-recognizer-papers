# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED (measure.sh, 2026-12-14): decoding, alignments and counts, resamplings and percentiles on CUDA; f1-public.json reproduced.
"""Step 1 of METHODOLOGY.md §4.48, extended after review: the phones released by the authors of CROTTC-IF for the 900 standard
L2-ARCTIC test files, re-scored as f1_protocol.py scores them, beside our own outputs, from one decoding. On the GPU: the
decoding, the alignments and counts (f1_protocol.counts), the resamplings and their percentiles.

Source: mpd.txt of the Hugging Face repository Haopeng/l2_arctic_OTTC at commit bd8c377a, written by their scorer (IF-MDD's
mpd_eval_v4.py): two summaries (first the older function's F1, where an added phone is a false rejection unless the human heard
one there too; then « New » F1, where it is never counted), then per file the human alignment and the model's. The check comes
first: our strict and usual rules must find the two F1s within one point; otherwise nothing else is computed. The check is also
run with the other tie rules of our aligner, on the files whose reference sequences are the same in both copies, and with the
file's own reference pairs, to see what explains the gap.

Rules, per file (counts of f1_protocol.judge, plus two read from them):
  usual         f1_protocol's usual rule (the public scripts' walk over the heard phones; an added phone never counts)
  intermediate  the usual rule, plus one false rejection for each output phone aligned with no heard phone
  strict        f1_protocol's strict rule (output aligned with the canonical phones; added phones count)
  places only   f1_protocol's, canonical places only
  heard phone   the usual alignment, an error credited only when the output gives the heard phone (our rule: a true rejection must be a correct diagnosis; the public scorers credit any aligned phone other than the canonical one and report wrong diagnoses apart)
plus the diagnosis error rate (1 - correct diagnoses / true rejections, usual rule), the false rejection rate and the phone error rate.

Outputs: the released hypotheses; the base recognizer (decoded here in fp32), its second choice added, n random phones added
after each phone (5 draws); the canonical phones copied; all 39 phones at each place; an empty output (rejects every phone);
other learners' errors in the same sentence (f1_protocol.text_only, limits read from f1-protocol.json); a phone prior that uses no
sentence (each canonical phone replaced by the error training learners most often make on that phone anywhere, where their
error rate on it reaches a share chosen on the training learners, each scored from the others); the retrieval system re-implemented
from its paper (per_mdd.py's hypotheses, l2a/per-mdd.json); other public recognizers (amendment of 2026-12-13 21:50: two
trained on TIMIT's hand labels, HuPER, and one trained on L2-ARCTIC itself, shown apart), greedy CTC decoding of their outputs
for these files (l2a_test_logits.py, from the same copy of the audio as the base), each padded with one random phone
after each phone.
Intervals: 95 %, 1000 draws of the six speakers and of the sentences together (a file counts as many times as its speaker times its
sentence were drawn), the same draws for every output, so that differences between two outputs are paired. The draws are
numpy's (seed 0, the same order); the scores of every draw and their percentiles are computed on the GPU with numpy's
arithmetic (scores' rounding: times 1e6, rounded half to even, divided; percentiles: numpy's linear interpolation).

Usage (run.sh): python f1_public.py /data /out   Writes <out>/saa/f1-public.json and <out>/saa/f1-hypotheses.json (our own
outputs only: the base recognizer, its second choice, its padded versions, the re-implemented retrieval system, the other
public recognizers' phones as we decode and map them; their padded versions are rebuilt from the seeds).
"""
import hashlib
import io
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from f1_protocol import ARPA, DEV, PARQUET_COLUMNS, PHONES, align, counts, events, f1, first_two, judge, normalised, readers, sentence, text_only, text_tallies
from logits_store import logits_gpu

data, out = Path(sys.argv[1]), Path(sys.argv[2])
SOURCE = data / "external-mdd" / "l2_arctic_OTTC" / "mpd.txt"
BASE = data / "external-mdd" / "wav2vec2-xlsr-53-espeak-cv-ft"
RULES = ("usual", "intermediate", "strict", "places only", "heard phone")
PADDING, REPEATS, DRAWS = (0, 0.25, 0.5, 1.0), 5, 1000
key = lambda r: f"{r['speaker_id']}_{r['utterance_id']}"


def released(text):
    """{file: (human pairs [(canonical or None, heard or None)], phones said)} and the two F1s printed at the head."""
    sym = lambda s: None if s == "<eps>" else s.upper()  # their « err » is f1_protocol's « ERR »
    head, *blocks = text.split("=" * 80); files = {}
    for block in blocks:
        lines = block.strip("\n").split("\n"); cut = lambda i: [s.strip() for s in lines[i].split(";")]
        path = Path(lines[0].strip())
        files[f"{path.parent.parent.name}_{path.stem}"] = (list(zip(map(sym, cut(2)), map(sym, cut(4)))), [s.upper() for s in cut(8) if s != "<eps>"])
    return files, dict(zip(("insertions counted", "insertions not counted"), map(float, re.findall(r"F1: ([\d.]+)", head))))


def base_said(test):
    """The base recognizer's phones, decoded as f1_protocol.base_output does, on the GPU in full fp32 (no TF32: the decoding
    the paper used ran in fp32 on the CPU): [(phones of the first choice, phones of the second choice among tokens that have an
    equivalent)] per file."""
    import soundfile as sf
    from transformers import Wav2Vec2ForCTC
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    vocab = json.loads((BASE / "vocab.json").read_text(encoding="utf8")); blank = vocab["<pad>"]; tok = {i: t for t, i in vocab.items()}
    model = Wav2Vec2ForCTC.from_pretrained(BASE).to(DEV).eval(); res = {}
    name = lambda t: ARPA.get(tok.get(t, "").replace("ː", ""), "").split()
    known = torch.tensor([bool(name(i)) for i in range(model.config.vocab_size)], device=DEV)
    for r in test:
        x, _ = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        with torch.no_grad():
            lp = model(normalised(x)[None]).logits[0].log_softmax(-1)
        res[key(r)] = first_two(lp, blank, known, name)[0]
    return res


# Other public recognizers: stored name -> hub id. The last was trained on L2-ARCTIC itself (split unknown): shown apart, never ranked.
OTHERS = {"timit-xlsr": "vitouphy/wav2vec2-xls-r-300m-timit-phoneme", "timit-xlsr2": "jimregan/wav2vec2-xls-r-300m-phoneme-timit",
          "huper": "huper29/huper_recognizer", "koel": "KoelLabs/xlsr-english-01"}
# Their symbols that the base's table (f1_protocol.ARPA) lacks even after broad(): TIMIT's flap and nasal flap, the barred or
# centralised high vowels, the breathy h, syllabic consonants (vowel and consonant, as the base's syllabic n).
EXTRA = {"dx": "T", "ɾ̃": "N", "ɪ̈": "IH", "ɨ": "IH", "ʉ": "UW", "ɦ": "HH", "l̩": "AH L", "m̩": "AH M", "ŋ̩": "AH NG", "ŋ̍": "AH NG"}
# A token that a vocabulary file names with no symbol: jimregan's output 23 sits where TIMIT's voiced h (hv) falls in its order,
# and 370 of its 420 emissions on the 781 stored test files align with a heard HH (checked 2026-12-13, before any F1 was read).
UNNAMED = {("timit-xlsr2", 23): "ɦ"}


def other_said(name, files):
    """One other recognizer's phones for the test files: greedy CTC decoding of its logits (repeats merged, blank dropped), each
    token mapped by its symbol (the first one its vocabulary gives for the token: later ones are aliases that logits.py added)
    through EXTRA, then the base's table, then the base's table after saa_common.broad (diacritics, modifiers and length dropped).
    Returns ({file: phones}, {symbol: phones}, {symbol without an equivalent: times emitted}, files read from each folder)."""
    from saa_common import broad, recognizer_vocab
    vocab, blank = recognizer_vocab(data, out, name); sym = {}
    for s, i in vocab.items():
        sym.setdefault(i, s)
    sym |= {i: s for (n, i), s in UNNAMED.items() if n == name and i not in sym}
    def phones(s):
        for c in (s, s.replace("ː", "")):
            if c in EXTRA or c in ARPA:
                return (EXTRA.get(c) or ARPA[c]).split()
        return ARPA.get(broad(s), "").split()
    table = {i: phones(s) for i, s in sym.items() if i != blank}
    root = out / "logits" / name / "l2a-test"
    res, lost, where = {}, Counter(), Counter()
    for k in files:
        p = root / f"{k}.bin"; where[p.parent.name] += 1
        best = logits_gpu(p).argmax(1)
        keep = (best != blank) & (best != torch.cat([best.new_full((1,), -1), best[:-1]])); said = []
        for b in best[keep].tolist():
            said += table.get(b, []); lost[sym.get(b, str(b))] += not table.get(b)
        res[k] = said
    return res, {sym[i]: " ".join(v) for i, v in sorted(table.items())}, dict(+lost), dict(where)


def judged(job):
    """One file's counts as a vector: TR, FR, FA of each rule in RULES, correct diagnoses, usual true rejections, usual true
    acceptances, edits, phones heard. The definition, in plain Python, for mdd_score.py; run() computes the same vectors on the
    GPU (f1_protocol.counts)."""
    ev, hyp = job; u, s, w, edits, n = judge(job)
    heard = [p for _, p in ev if p]; added = sum(i is None for i, _ in align(heard, hyp))
    rows = [(u["TR"], u["FR"], u["FA"]), (u["TR"], u["FR"] + added, u["FA"]), (s["TR"], s["FR"], s["FA"]), (w["TR"], w["FR"], w["FA"]),
            (u["CD"], u["FR"], u["FA"] + u["TR"] - u["CD"])]
    return [x for r in rows for x in r] + [u["CD"], u["TR"], u["TA"], edits, n]


def scores(c):
    """{rule: [F1, precision, recall]}, diagnosis error rate, false rejection rate, phone error rate, from a summed count vector."""
    res = {r: [round(x, 6) for x in f1(dict(zip(("TR", "FR", "FA"), c[3 * i:3 * i + 3])))] for i, r in enumerate(RULES)}
    cd, tr, ta, edits, n = c[15:]
    res["diagnosis error rate"] = round(1 - cd / max(1, tr), 6); res["false rejection rate"] = round(c[1] / max(1, c[1] + ta), 6)
    res["phone error rate"] = round(edits / n, 6)
    return res


def flat(s):
    return [s[r][0] for r in RULES] + [s["diagnosis error rate"], s["phone error rate"]]


FLAT = [f"{r} F1" for r in RULES] + ["diagnosis error rate", "phone error rate"]


def run(truth, hyp, files, ties="pair first", match=1):
    """judged() of every file, files x 20 float64 on the GPU (f1_protocol.counts: alignments and counts on CUDA)."""
    return counts([(truth[k], hyp[k]) for k in files], ties, match)


def pooled(m):
    """scores() of a files x 20 tensor summed over the files (a 20-vector, scored as numpy floats, as before)."""
    return scores(m.sum(0).cpu().numpy())


def mean_of(ms):
    """The mean of several count tensors: their sum divided by their number (numpy's mean)."""
    return torch.stack(ms).sum(0) / len(ms)


def resamplings(files, draws=DRAWS, seed=0):
    """The weight of each file in each joint resampling of speakers and sentences, draws x files float64 on the GPU: numpy's
    generator draws the speakers then the sentences of each draw, in that order (the paper's draws); the weights, the speaker's
    count times the sentence's, are formed on the GPU."""
    sp, se = (np.unique([f.split("_", 1)[i] for f in files], return_inverse=True) for i in (0, 1)); rng = np.random.default_rng(seed)
    cs, ce = [], []
    for _ in range(draws):
        cs.append(np.bincount(rng.integers(len(sp[0]), size=len(sp[0])), minlength=len(sp[0])))
        ce.append(np.bincount(rng.integers(len(se[0]), size=len(se[0])), minlength=len(se[0])))
    g = lambda c, i: torch.as_tensor(np.array(c), dtype=torch.float64, device=DEV)[:, torch.as_tensor(i, device=DEV)]
    return g(cs, sp[1]) * g(ce, se[1])


def flat_all(C):
    """flat(scores(c)) for every row c of C (draws x 20, on the GPU), with numpy's rounding to 6 decimals (x 1e6, half to even,
    / 1e6), as scores() rounds numpy floats."""
    r6 = lambda x: torch.round(x * 1e6) / 1e6
    cols = []
    for i in range(len(RULES)):
        TR, FR, FA = C[:, 3 * i], C[:, 3 * i + 1], C[:, 3 * i + 2]
        P, R = TR / (TR + FR).clamp(min=1), TR / (TR + FA).clamp(min=1)
        cols.append(r6(2 * P * R / (P + R).clamp(min=1e-9)))
    cd, tr, edits, n = C[:, 15], C[:, 16], C[:, 18], C[:, 19]
    return torch.stack(cols + [r6(1 - cd / tr.clamp(min=1)), r6(edits / n)], 1)


def percentiles(d, qs=(2.5, 97.5)):
    """np.percentile(d, qs, axis=0) on the GPU with numpy's arithmetic (linear: index (n - 1) q, then a + (b - a) g, or
    b - (b - a)(1 - g) when g >= 0.5, each step its own operation)."""
    s = d.sort(0).values; n = s.shape[0]; res = []
    for q in qs:
        v = (n - 1) * (q / 100); lo = math.floor(v); g = v - lo; a, b = s[lo], s[min(lo + 1, n - 1)]; diff = b - a
        res.append(b - diff * (1 - g) if g >= 0.5 else a + diff * g)
    return torch.stack(res)


def iv(v, d):
    """[point, 2.5 %, 97.5 %] of each measure, rounded: v the points (a short list), d the draws (draws x measures, GPU)."""
    lo, hi = percentiles(d).tolist()
    return [[round(float(a), 6), round(float(b), 6), round(float(c), 6)] for a, b, c in zip(v, lo, hi)]


def pad(hyp, n, p, rng):
    return [x for ph in hyp for x in [ph] + ([rng.choice(PHONES) for _ in range(n)] if rng.random() < p else [])]


def phone_prior(rows, limit):
    """Each canonical phone replaced by the commonest error on it in `rows` (events of training files), where its error rate there
    reaches `limit`; kept otherwise."""
    n, miss, votes = Counter(), Counter(), defaultdict(Counter)
    for ev in rows:
        for c, p in ev:
            if c:
                n[c] += 1
                if p != c:
                    miss[c] += 1; votes[c][p] += 1
    table = {c: votes[c].most_common(1)[0][0] for c in n if miss[c] and miss[c] / n[c] >= limit}
    return lambda ev: [p for p in (table.get(c, c) for c, _ in ev if c) if p]


if __name__ == "__main__":
    start = time.time(); text = SOURCE.read_text(encoding="utf8"); theirs, published = released(text)
    train, test = (pq.read_table(data / "l2arctic-manual" / f"{s}.parquet", columns=PARQUET_COLUMNS + ["audio"] * (s == "test")).to_pylist() for s in ("train", "test"))
    truth = {key(r): events(r) for r in test}; files = sorted(truth); by = readers(train)
    ref = lambda ev: [c for c, _ in ev if c]; heard = lambda ev: [p for _, p in ev if p]
    mapping = {"files": [len(truth), len(theirs)], "only in the corpus": sorted(set(truth) - set(theirs)), "only in mpd.txt": sorted(set(theirs) - set(truth))}
    assert not mapping["only in the corpus"] and not mapping["only in mpd.txt"], mapping
    for what, f in (("canonical phones differ", ref), ("heard phones differ", heard), ("pairing differs", lambda ev: ev)):
        mapping[what] = [k for k in files if f(truth[k]) != f(theirs[k][0])]
    allev = [e for k in files for e in truth[k]]; canon = [(c, p) for c, p in allev if c]
    corpus = {"test files": len(files), "test files whose sentence a training learner read": sum(sentence(r) in by for r in test),
              "events": len(allev), "substitutions": sum(bool(c) and bool(p) and c != p for c, p in allev), "deletions": sum(bool(c) and not p for c, p in allev),
              "insertions": sum(not c for c, p in allev), "canonical phones": len(canon)}
    corpus["share of events in error"] = round((corpus["substitutions"] + corpus["deletions"] + corpus["insertions"]) / corpus["events"], 4)
    corpus["share of canonical phones heard otherwise or not at all"] = round((corpus["substitutions"] + corpus["deletions"]) / corpus["canonical phones"], 4)
    print("corpus:", corpus, flush=True)
    res = {"source": {"url": "https://huggingface.co/Haopeng/l2_arctic_OTTC/resolve/bd8c377a68631d47ef5ff35011b452a2922fa951/mpd.txt",
                      "sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest()}, "mapping": mapping, "corpus": corpus}

    # ---- The check, first --------------------------------------------------------------------------------------------------------------
    rel = {k: theirs[k][1] for k in files}
    check = lambda M: {"insertions not counted": pooled(M)["usual"][0], "insertions counted": pooled(M)["strict"][0]}
    M_rel = run(truth, rel, files); res["check"] = {"published": published, "ours": check(M_rel)}
    res["check"]["holds"] = all(abs(res["check"]["ours"][k] - published[k]) <= 0.01 for k in published)
    print("check:", res["check"], flush=True)
    if not res["check"]["holds"]:
        (out / "saa" / "f1-public.json").write_text(json.dumps(res, indent=1), encoding="utf8"); sys.exit("the check failed")
    same = [k for k in files if k not in set(mapping["canonical phones differ"]) | set(mapping["heard phones differ"])]
    their_truth = {k: theirs[k][0] for k in files}
    res["check"]["variants"] = {
        "ties resolved by a gap": check(run(truth, rel, files, "gap first", 1)),
        "plain edit distance, ties by pairing": check(run(truth, rel, files, "pair first", 0)),
        "plain edit distance, ties by a gap": check(run(truth, rel, files, "gap first", 0)),
        "files whose reference sequences are the same in both copies": {**check(run(truth, rel, same)), "files": len(same)},
        "the file's own reference pairs": check(run(their_truth, rel, files))}
    print("check variants:", res["check"]["variants"], flush=True)

    # ---- Outputs ---------------------------------------------------------------------------------------------------------------------
    base = base_said(test); limits = json.loads((out / "saa" / "f1-protocol.json").read_text(encoding="utf8"))["limits"]
    retrieval = json.loads((out / "l2a" / "per-mdd.json").read_text(encoding="utf8"))
    t_truth = {key(r): events(r) for r in train}; t_files = sorted(t_truth); spk = lambda k: k.split("_", 1)[0]
    grid = {}
    for limit in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        hyp = {}
        for s in sorted({spk(k) for k in t_files}):
            prior = phone_prior([t_truth[k] for k in t_files if spk(k) != s], limit)
            hyp.update({k: prior(t_truth[k]) for k in t_files if spk(k) == s})
        grid[limit] = pooled(run(t_truth, hyp, t_files))["usual"][0]
    prior_limit = max(grid, key=grid.get); prior = phone_prior([t_truth[k] for k in t_files], prior_limit)
    res["phone prior"] = {"usual F1 on the training learners by limit": {str(k): v for k, v in grid.items()}, "limit": prior_limit}
    print("phone prior:", res["phone prior"], flush=True)
    tally = text_tallies(test, by)
    H = {"released": rel,
         "base": {k: [p for a, _ in base[k] for p in a] for k in files},
         "base, second choice added": {k: [p for a, b in base[k] for p in a + b] for k in files},
         "canonical phones copied": {k: ref(truth[k]) for k in files},
         "all 39 phones at each place": {k: PHONES * len(ref(truth[k])) for k in files},
         "empty output": {k: [] for k in files},
         "other learners' errors": {key(r): text_only(t, limits[0][1], limits[0][0]) for r, t in zip(test, tally)},
         "other learners' errors, first language": {key(r): text_only(t, limits[1][1], limits[1][0]) for r, t in zip(test, tally)},
         "phone prior": {k: prior(truth[k]) for k in files},
         "retrieval": {k: retrieval["as the paper"][k] for k in files},
         "retrieval, other sentences only": {k: retrieval["other sentences only"][k] for k in files}}
    res["other recognizers"] = {}
    for name, hub in OTHERS.items():
        H[hub], table, lost, where = other_said(name, files)
        res["other recognizers"][hub] = {"stored as": name, "files read": where, "symbol -> phones": table, "symbols without an equivalent, times emitted": lost}
        print(hub, where, "dropped:", lost, flush=True)
    M = {n: run(truth, h, files) for n, h in H.items()}
    padded = {}
    for n in (1, 2, 4):
        draws = [{k: pad(H["base"][k], n, 1.0, rng) for k in files} for rng in (random.Random(100 * n + i) for i in range(REPEATS))]
        padded[f"base, {n} random phones added"] = draws; M[f"base, {n} random phones added"] = mean_of([run(truth, h, files) for h in draws])
    res["outputs"] = {n: pooled(m) for n, m in M.items()}
    for n, s in res["outputs"].items():
        print(f"{n:42s} " + " | ".join(f"{r} {100 * s[r][0]:5.1f}" for r in RULES) + f" | DER {100 * s['diagnosis error rate']:5.1f} | PER {100 * s['phone error rate']:6.1f}", flush=True)

    # ---- Intervals and paired differences (the same draws for every output) --------------------------------------------------------------
    W = resamplings(files)
    draws = {n: flat_all(W @ m) for n, m in M.items()}
    point = {n: flat(res["outputs"][n]) for n in M}
    res["intervals"] = {n: dict(zip(FLAT, iv(point[n], draws[n]))) for n in M}
    PAIRS = [("retrieval", "released"), ("released", "base"), ("retrieval", "base"), ("other learners' errors", "base"), ("other learners' errors", "phone prior"),
             ("released", "other learners' errors"), ("retrieval", "retrieval, other sentences only")] + [(hub, "base") for hub in OTHERS.values()]
    res["paired differences"] = {f"{a} - {b}": dict(zip(FLAT, iv([x - y for x, y in zip(point[a], point[b])], draws[a] - draws[b]))) for a, b in PAIRS}
    for p, d in res["paired differences"].items():
        print(f"{p:45s} " + " | ".join(f"{r} {100 * v[0]:+.1f} [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]" for r, v in d.items()), flush=True)

    # ---- Padding at several rates, and other alignments ---------------------------------------------------------------------------------
    res["padding"] = {}
    for n in ("released", "base", *OTHERS.values()):  # the other recognizers at p = 0 and 1 only
        res["padding"][n] = {}
        for p in PADDING if n in ("released", "base") else (0, 1.0):
            hs = [{k: pad(H[n][k], 1, p, random.Random(i)) for k in files} for i in range(REPEATS)]
            res["padding"][n][str(p)] = pooled(mean_of([run(truth, h, files) for h in hs]))
            if n == "base" and p:
                padded[f"{n}, one random phone after each phone with probability {p}"] = hs
    res["alignments"] = {}
    for ties, match in (("gap first", 1), ("pair first", 0), ("gap first", 0)):
        res["alignments"][f"{ties}, match {match}"] = {n: pooled(run(truth, H[n], files, ties, match))["usual"][0] for n in
                                                      ("released", "base", "base, second choice added", "other learners' errors", "retrieval", "retrieval, other sentences only")}
    res["wall time, s"] = round(time.time() - start)
    (out / "saa" / "f1-public.json").write_text(json.dumps(res, indent=1), encoding="utf8")
    ours = {"base recognizer": {k: H["base"][k] for k in files}, "base recognizer, second choice added": H["base, second choice added"],
            "retrieval re-implemented": H["retrieval"], "retrieval re-implemented, other sentences only": H["retrieval, other sentences only"],
            "other public recognizers, greedy decoding mapped to the 39 phones": {hub: H[hub] for hub in OTHERS.values()},
            "padded (draw i uses random.Random(i), or random.Random(100 n + i) for n phones after every phone)": padded}
    (out / "saa" / "f1-hypotheses.json").write_text(json.dumps(ours), encoding="utf8")
    print("wall time:", res["wall time, s"], "s")
