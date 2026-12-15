# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED (2026-12-15, supervised runs q0175, q0176 with the post hoc block, and q0177 with the within-pairs block, not stopped by the watchdog): alignments (align_many), greedy decoding and every draw's shares on CUDA.
"""The readings of METHODOLOGY.md §4.80 (assimilation of heard phones foreign to English) and §4.81 (errors that make another
word against errors that make a non-word; SynthAnglish's context and neutral traps), as written before their numbers. Stored
outputs only; no recognizer is trained or scored.

Errors: the learners' substitutions with a transcribed heard phone.
- The 972 learners (the Archive, « others »): the merged paper's « what it writes » places (second_opinion.PLACES["reliable"],
  the places its point estimate weighs: in a word of the reliable units), where the transcription aligns another broad segment
  with the dictionary segment (deletions left out). The recognizer writes the dictionary phone when its greedy output aligns the
  dictionary segment there (second_opinion.written_many's test; the greedy outputs cached by second_opinion.load).
- L2-ARCTIC (24 learners): the evaluated consonant positions of l2a_positions.py (core_eval.positions), where the annotators'
  transcription aligns another phone with the reference one (l2a_positions' own alignment, repeated here to read that phone).
  The greedy output of each run on the recording (decoded here on the GPU, as second_opinion.scored decodes the Archive's)
  writes the dictionary phone when it aligns every broad segment of the British unit there (paper/synth_eval.py's test).
Classes. §4.80: English when every broad segment of the heard phone is a broad segment of a unit of the British lexicon
(data/lexicon/lexicon-en.json, « uk »), non-English otherwise. §4.81: word-forming when the word's dictionary form (the British
lexicon, broad segments) with the dictionary phone replaced by the heard one is the dictionary form of another word of the
lexicon, non-word otherwise. On L2-ARCTIC a unit's word is the prompt's word whose lexicon form the unit aligns with (the same
unit); a unit with no such word is not classed (counted).
Share: per recognizer and class, the errors where it writes the dictionary phone. Δ = share(recognizer) − share(base), same draws.
Bootstrap: 2000 draws of learners (and of seeds where an arm pools several runs: as many seeds picked with replacement), on CUDA.
SynthAnglish (/bench, read only): in the takes with an asked error of the `context` and `neutral` traps whose error-free twin
exists, every asked change of one sound (paper/synth_eval.py's rows); per recognizer, the changes where its greedy output writes
the expected phone (synth_eval.py's test). Counts only.

Post hoc (labelled so in lexical.json): the word-forming / non-word difference within canonical -> heard phone pairs.

Usage: SYNTH_DIR=<the set> ./gpuq.sh submit -- src/eval/assimilation_eval.py
Writes <out>/saa/assimilation.json (§4.80) and <out>/saa/lexical.json (§4.81).
"""
import json
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

sys.argv = sys.argv[:3] + ["/out/saa", "/out/saa/scores-timit-ft"]  # second_opinion's <results> (unused) and <cache> (read only)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "papers" / "v1"))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import second_opinion as so  # noqa: E402
from core_eval import can, data, meta, out, positions, utt  # noqa: E402
from gpu_bootstrap import align_many  # noqa: E402
from l2a_positions import CONSONANTS, american_phones, tokens  # noqa: E402
from logits_store import logits_gpu  # noqa: E402
from saa_common import PARAGRAPH, recognizer_vocab, segs  # noqa: E402


def refuse(*_a, **_k):
    raise SystemExit("assimilation_eval.py reads cached outputs only; nothing may be scored here")


so.scored = refuse
DEV, DRAWS = "cuda", 2000
ARMS = {"base": ["base"], "dictionary labels": [f"k-neutral-cl11-s{s}" for s in range(3)],
        "contradictions": [f"k-synth-cl11-s{s}" for s in range(3)],
        "TIMIT, dictionary labels": [f"k-timitdict-s{s}" for s in range(2)], "TIMIT, hand labels": [f"k-timithand-s{s}" for s in range(2)]}
RUNS = [r for v in ARMS.values() for r in v]
seg = lru_cache(maxsize=None)(lambda u: tuple(segs(u)))

# ---- The British lexicon: inventory and word forms (broad segments) --------------------------------------------------------------
LEX = json.loads((data / "lexicon" / "lexicon-en.json").read_text(encoding="utf8"))["uk"]
form = lambda units: tuple(s for u in units for s in seg(u))
INVENTORY = {s for p in LEX.values() for u in p.split() for s in seg(u)}
BY_FORM = defaultdict(set)
for _w, _p in LEX.items():
    BY_FORM[form(_p.split())].add(_w)


def english(heard_segs):
    return bool(heard_segs) and all(s in INVENTORY for s in heard_segs)


def forms_word(word, units, j, heard_segs):
    """Whether the word's lexicon form, its unit j replaced by the heard segments, is the form of another word."""
    return bool(BY_FORM.get(form(units[:j]) + tuple(heard_segs) + form(units[j + 1:]), set()) - {word})


@torch.no_grad()
def greedy(lg, blank, symbol):
    """second_opinion.scored's greedy text: argmax, repeats merged, blank dropped, the first name of each output."""
    b = lg.argmax(1)
    keep = torch.ones_like(b, dtype=torch.bool)
    keep[1:] = b[1:] != b[:-1]
    return "".join(symbol.get(k, "") for k in b[keep & (b != blank)].tolist())


def symbols(run):
    vocab, blank = recognizer_vocab(data, out, run)
    symbol = {}
    for t, i in vocab.items():
        symbol.setdefault(i, "" if t.startswith("<") or t in ("|", "[PAD]", "[UNK]", "sil", " ") else t)
    return blank, symbol


def unit_written(canon_segs, owner, reads):
    """Per read: per unit, whether the read aligns every broad segment of the unit (synth_eval.py's dictionary test)."""
    full = [i for i, r in enumerate(reads) if r]
    at = dict(zip(full, align_many(canon_segs, [reads[i] for i in full]))) if full else {}
    res = []
    for i, r in enumerate(reads):
        a = at.get(i, [None] * len(canon_segs))
        ok = defaultdict(lambda: True)
        for j, o in enumerate(owner):
            ok[o] = ok[o] and a[j] is not None and r[a[j]] == canon_segs[j]
        res.append(ok)
    return res


# ---- The 972 learners ---------------------------------------------------------------------------------------------------------
new, canon = so.new, so.canon
words = [w.strip(".,:;").lower() for w in PARAGRAPH.split()]
segs_of_word = defaultdict(list)
for i, k in enumerate(so.seg_unit):
    segs_of_word[so.unit_word[k]].append(i)
places = [i for i in so.PLACES["reliable"] if so.seg_w[i] >= 0]
heard = [segs(so.others[s]["transcript"]) for s in new]
at_heard = align_many(canon, heard)
A_ERR = []  # (learner, place, heard segment, English, word-forming)
for p, (h, hs) in enumerate(zip(at_heard, heard)):
    for i in places:
        if h[i] is not None and hs[h[i]] != canon[i]:
            w = so.unit_word[so.seg_unit[i]]
            idx = segs_of_word[w]
            new_form = tuple(hs[h[i]] if j == i else canon[j] for j in idx)
            A_ERR.append((p, i, hs[h[i]], english((hs[h[i]],)), bool(BY_FORM.get(new_form, set()) - {words[w]})))
TEXT = {r: json.loads((so.cache / f"{r}.three.json").read_text(encoding="utf8")) for r in RUNS}
A_WROTE = {}
for r in RUNS:
    read = [segs(TEXT[r][s]) for s in new]
    at = align_many(canon, read)
    A_WROTE[r] = np.array([at[p][i] is not None and read[p][at[p][i]] == canon[i] for p, i, *_ in A_ERR])
print("972 learners:", len(A_ERR), "substitutions", flush=True)

# ---- L2-ARCTIC ------------------------------------------------------------------------------------------------------------------
L2_RUNS = [r for r in RUNS if (out / "logits" / r / "l2a.pt").exists() or (out / "logits" / r / "l2a").is_dir()]
by_utt = defaultdict(list)
for uid in sorted(utt):
    by_utt[utt[uid]["utt"]].append(uid)
SYM = {r: symbols(r) for r in L2_RUNS}
L_READ = {}  # one run at a time, so that each pack is loaded on the GPU once
for r in L2_RUNS:
    L_READ[r] = {u: segs(greedy(logits_gpu(out / "logits" / r / "l2a" / f"{u}.bin"), *SYM[r])) for u in sorted(utt)}
    print(r, "decoded on L2-ARCTIC", flush=True)
L_ERR, L_WROTE = [], {r: [] for r in L2_RUNS}  # (speaker, unit, heard, English, word-forming or None)
l_same_broad, l_unclassed = 0, 0
for name, uids in by_utt.items():
    cons, canon_u = american_phones(meta["american"][name]), can[name]
    cc = [i for i, x in enumerate(cons) if x in CONSONANTS]
    kc = [k for k, x in enumerate(canon_u) if x in CONSONANTS]
    match = align_many([cons[i] for i in cc], [[canon_u[k] for k in kc]])[0] if cc and kc else [None] * len(cc)
    ref_of = {kc[b]: cc[a] for a, b in enumerate(match) if b is not None and cons[cc[a]] == canon_u[kc[b]]}  # l2a_positions' pairs
    seqs = [tokens(utt[u]["transcript"]) for u in uids]
    c2s_all = align_many(cons, seqs)
    lex_units, lex_where = [], []  # the prompt's words in the lexicon, unit by unit: (word, its units, index in the word)
    for w in re.findall(r"[a-z']+", meta["prompts"][name].lower()):
        w = w.strip("'")
        if w in LEX:
            us = LEX[w].split()
            lex_units += us; lex_where += [(w, us, j) for j in range(len(us))]
    to_lex = align_many(canon_u, [lex_units])[0] if lex_units else [None] * len(canon_u)
    canon_segs, owner = [], []
    for k, u in enumerate(canon_u):
        for s in seg(u):
            canon_segs.append(s); owner.append(k)
    wrote = {r: unit_written(canon_segs, owner, [L_READ[r][u] for u in uids]) for r in L2_RUNS}
    for n, (u, s, c2s) in enumerate(zip(uids, seqs, c2s_all)):
        for k, err in positions[u]:
            j = c2s[ref_of[k]]
            if not err or j is None:
                continue
            hs = seg(s[j])
            if hs == seg(canon_u[k]):
                l_same_broad += 1; continue
            x = to_lex[k]
            wf = None
            if x is not None and lex_units[x] == canon_u[k]:
                wf = forms_word(lex_where[x][0], lex_where[x][1], lex_where[x][2], hs)
            else:
                l_unclassed += 1
            L_ERR.append((utt[u]["speaker"], k, s[j], english(hs), wf))
            for r in L2_RUNS:
                L_WROTE[r].append(bool(wrote[r][n][k]))
L_WROTE = {r: np.array(v) for r, v in L_WROTE.items()}
print("L2-ARCTIC:", len(L_ERR), "substitutions,", l_same_broad, "the same in broad segments (left out),", l_unclassed, "without a word", flush=True)


# ---- Bootstrap over learners (and seeds), on the GPU ------------------------------------------------------------------------------
def learner_weights(n, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    picks = torch.randint(0, n, (DRAWS, n), generator=g, device=DEV)
    w = torch.zeros((DRAWS, n), dtype=torch.float64, device=DEV).scatter_add_(1, picks, torch.ones_like(picks, dtype=torch.float64))
    return torch.cat([torch.ones((1, n), dtype=torch.float64, device=DEV), w])


g_seed = torch.Generator(device=DEV).manual_seed(1)
SEED_PICK = {k: torch.randint(0, k, (DRAWS, k), generator=g_seed, device=DEV) for k in (2, 3)}
num = lambda x: None if float(x) != float(x) else round(float(x), 6)  # NaN (a class without errors) -> null
q = lambda v: [num(v[0])] + [num(x) for x in torch.nanquantile(v[1:], torch.tensor([0.025, 0.975], dtype=v.dtype, device=DEV)).tolist()]


def readout(learner, classes, wrote, runs_present):
    """classes: name -> bool mask over errors. Per arm and class, the share of draws (row 0: the estimate) and Δ against the base."""
    ids, li = np.unique(learner, return_inverse=True)
    W = learner_weights(len(ids), 0)
    L = torch.as_tensor(li, device=DEV)
    M = torch.stack([torch.as_tensor(np.asarray(m, float), device=DEV) for m in classes.values()], 1)  # errors x classes
    E = torch.zeros((len(ids), M.shape[1]), dtype=torch.float64, device=DEV).index_add_(0, L, M)
    den = W @ E

    def share(r):
        D = torch.zeros_like(E).index_add_(0, L, M * torch.as_tensor(wrote[r].astype(float), device=DEV)[:, None])
        return (W @ D) / den

    S = {}
    for a, runs in ARMS.items():
        if not all(r in runs_present for r in runs):
            continue
        v = torch.stack([share(r) for r in runs])
        S[a] = v[0] if len(v) == 1 else torch.cat([v[:, :1].mean(0), v[SEED_PICK[len(v)].T, torch.arange(1, DRAWS + 1, device=DEV)[None]].mean(0)])
    names = list(classes)
    res = {"learners": len(ids), "errors": {c: int(np.sum(m)) for c, m in classes.items()},
           "share where it writes the dictionary phone": {a: {c: q(v[:, j]) for j, c in enumerate(names)} for a, v in S.items()},
           "delta (recognizer - base)": {}}
    for a, v in S.items():
        if a == "base":
            continue
        d = v - S["base"]
        res["delta (recognizer - base)"][a] = {c: q(d[:, j]) for j, c in enumerate(names)} | {f"{names[1]} - {names[0]}": q(d[:, 1] - d[:, 0])}
    return res


def heard_counts(errs, pick):
    return dict(Counter(e[2] for e in errs if pick(e)).most_common())


a_eng = np.array([e[3] for e in A_ERR]); a_wf = np.array([e[4] for e in A_ERR])
l_eng = np.array([e[3] for e in L_ERR]); l_has = np.array([e[4] is not None for e in L_ERR]); l_wf = np.array([bool(e[4]) for e in L_ERR])
a_spk, l_spk = np.array([e[0] for e in A_ERR]), np.array([e[0] for e in L_ERR])
missing = [r for r in RUNS if r not in L2_RUNS]
NOT_DONE = {"L2-ARCTIC, contradictions": f"no outputs of {', '.join(missing)} on L2-ARCTIC; the arm pools three seeds and is not read with fewer"} if missing else {}

assim = {"protocol": "METHODOLOGY.md §4.80, one reading", "arms": ARMS,
         "inventory (broad segments of the British lexicon's units)": sorted(INVENTORY),
         "972 learners": readout(a_spk, {"English": a_eng, "non-English": ~a_eng}, A_WROTE, RUNS),
         "L2-ARCTIC (24)": readout(l_spk, {"English": l_eng, "non-English": ~l_eng}, L_WROTE, L2_RUNS),
         "heard phones, non-English (counts)": {"972 learners": heard_counts(A_ERR, lambda e: not e[3]), "L2-ARCTIC (24)": heard_counts(L_ERR, lambda e: not e[3])},
         "L2-ARCTIC substitutions left out (the same broad segments as the British unit)": l_same_broad, "not done": NOT_DONE}
POST_HOC_OUT = {"o", "oʊ", "ɾ", "ʔ"}  # the GOAT vowel's notation, flap and glottal stop: English allophones
a_foreign = ~a_eng & np.array([e[2] not in POST_HOC_OUT for e in A_ERR])
_ph = readout(a_spk, {"English": a_eng, "non-English without o, oʊ, ɾ, ʔ": a_foreign}, A_WROTE, RUNS)
assim["post hoc: non-English without o, oʊ, ɾ, ʔ"] = {
    "note": "post hoc, decided after the class composition of the 972 learners' non-English errors was seen; not a prediction",
    "972 learners": _ph, "top 10 heard phones": dict(Counter(e[2] for e, m in zip(A_ERR, a_foreign) if m).most_common(10))}
lexical = {"protocol": "METHODOLOGY.md §4.81, one reading", "arms": ARMS,
           "972 learners": readout(a_spk, {"word-forming": a_wf, "non-word": ~a_wf}, A_WROTE, RUNS),
           "L2-ARCTIC (24)": readout(l_spk[l_has], {"word-forming": l_wf[l_has], "non-word": ~l_wf[l_has]},
                                     {r: v[l_has] for r, v in L_WROTE.items()}, L2_RUNS),
           "L2-ARCTIC substitutions without a lexicon word (not classed)": int((~l_has).sum()), "not done": dict(NOT_DONE)}

# ---- Post hoc (asked by the merged paper's final review, after §4.81's numbers): the word-forming / non-word difference within
# canonical -> heard phone pairs, so that the two classes' different phone composition cannot make it. Only pairs with at least one
# error in each class; each pair weighted by its number of errors (both classes, in each draw); dictionary labels and the base. ------
def within_pairs(learner, pair_of, wf, wrote, runs_base, runs_arm):
    pairs_wf, pairs_nw = set(pair_of[wf]), set(pair_of[~wf])
    both = sorted(pairs_wf & pairs_nw)
    keep = np.isin(pair_of, both)
    code = {p: n for n, p in enumerate(both)}
    grp = np.array([2 * code[p] + int(not w) for p, w in zip(pair_of[keep], wf[keep])])  # 2 per pair: word-forming, non-word
    ids, li = np.unique(learner[keep], return_inverse=True)
    W = learner_weights(len(ids), 0)
    L = torch.as_tensor(li, device=DEV); Gi = torch.as_tensor(grp, device=DEV)
    G = 2 * len(both)
    E = torch.zeros((len(ids), G), dtype=torch.float64, device=DEV).index_put_((L, Gi), torch.ones(len(grp), dtype=torch.float64, device=DEV), accumulate=True)
    den = W @ E  # draws x groups

    def share(r):
        D = torch.zeros_like(E).index_put_((L, Gi), torch.as_tensor(wrote[r][keep].astype(float), device=DEV), accumulate=True)
        return (W @ D) / den

    def arm(runs):
        v = torch.stack([share(r) for r in runs])
        return v[0] if len(v) == 1 else torch.cat([v[:, :1].mean(0), v[SEED_PICK[len(v)].T, torch.arange(1, DRAWS + 1, device=DEV)[None]].mean(0)])

    base, rec = arm(runs_base), arm(runs_arm)
    n_w, n_n = den[:, 0::2], den[:, 1::2]
    ok = (n_w > 0) & (n_n > 0)
    wts = torch.where(ok, n_w + n_n, torch.zeros_like(n_w))
    avg = lambda x: (torch.nan_to_num(x) * wts).sum(1) / wts.sum(1)
    d_w, d_n = rec[:, 0::2] - base[:, 0::2], rec[:, 1::2] - base[:, 1::2]
    return {"pairs (in both classes)": len(both), "errors in those pairs": {"word-forming": int((keep & wf).sum()), "non-word": int((keep & ~wf).sum())},
            "errors outside those pairs": int((~keep).sum()), "weights": "each pair by its number of errors, both classes, in each draw",
            "base share, word-forming": q(avg(base[:, 0::2])), "base share, non-word": q(avg(base[:, 1::2])),
            "delta, word-forming": q(avg(d_w)), "delta, non-word": q(avg(d_n)), "delta, non-word - word-forming": q(avg(d_n - d_w))}


a_pair = np.array([f"{canon[i]}>{hs}" for _, i, hs, *_ in A_ERR])
lexical["post hoc: non-word - word-forming within canonical-heard pairs"] = {
    "note": "post hoc, asked after §4.81's numbers were known; descriptive, not a prediction",
    "972 learners, dictionary labels": within_pairs(a_spk, a_pair, a_wf, A_WROTE, ARMS["base"], ARMS["dictionary labels"])}
print("post hoc within pairs:", json.dumps(lexical["post hoc: non-word - word-forming within canonical-heard pairs"], ensure_ascii=False), flush=True)

# ---- SynthAnglish's traps (counts only) -----------------------------------------------------------------------------------------
NOTE = {"e": "ɛ"}  # synth_eval.py's
bench = Path("/bench")
takes = {a["id"]: a for a in (json.loads(x) for x in (bench / "annotations.jsonl").read_text(encoding="utf8").splitlines() if x.strip())}


def units_of(a):
    units, starts = [], []
    for w in a["words"]:
        starts.append(len(units)); units += [NOTE.get(u, u) for u in w["phones_expected"]]
    return units, starts


pairs = defaultdict(dict)
for a in takes.values():
    pairs[a["pair"], a["voice"]][a["kind"]] = a
ROWS = []  # (take with the error, unit index, trap)
for (_, voice), k in sorted(pairs.items(), key=lambda x: str(x[0])):
    if "mut" not in k or "ctl" not in k or k["mut"].get("trap") not in ("context", "neutral"):
        continue
    _, starts = units_of(k["mut"])
    for e in k["mut"]["errors"] + k["mut"]["variants"]:
        if isinstance(e["correct_phone"], str) and e["correct_phone"] and isinstance(e["mutated_phone"], str):
            ROWS.append((k["mut"]["id"], starts[e["word_index"]] + e["phone_index"], k["mut"]["trap"]))
S_RUNS = [r for r in RUNS if (out / "logits" / r / "synthanglish.pt").exists() or (out / "logits" / r / "synthanglish").is_dir()]
S_TAKES = sorted({x[0] for x in ROWS})
S_READ = {}
for r in S_RUNS:  # one run at a time (one pack on the GPU)
    sym = symbols(r)
    S_READ[r] = {t: segs(greedy(logits_gpu(out / "logits" / r / "synthanglish" / f"{t}.bin"), *sym)) for t in S_TAKES}
S_WROTE = {r: {} for r in S_RUNS}
for t in S_TAKES:
    units = units_of(takes[t])[0]
    canon_segs, owner = [], []
    for k, u in enumerate(units):
        for s in seg(u):
            canon_segs.append(s); owner.append(k)
    for r, ok in zip(S_RUNS, unit_written(canon_segs, owner, [S_READ[r][t] for r in S_RUNS])):
        S_WROTE[r][t] = ok
traps = {}
for name, runs in ARMS.items():
    if not all(r in S_RUNS for r in runs):
        lexical["not done"][f"SynthAnglish, {name}"] = f"no outputs of {', '.join(r for r in runs if r not in S_RUNS)} on SynthAnglish"
        continue
    traps[name] = {}
    for kind in ("context", "neutral"):
        hits = [int(sum(bool(S_WROTE[r][t][i]) for t, i, kd in ROWS if kd == kind)) for r in runs]
        n = sum(1 for x in ROWS if x[2] == kind)
        traps[name][kind] = {"changes": n, "expected phone written (per run)": dict(zip(runs, hits)),
                             "share": round(sum(hits) / (n * len(runs)), 4) if n else None}
lexical["SynthAnglish traps (counts only)"] = {"pairs": {kd: len({t for t, _, x in ROWS if x == kd}) for kd in ("context", "neutral")}, "recognizers": traps}

# ---- Predictions, as written ----------------------------------------------------------------------------------------------------
verdict = lambda ok: "holds" if ok else "fails"
A, L = assim["972 learners"], assim["L2-ARCTIC (24)"]
d1 = A["delta (recognizer - base)"]["dictionary labels"]["non-English - English"]
p80 = {"1": {"as written": "On the 972 learners, Δ(dictionary labels) is larger for non-English heard phones than for English ones: the difference of the two Δ above zero with its interval above zero.",
             "difference [point, low, high]": d1, "verdict": verdict(d1[0] > 0 and d1[1] > 0)}}
n_l = L["errors"]["non-English"]
d2 = L["delta (recognizer - base)"]["dictionary labels"]["non-English - English"] if "dictionary labels" in L["delta (recognizer - base)"] else None
p80["2"] = {"as written": "The same ordering holds on L2-ARCTIC at the point estimate.", "non-English errors": n_l, "difference [point, low, high]": d2,
            "verdict": "counts only (under 100 non-English errors)" if n_l < 100 else verdict(d2[0] > 0)}
th, td = A["delta (recognizer - base)"]["TIMIT, hand labels"], A["delta (recognizer - base)"]["TIMIT, dictionary labels"]
p80["3"] = {"as written": "Δ(TIMIT, hand labels) is smaller than Δ(TIMIT, dictionary labels) in both classes on the 972 learners (point estimates).",
            "hand": {c: th[c] for c in ("English", "non-English")}, "dictionary": {c: td[c] for c in ("English", "non-English")},
            "verdict": verdict(all(th[c][0] < td[c][0] for c in ("English", "non-English")))}
assim["predictions"] = p80

LA = lexical["972 learners"]
n_wf = LA["errors"]["word-forming"]
d3 = LA["delta (recognizer - base)"]["dictionary labels"]["non-word - word-forming"]
p81 = {"1": {"as written": "On the 972 learners, Δ(dictionary labels) is larger for non-word errors than for word-forming ones: the difference of the two Δ above zero with its interval above zero.",
             "word-forming errors": n_wf, "difference [point, low, high]": d3,
             "verdict": "counts only (under 100 word-forming errors)" if n_wf < 100 else verdict(d3[0] > 0 and d3[1] > 0)}}
if "dictionary labels" in traps and "base" in traps:
    gap = {a: round(traps[a]["context"]["share"] - traps[a]["neutral"]["share"], 4) for a in ("dictionary labels", "base")}
    p81["2"] = {"as written": "On SynthAnglish, the dictionary-label recognizer writes the expected phone more often in `context` traps than in `neutral` ones, by more than the base does (counts, point estimates).",
                "context - neutral": gap, "verdict": verdict(gap["dictionary labels"] > 0 and gap["dictionary labels"] > gap["base"])}
else:
    p81["2"] = {"verdict": "not read (outputs missing)"}
lexical["predictions"] = p81

for name, rep in (("assimilation.json", assim), ("lexical.json", lexical)):
    (out / "saa" / name).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf8")
print(json.dumps({"§4.80": {k: assim[k] for k in ("predictions", "not done")}, "§4.81": {k: lexical[k] for k in ("predictions", "not done")},
                  "counts": {"972, §4.80": A["errors"], "L2-ARCTIC, §4.80": L["errors"], "972, §4.81": LA["errors"],
                             "L2-ARCTIC, §4.81": lexical["L2-ARCTIC (24)"]["errors"], "traps": lexical["SynthAnglish traps (counts only)"]}},
                 indent=1, ensure_ascii=False), flush=True)
