# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Shared pieces of the posterior-based analyses (saa_posterior.py, saa_aspiration.py, l2a_posterior.py): broad IPA
segmentation, alignment, the canonical reading of the Speech Accent Archive paragraph, recognizer vocabularies and
CTC forced alignment."""
import functools
import json
import os
import unicodedata

from pathlib import Path

import numpy as np
import panphon
from scipy.stats import rankdata

PARAGRAPH = ("Please call Stella. Ask her to bring these things with her from the store: Six spoons of fresh snow peas, "
             "five thick slabs of blue cheese, and maybe a snack for her brother Bob. We also need a small plastic snake "
             "and a big toy frog for the kids. She can scoop these things into three red bags, and we will go meet her "
             "Wednesday at the train station.")
ft = panphon.FeatureTable()
MODIFIERS = set("ʰʲʷˠˤ˺˞ˀ̚ʼ")
# Convention-neutral comparison (RESULTS.md, 2026-12-12 correction): length ignored, /a/ = /æ/.
EQUIV = {"g": "ɡ", "ʧ": "tʃ", "ʤ": "dʒ", "r": "ɹ", "ɫ": "l", "ʦ": "ts", "ɝ": "ɜ", "ɚ": "ə", "æ": "a"}
# French learners' consonant errors whose symbols no convention changes.
CONTRASTS = {"θ", "ð", "h", "ɹ", "z", "v", "ŋ", "w"}
# The app's inventory fallbacks (score.ts FALLBACK) for units a vocabulary lacks, plus GBPhone's.
FALLBACK = {"a": ["æ"], "ɐ": ["ə"], "eə": ["ɛ", "ə"], "iə": ["ɪ", "ə"], "əl": ["ə", "l"], "ʊə": ["ʊ", "ə"],
            "aɪə": ["aɪ", "ə"], "ɾ": ["t"], "ɔːɹ": ["ɔː", "ɹ"], "ɔ": ["ɔː"], "ɑːɹ": ["ɑː", "ɹ"], "ᵻ": ["ɪ"],
            "ɛɹ": ["ɛ", "ɹ"], "ɪɹ": ["ɪ", "ɹ"], "ʊɹ": ["ʊ", "ɹ"], "aɪɚ": ["aɪ", "ɚ"], "ʔ": ["t"], "n̩": ["ə", "n"],
            "i": ["iː"], "oʊ": ["əʊ"], "æ": ["a"], "ɚ": ["ə"], "ɑ": ["ɑː"], "u": ["uː"], "ɜ": ["ɜː"]}
GBPHONE_ARPA = {"aa": "ɑː", "ae": "a", "ah": "ʌ", "ao": "ɔː", "aw": "aʊ", "ax": "ə", "ay": "aɪ", "ch": "tʃ", "dh": "ð",
                "ea": "eə", "eh": "ɛ", "er": "ɜː", "ey": "eɪ", "g": "ɡ", "hh": "h", "ia": "ɪə", "ih": "ɪ", "iy": "iː",
                "jh": "dʒ", "ng": "ŋ", "oh": "ɒ", "ow": "əʊ", "oy": "ɔɪ", "r": "ɹ", "sh": "ʃ", "th": "θ", "ua": "ʊə",
                "uh": "ʊ", "uw": "uː", "y": "j", "zh": "ʒ"}


def broad(ipa, keep=""):
    """Broad, convention-neutral IPA; modifiers in `keep` (e.g. "ʰ") are kept."""
    s = unicodedata.normalize("NFD", ipa)
    s = "".join(c for c in s if c in keep or (unicodedata.category(c) != "Mn" and c not in MODIFIERS))
    for a, b in EQUIV.items():
        s = s.replace(a, b)
    return unicodedata.normalize("NFC", s.replace("ː", "").replace(" ", "").replace(".", ""))


def segs(ipa, keep=""):
    return ft.ipa_segs(broad(ipa, keep))


def align(a, b):
    """Levenshtein alignment: for each item of a, the index of its match in b, or None."""
    n, m = len(a), len(b)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1); d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    at, i, j = [None] * n, n, m
    while i > 0 and j > 0:
        if d[i, j] == d[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            at[i - 1] = j - 1; i -= 1; j -= 1
        elif d[i, j] == d[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return at


def paragraph_reading(data):
    """The canonical British reading of the paragraph: units (one per lexicon phone), the word of each unit, the broad
    segments and the unit of each segment (a diphthong is one unit and possibly several segments)."""
    lexicon = json.loads((data / "lexicon" / "lexicon-en.json").read_text(encoding="utf8"))
    units, unit_word = [], []
    for w, word in enumerate(PARAGRAPH.split()):
        for u in lexicon["uk"][word.strip(".,:;").lower()].split(" "):
            units.append(u); unit_word.append(w)
    canon, seg_unit = [], []
    for k, u in enumerate(units):
        for s in segs(u):
            canon.append(s); seg_unit.append(k)
    return units, unit_word, canon, seg_unit


def native_agreement(speakers, canon):
    """Share of England natives transcribed as the canonical segment, per canonical position."""
    england = [sid for sid, s in speakers.items() if "england" in s["groups"]]
    agree = np.zeros(len(canon))
    for sid in england:
        h = segs(speakers[sid]["transcript"]); c2h = align(canon, h)
        agree += np.array([1.0 if j is not None and h[j] == canon[i] else 0.0 for i, j in enumerate(c2h)])
    return agree / max(1, len(england))


@functools.lru_cache(maxsize=None)
def vocab_of(data, model):
    """A recognizer's vocabulary (IPA symbol -> token id) and its blank id."""
    if model == "gbphone":
        v = json.loads((data / "gbphone" / "GBPhone" / "vocab.json").read_text())
        return {GBPHONE_ARPA.get(t, t): i for t, i in v.items()}, v["[PAD]"]
    v = json.loads((data / "hub-qnighy" / "vocab.json").read_text(encoding="utf8"))
    return v, v["<pad>"]


# Single-symbol alternatives for vocabularies written in another convention (American, ASCII g).
ALTERNATIVES = {"ɹ": ["r"], "ɡ": ["g"], "əʊ": ["oʊ"], "ɜ": ["ɝ", "ɚ"], "ɜː": ["ɝ", "ɚ"], "ɒ": ["ɑ", "ɔ"], "ʌ": ["ə"]}


def spell(u, vocab, depth=0):
    """A canonical unit as tokens of a recognizer's vocabulary: the unit, without length, an alternative symbol, its
    fallback sequence, or (vocabularies of single characters, as ZIPA's) its characters."""
    for c in [u, u.replace("ː", "")] + ALTERNATIVES.get(u, []) + ALTERNATIVES.get(u.replace("ː", ""), []):
        if c in vocab:
            return [vocab[c]]
    for k in (u, u.replace("ː", "")):
        if depth < 3 and k in FALLBACK:
            return [t for p in FALLBACK[k] for t in spell(p, vocab, depth + 1)]
    chars = list(u.replace("ː", "")) if "ː" not in vocab else list(u)
    if len(chars) > 1 and depth < 3:
        return [t for c in chars for t in spell(c, vocab, depth + 1)]
    raise KeyError(u)


def evaluation_paths(data, out):
    """Every recording the evaluations need from a recognizer (logits.py, onnx_logits.py)."""
    paths = sorted(p for p in (data / "live").glob("*_uk.wav"))
    paths += sorted(p for v in ("Freya", "Maeve", "Hugh", "Alfie") for p in (data / "ref" / f"live-{v}").glob("p*.wav"))
    labels = json.loads((out / "asr" / "labels.json").read_text(encoding="utf8"))
    paths += [data / lab["wav"] for lab in labels if lab["split"] in ("head", "asr-val")]
    uk = set(json.loads((data / "calib_voices.json").read_text())["uk"])
    paths += sorted(p for v in uk for p in (data / "ref" / f"calib-{v}").glob("*.wav"))
    # Speech Accent Archive speakers (saa_prepare.py), when prepared: written under <out>/saa/wav.
    paths += sorted((out / "saa" / "wav").glob("*.wav"))
    # Its learners of other first languages (saa_others.py), under <out>/saa-others/wav.
    paths += sorted((out / "saa-others" / "wav").glob("*.wav"))
    # Its natives of English born outside the United Kingdom (saa_natives.py), under <out>/saa-natives/wav.
    paths += sorted((out / "saa-natives" / "wav").glob("*.wav"))
    # L2-ARCTIC utterances (l2a_prepare.py), when prepared: written under <out>/l2a/wav.
    paths += sorted((out / "l2a" / "wav").glob("*.wav"))
    return paths


def output_path(data, root, wav):
    """Where a recording's outputs go under logits/<name>: its path in the data folder, or its corpus (saa, l2a)."""
    rel = wav.relative_to(data) if wav.is_relative_to(data) else Path(wav.parent.parent.name) / wav.name
    return root / rel.with_suffix(".bin")


def load_logp(path):
    """Log posteriors of a recording's logits.py outputs (logits_store: its pack, else its own file)."""
    from logits_store import raw_logits
    lg = raw_logits(path).astype(np.float64)
    return lg - np.logaddexp.reduce(lg, axis=1, keepdims=True)


def viterbi(logp, tokens, blank):
    """CTC forced alignment: the frames of each token (a list per token)."""
    T = logp.shape[0]
    ext = [blank]
    for t in tokens:
        ext += [t, blank]
    S = len(ext)
    ext = np.array(ext)
    dp = np.full((T, S), -np.inf); bp = np.zeros((T, S), dtype=np.int8)
    dp[0, 0] = logp[0, ext[0]]
    if S > 1:
        dp[0, 1] = logp[0, ext[1]]
    can_skip = np.zeros(S, dtype=bool)
    can_skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    for t in range(1, T):
        prev = dp[t - 1]
        stay, step = prev, np.r_[-np.inf, prev[:-1]]
        skip = np.where(can_skip, np.r_[-np.inf, -np.inf, prev[:-2]], -np.inf)
        best = np.stack([stay, step, skip])
        arg = best.argmax(0)
        dp[t] = best[arg, np.arange(S)] + logp[t, ext]
        bp[t] = arg
    s = S - 1 if dp[-1, S - 1] >= dp[-1, S - 2] else S - 2
    frames = [[] for _ in tokens]
    for t in range(T - 1, -1, -1):
        if s % 2 == 1:
            frames[s // 2].append(t)
        s -= int(bp[t, s])
    return frames


def unit_gop(logp, units, vocab, blank):
    """Goodness of pronunciation of each unit after CTC forced alignment of the whole reading, averaged over the unit's
    tokens and each token's frames: the mean log posterior (« gop ») and the log posterior ratio against the best other
    token (« lpr », Witt & Young 2000; less sensitive to calibration, saa_control.py). Also the frames of each unit's
    first token."""
    unit_tokens = [spell(u, vocab) for u in units]
    flat = [t for ts in unit_tokens for t in ts]
    owner = [k for k, ts in enumerate(unit_tokens) for _ in ts]
    frames = viterbi(logp, flat, blank)
    gop, lpr, cnt, first = np.zeros(len(units)), np.zeros(len(units)), np.zeros(len(units)), [None] * len(units)
    for k, (tok, fr) in enumerate(zip(flat, frames)):
        if first[owner[k]] is None:
            first[owner[k]] = fr
        if fr:
            other = logp[fr].copy(); other[:, tok] = -np.inf
            gop[owner[k]] += logp[fr, tok].mean(); lpr[owner[k]] += (logp[fr, tok] - other.max(1)).mean(); cnt[owner[k]] += 1
    # A unit without frames means the alignment failed (audio shorter than the reading): no score rather than a
    # perfect one.
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, gop / np.maximum(cnt, 1), np.nan), np.where(cnt > 0, lpr / np.maximum(cnt, 1), np.nan), first


def auc(pos, neg):
    """Probability that a positive scores above a negative (ties count half); unscored items (NaN) are left out."""
    pos, neg = np.asarray(pos, dtype=float), np.asarray(neg, dtype=float)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if not len(pos) or not len(neg):
        return float("nan")
    ranks = rankdata(np.r_[pos, neg])
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


_MIXTURES = {}
_MERGED = {}


def merged(logp, vocab, blank, key):
    """Posteriors summed over the tokens that write the same broad phone (broad(): diacritics and length dropped, a = æ,
    r = ɹ …), the convention the judges' truth is compared in, and their vocabulary. Without it a recognizer that
    writes TRAP « æ » is scored as hearing another sound than « a » (third review, 2026-12-12)."""
    if key not in _MERGED:
        names = {}
        for t, i in vocab.items():
            if i != blank:
                names.setdefault(t if t.startswith(("<", "[", "|")) else broad(t), []).append(i)
        names = {k: v for k, v in names.items() if k}
        _MERGED[key] = ([[blank]] + [names[k] for k in sorted(names)], {k: j + 1 for j, k in enumerate(sorted(names))})
    groups, new = _MERGED[key]
    return np.stack([np.logaddexp.reduce(logp[:, g], axis=1) if len(g) > 1 else logp[:, g[0]] for g in groups], axis=1), new


def recognizer_vocab(data, out, model):
    """A recognizer's vocabulary: written by logits.py next to its outputs for external models, else the base one
    (every fine-tuned run shares it) or GBPhone's."""
    f = out / "logits" / model / "vocab.json"
    if f.exists():
        j = json.loads(f.read_text(encoding="utf8"))
        return j["vocab"], j["blank"]
    return vocab_of(data, "gbphone" if model == "gbphone" else "base")


def unit_scores(data, out, model, corpus, uid, units):
    """Per-unit scores of one utterance, {"gop": …, "lpr": …}: a recognizer's CTC posteriors (unit_gop on its logits)
    or, for mixgop-L<n> / mixll-L<n>, the frozen-feature mixtures of mixgop.py (one score, under both keys). None when
    the utterance was not scored. « a+b » is the late fusion of recognizers a and b: the mean of their scores, fixed
    equal weights (round 8)."""
    if "+" in model:
        parts = [unit_scores(data, out, m, corpus, uid, units) for m in model.split("+")]
        if any(p is None for p in parts):
            return None
        return {k: np.mean([p[k] for p in parts], axis=0) for k in ("gop", "lpr")}
    if model.startswith(("mixgop-", "mixll-")):
        if not _MIXTURES:
            _MIXTURES.update(json.loads((out / "mixgop" / "scores.json").read_text(encoding="utf8")))
        s = _MIXTURES.get(corpus, {}).get(uid)
        if not s:
            return None
        v = np.array([np.nan if x is None else x for x in s[model]], dtype=float)
        return {"gop": v, "lpr": v}
    from logits_store import has_logits
    f = out / "logits" / model / corpus / f"{uid}.bin"
    if not has_logits(f):
        return None
    logp, (vocab, blank) = load_logp(f), recognizer_vocab(data, out, model)
    if not os.environ.get("UNMERGED"):  # UNMERGED=1 reproduces the results published before 2026-12-12, 15:00
        logp, vocab = merged(logp, vocab, blank, (model, len(vocab)))
        units, blank = [broad(u) for u in units], 0
    gop, lpr, _ = unit_gop(logp, units, vocab, blank)
    return {"gop": gop, "lpr": lpr}


def viterbi_graph(logp, slots, blank):
    """CTC forced alignment over a reading with alternatives: slots[k] is the list of acceptable spellings of unit k,
    each a list of token ids, an empty list meaning the unit may be left out. Returns the chosen alternative of each
    slot (None when no path visits it, which needs an empty alternative) and the frames of each token of the chosen
    alternatives: {(k, a, p): frames}."""
    nodes, first, last = [], {}, {}
    for k, alts in enumerate(slots):
        for a, toks in enumerate(alts):
            for p, t in enumerate(toks):
                if p == 0:
                    first[k, a] = len(nodes)
                last[k, a] = len(nodes)
                nodes.append((k, a, p, t))
    K, N = len(slots), len(nodes)
    skippable = [any(len(t) == 0 for t in alts) for alts in slots]
    reach_end = [False] * K + [True]
    for k in range(K - 1, -1, -1):
        reach_end[k] = skippable[k] and reach_end[k + 1]

    def firsts_from(k):
        res = []
        while k < K:
            res += [first[k, a] for a in range(len(slots[k])) if (k, a) in first]
            if not skippable[k]:
                break
            k += 1
        return res
    preds = [[] for _ in range(N)]
    for u, (k, a, p, t) in enumerate(nodes):
        for v in ([u + 1] if p < len(slots[k][a]) - 1 else firsts_from(k + 1)):
            preds[v].append(u)
    start = set(firsts_from(0))
    finals = [last[k, a] for (k, a) in last if reach_end[k + 1]]
    B0, DUMMY = 2 * N, 2 * N + 1
    plist = []
    for v, (_, _, _, t) in enumerate(nodes):
        ps = [v] + ([B0] if v in start else [])
        for u in preds[v]:
            if nodes[u][3] != t:
                ps.append(u)
            ps.append(N + u)
        plist.append(ps)
    plist += [[N + u, u] for u in range(N)] + [[B0], [DUMMY]]
    width = max(len(p) for p in plist)
    P = np.full((len(plist), width), DUMMY, dtype=np.int64)
    for s, ps in enumerate(plist):
        P[s, :len(ps)] = ps
    tok = np.array([n[3] for n in nodes] + [blank] * N + [blank, blank])
    T = logp.shape[0]
    dp = np.full(len(plist), -np.inf)
    dp[B0] = logp[0, blank]
    for v in start:
        dp[v] = logp[0, nodes[v][3]]
    bp = np.zeros((T, len(plist)), dtype=np.int32)
    rows = np.arange(len(plist))
    for t in range(1, T):
        cand = dp[P]
        arg = cand.argmax(1)
        bp[t] = P[rows, arg]
        dp = cand[rows, arg] + logp[t, tok]
        dp[DUMMY] = -np.inf
    ends = finals + [N + u for u in finals]
    s = max(ends, key=lambda e: dp[e])
    if not np.isfinite(dp[s]):  # no path: the audio is shorter than the shortest acceptable reading
        return [None] * K, None
    frames = {}
    for t in range(T - 1, -1, -1):
        if s < N:
            frames.setdefault(nodes[s][:3], []).insert(0, t)
        s = bp[t, s] if t > 0 else s
    chosen = [None] * K
    for (k, a, _p) in frames:
        chosen[k] = a
    return chosen, frames


def graph_scores(logp, slots, blank, empty_lpr=50.0):
    """Per-slot scores after viterbi_graph: {"gop", "lpr"} of the chosen alternative's tokens (mean over tokens of the
    mean over frames), and the chosen alternative. A unit left out by an acceptable empty alternative scores as perfect
    (gop 0, lpr empty_lpr, above any real ratio): accepting its absence is what the alternative means; the truth used
    against it must not contain the same alternatives (saa_variants.py)."""
    chosen, frames = viterbi_graph(logp, slots, blank)
    if frames is None:
        return {"gop": np.full(len(slots), np.nan), "lpr": np.full(len(slots), np.nan)}, chosen
    gop, lpr = np.zeros(len(slots)), np.full(len(slots), empty_lpr)
    for k, a in enumerate(chosen):
        if a is None:
            continue
        g, r, n = 0.0, 0.0, 0
        for p, t in enumerate(slots[k][a]):
            fr = frames.get((k, a, p))
            if fr:
                other = logp[fr].copy(); other[:, t] = -np.inf
                g += logp[fr, t].mean(); r += (logp[fr, t] - other.max(1)).mean(); n += 1
        gop[k], lpr[k] = g / max(n, 1), r / max(n, 1)
    return {"gop": gop, "lpr": lpr}, chosen


# British weak forms of function words (Wells, Longman Pronunciation Dictionary; Cruttenden, Gimson's Pronunciation of
# English), units as in the app's lexicon.
WEAK = {"a": ["ə"], "an": ["ə n"], "and": ["ə n d", "ə n", "n"], "the": ["ð ɪ", "ð i"], "of": ["ə v", "ə"],
        "to": ["t ə", "t ʊ"], "for": ["f ə"], "from": ["f ɹ ə m"], "her": ["h ə", "ɜː", "ə"], "him": ["ɪ m"],
        "his": ["ɪ z"], "them": ["ð ə m", "ə m"], "us": ["ə s"], "at": ["ə t"], "can": ["k ə n", "k n"],
        "was": ["w ə z"], "were": ["w ə"], "some": ["s ə m"], "but": ["b ə t"], "that": ["ð ə t"],
        "into": ["ɪ n t ə"], "we": ["w i"], "she": ["ʃ i"], "be": ["b i"], "are": ["ə"], "have": ["h ə v", "ə v"],
        "has": ["h ə z", "ə z"], "do": ["d ə"], "does": ["d ə z"], "just": ["dʒ ə s t", "dʒ ə s"], "as": ["ə z"],
        "than": ["ð ə n"], "there": ["ð ə"], "your": ["j ə"], "you": ["j ə", "j ʊ"], "me": ["m i"],
        "he": ["h i", "i"], "will": ["w ə l", "l"], "would": ["w ə d", "ə d"], "could": ["k ə d"],
        "should": ["ʃ ə d"], "must": ["m ə s t", "m ə s"]}
FUNCTION_TH = {"the", "this", "that", "them", "there", "they", "their", "these", "those", "than"}
VOWELS = set("aeiouæɑɒɔəɛɜɪʊʌɐ")


def is_consonant(u):
    return bool(u) and u[0] not in VOWELS


def knowledge_alternatives(words, word_units):
    """Connected-speech alternatives of each unit of a reading (saa_variants.py, METHODOLOGY.md §6.2d): words are the
    lower-case words, word_units[w] the units of word w. Returns, per unit in reading order, the set of alternative
    spellings beyond the unit itself (tuples of units; () = left out): weak forms of function words (WEAK), word-final
    /t d/ between consonants left out, word-final /t/ glottalised before a consonant, word-final /n/ assimilated before
    bilabials and velars, /ð/ of a function word left out after /s z t d/."""
    flat = [u for ws in word_units for u in ws]
    index, k = [], 0
    for ws in word_units:
        index.append(list(range(k, k + len(ws)))); k += len(ws)
    alts = [set() for _ in flat]
    for w, word in enumerate(words):
        ks = index[w]
        if not ks:
            continue
        strong = [flat[k] for k in ks]
        for weak in WEAK.get(word, []):
            wu = weak.split(" ")
            for i, j in enumerate(align(strong, wu)):
                alts[ks[i]].add(() if j is None else (wu[j],))
        nxt = index[w + 1] if w + 1 < len(words) else []
        prv = index[w - 1] if w > 0 else []
        last = ks[-1]
        if nxt and is_consonant(flat[nxt[0]]):
            if flat[last] in ("t", "d") and len(ks) > 1 and is_consonant(flat[ks[-2]]):
                alts[last].add(())
            if flat[last] == "t":
                alts[last].add(("ʔ",))
        if nxt and flat[last] == "n":
            if flat[nxt[0]] in ("p", "b", "m"):
                alts[last].add(("m",))
            if flat[nxt[0]] in ("k", "ɡ"):
                alts[last].add(("ŋ",))
        if word in FUNCTION_TH and flat[ks[0]] == "ð" and prv and flat[prv[-1]] in ("s", "z", "t", "d"):
            alts[ks[0]].add(())
    for k, u in enumerate(flat):
        alts[k].discard((u,))
    return alts


def unit_positions(speakers, canon, seg_unit, n_units, agree, threshold=0.7):
    """Unit-level evaluation positions (a diphthong or an affricate is one unit even when panphon splits it, so it is
    counted once): units whose every segment has native agreement >= threshold (« reliable ») and those among them
    that are a French consonant contrast. Also a function giving a speaker's unit errors (any of the unit's segments
    heard otherwise)."""
    segs_of = [[i for i in range(len(canon)) if seg_unit[i] == k] for k in range(n_units)]
    reliable = np.array([k for k in range(n_units) if segs_of[k] and all(agree[i] >= threshold for i in segs_of[k])])
    contrast = np.array([k for k in reliable if len(segs_of[k]) == 1 and canon[segs_of[k][0]] in CONTRASTS])

    def errors(transcript):
        h = segs(transcript); c2h = align(canon, h)
        seg_err = [j is None or h[j] != canon[i] for i, j in enumerate(c2h)]
        return np.array([any(seg_err[i] for i in segs_of[k]) for k in range(n_units)])
    return reliable, contrast, errors


def auc_family(score_of, error_of, phone_of, ids):
    """Three AUCs of an error score (higher = more likely an error) over speakers `ids`: pooled over every speaker and
    phone; the mean of per-speaker AUCs (immune to ranking speakers); the phone-stratified AUC (within each phone type,
    weighted by its number of error/correct pairs; immune to ranking phone types). score_of(sid), error_of(sid) and
    phone_of(sid) give aligned arrays."""
    s = np.concatenate([score_of(i) for i in ids]); e = np.concatenate([error_of(i) for i in ids])
    p = np.concatenate([phone_of(i) for i in ids])
    pooled = auc(s[e], s[~e])
    per = [auc(score_of(i)[error_of(i)], score_of(i)[~error_of(i)]) for i in ids
           if error_of(i).any() and (~error_of(i)).any()]
    num, den = 0.0, 0.0
    for ph in np.unique(p):
        m = p == ph
        npos, nneg = int((e & m).sum()), int((~e & m).sum())
        if npos and nneg:
            num += auc(s[e & m], s[~e & m]) * npos * nneg; den += npos * nneg
    return {"pooled": pooled, "per_speaker": float(np.mean(per)) if per else float("nan"),
            "phone_stratified": num / den if den else float("nan")}


def phone_stratified(score, err, phone):
    """The phone-stratified AUC alone (auc_family's, over flat arrays; NaN scores left out), for many resamples."""
    ok = ~np.isnan(score)
    score, err, phone = score[ok], err[ok], phone[ok]
    num = den = 0.0
    for p in np.unique(phone):
        m = phone == p
        npos, nneg = int(err[m].sum()), int((~err[m]).sum())
        if npos and nneg:
            num += auc(score[m][err[m]], score[m][~err[m]]) * npos * nneg
            den += npos * nneg
    return num / den if den else float("nan")


class Strata:
    """Weighted AUC within each phone, weighted by its number of error/correct pairs, for many weightings at once."""
    def __init__(self, score, err, phone):
        self.parts = []
        for p in np.unique(phone):
            i = np.where((phone == p) & ~np.isnan(score))[0]
            if err[i].any() and (~err[i]).any():
                i = i[np.argsort(score[i], kind="stable")]
                self.parts.append((i, err[i]))

    def auc(self, w):
        num = den = 0.0
        for i, e in self.parts:
            x = w[i]; neg = np.where(e, 0.0, x)
            below = np.cumsum(neg) - neg / 2
            num += (x * e * below).sum(); den += (x * e).sum() * neg.sum()
        return num / den if den else np.nan


def bootstrap_picks(ids, n=2000, seed=0):
    """Speaker-level bootstrap resamples (with replacement), shared by every comparison of a script."""
    rng = np.random.default_rng(seed)
    return [list(rng.choice(ids, len(ids))) for _ in range(n)]


def interval(values):
    """2.5 / 50 / 97.5 % of a bootstrap distribution (a two-sided 95 % interval)."""
    return [round(float(np.percentile(values, q)), 4) for q in (2.5, 50, 97.5)]
