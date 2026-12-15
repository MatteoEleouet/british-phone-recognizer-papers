# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED (measure.sh, 2026-12-14): alignments and counts (counts(), nw()) on CUDA; f1-protocol.json reproduced.
"""What the F1 published on L2-ARCTIC measures (METHODOLOGY.md §4.34): the usual score and a strict one, for systems that do
not listen, for PER-MDD reproduced (per_mdd.py), and for one recognizer whose output is padded with more phones.

Usual F1: the public code's rule (IF-MDD's mpd_summary, MDD-Metric's ins_del_cor_sub_analysis.py): the output is aligned with
the human transcription; an added phone is never a false alarm. Strict F1: the output is aligned with the reference phones,
and an added phone is a false alarm unless the human heard one at that place. Places only: as strict, added phones left out.

The scorer is written twice, once to read and once to run. align() and judge() are the definition, one file at a time in plain
Python: mdd_score.py (the released one-command scorer) uses them, nothing else does. counts() computes the same counts for many
files at once on the GPU: the Needleman-Wunsch tables of align() row by row for every pair of a block, the walk back of align()
on those tables for every pair at once (the same tests in the same order, so the same alignments), then judge()'s rules as
tensor operations over every event of every file. The repository's results come from counts().

Usage (run.sh): python f1_protocol.py /data /out   Writes <out>/saa/f1-protocol.json.
"""
import io
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    from gpu_bootstrap import blocking_sync
    blocking_sync()  # the CPU sleeps while it waits for the GPU
except ImportError:
    pass
import pyarrow.parquet as pq
import torch

data, out = Path(sys.argv[1]), Path(sys.argv[2])
PHONES = "AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH".split()
sentence = lambda r: r["transcript"].lower().strip(" .")
PARQUET_COLUMNS = ["speaker_id", "utterance_id", "transcript", "native_language", "manual_events"]  # what the scorer reads of a file
DEV = "cuda"


TIES, MATCH = "pair first", 1  # MDD-Metric's; the other alignments are tried as a check


def align(a, b):
    """Needleman-Wunsch as MDD-Metric's (match 1, mismatch and gap -1; ties: the pair, then a gap in b): [(i or None, j or None)].
    The definition, one pair at a time (mdd_score.py); nw() is the same on the GPU for many pairs."""
    n, m = len(a), len(b); S = [[-j for j in range(m + 1)]]
    for i in range(1, n + 1):
        prev, row, x = S[-1], [-i], a[i - 1]
        for j in range(1, m + 1):
            row.append(max(prev[j - 1] + (MATCH if x == b[j - 1] else -1), prev[j] - 1, row[-1] - 1))
        S.append(row)
    i, j, res = n, m, []
    while i or j:
        pair = i and j and S[i][j] == S[i - 1][j - 1] + (MATCH if a[i - 1] == b[j - 1] else -1); gap = (i and S[i][j] == S[i - 1][j] - 1) or (j and S[i][j] == S[i][j - 1] - 1)
        if pair and (TIES == "pair first" or not gap):
            i, j = i - 1, j - 1; res.append((i, j))
        elif i and S[i][j] == S[i - 1][j] - 1:
            i -= 1; res.append((i, None))
        else:
            j -= 1; res.append((None, j))
    return res[::-1]


def events(r):
    """[(reference phone or None, heard phone or None)] of one file, silences left out."""
    fold = lambda p: None if p is None else re.sub("[^A-Z]", "", p) or "ERR"
    return [(fold(e["canonical_phoneme"]), fold(e["perceived_phoneme"]) if e["error_type"] != "substitution" or e["perceived_phoneme"] else "ERR")
            for e in r["manual_events"] if e["canonical_phoneme"] or e["perceived_phoneme"]]


def judge(job):
    """Counts of one file: usual (TA, FR, FA, TR), strict, places only, edits and phones heard. The definition (mdd_score.py);
    counts() is the same on the GPU for many files."""
    ev, hyp = job; ref = [c for c, _ in ev if c]; heard = [p for _, p in ev if p]; u, s, w = Counter(), Counter(), Counter()
    to_heard = {i: j for i, j in align(heard, hyp) if i is not None}; pairs = align(ref, hyp); to_ref = {i: j for i, j in pairs if i is not None}
    added, at = Counter(), 0
    for i, j in pairs:
        if i is None:
            added[at] += 1
        else:
            at = i + 1
    i = k = 0; extra = Counter()
    for c, p in ev:
        if p:
            j = to_heard[k]; same = j is not None and hyp[j] == p; k += 1
            if c == p:
                u["TA" if same else "FR"] += 1; u["COR"] += same
            elif c:
                u["TR" if same or j is None or hyp[j] != c else "FA"] += 1; u["CD"] += same
            else:
                u["FA" if j is None else "TR"] += 1; u["CD"] += same
        if c:
            ok = to_ref[i] is not None and hyp[to_ref[i]] == c; i += 1
            if not p:
                u["FA" if ok else "TR"] += 1; u["CD"] += to_ref[i - 1] is None
            for t in (s, w):
                t[("TA" if ok else "FR") if c == p else ("FA" if ok else "TR")] += 1
        else:
            extra[i] += 1
    for g in set(added) | set(extra):
        s["TR"] += min(added[g], extra[g]); s["FR"] += max(0, added[g] - extra[g]); s["FA"] += max(0, extra[g] - added[g])
    edits = sum(i is None or j is None or heard[i] != hyp[j] for i, j in align(heard, hyp))
    return u, s, w, edits, len(heard)


# ---- The same on the GPU -------------------------------------------------------------------------------------------------------
VOCAB = {}  # phone -> integer, shared by every call so that equal phones get equal numbers
ids = lambda s: [VOCAB.setdefault(x, len(VOCAB)) for x in s]


def _rows(flat, lens, offs, blk, width, fill):
    """The sequences blk (lengths lens, starts offs in the flat tensor) as the rows of a matrix padded with fill, on the GPU."""
    L = torch.tensor([lens[k] for k in blk], device=DEV); O = torch.tensor([offs[k] for k in blk], device=DEV)
    res = torch.full((len(blk), width), fill, dtype=torch.long, device=DEV)
    r = torch.repeat_interleave(torch.arange(len(blk), device=DEV), L)
    col = torch.arange(len(r), device=DEV) - torch.repeat_interleave(L.cumsum(0) - L, L)
    res[r, col] = flat[torch.repeat_interleave(O, L) + col]
    return res


@torch.no_grad()
def nw(a, la, b, lb, match=None, ties=None, budget=1 << 25):
    """align(a_k, b_k) for every pair k, on CUDA: a and b hold the sequences of integers one after another (flat tensors on the
    GPU), la and lb their lengths. Returns (amap, bgap, offsets in a, offsets in b): amap holds for each element of each a_k the
    position in b_k it is paired with, -1 for none; bgap holds for each element of each b_k -1 when paired, else the number of
    a_k's elements placed before it (judge()'s « at »). Each ends with one spare cell (-1). Pairs go in blocks of similar sizes,
    the table of a block at most `budget` cells: the table one row at a time for every pair of the block (the left neighbour
    unrolled as a running maximum: S[i, j] = max over k <= j of t[k] - (j - k)), then the move align()'s walk back takes from
    every cell, and each pair's path by pointer doubling."""
    match = MATCH if match is None else match; ties = TIES if ties is None else ties
    oa, ob = [0] * len(la), [0] * len(la)
    for k in range(1, len(la)):
        oa[k], ob[k] = oa[k - 1] + la[k - 1], ob[k - 1] + lb[k - 1]
    amap = torch.full((sum(la) + 1,), -1, dtype=torch.long, device=DEV); bgap = torch.full((sum(lb) + 1,), -1, dtype=torch.long, device=DEV)
    order = sorted(range(len(la)), key=lambda k: (lb[k], la[k])); start = 0
    while start < len(order):
        n = m = 0; end = start
        while end < len(order):
            n2, m2 = max(n, la[order[end]]), max(m, lb[order[end]])
            if end > start and (end - start + 1) * (n2 + 1) * (m2 + 1) > budget:
                break
            n, m, end = n2, m2, end + 1
        blk = order[start:end]; start = end; K = len(blk)
        A = _rows(a, la, oa, blk, max(n, 1), -2); B = _rows(b, lb, ob, blk, max(m, 1), -1)  # padding matches nothing
        j = torch.arange(m + 1, device=DEV, dtype=torch.int32)
        D = torch.empty((K, n + 1, m + 1), dtype=torch.int32, device=DEV)
        D[:, 0] = -j
        for i in range(1, n + 1):
            s = torch.where(B[:, :m] == A[:, i - 1:i], match, -1).int()
            t = torch.maximum(D[:, i - 1, :-1] + s, D[:, i - 1, 1:] - 1)
            t = torch.cat([torch.full((K, 1), -i, dtype=torch.int32, device=DEV), t], 1)
            D[:, i] = torch.cummax(t + j, 1).values - j
        # The move align()'s walk back takes from every cell (its tests, in its order): diagonal, up, else left; then the cells
        # of each pair's path from (len a, len b), found by pointer doubling (round r adds the cells 2^r to 2^(r+1) - 1 moves on).
        W, C = m + 1, (n + 1) * (m + 1)
        pair = torch.zeros((K, n + 1, m + 1), dtype=torch.bool, device=DEV); up = torch.zeros_like(pair); left = torch.zeros_like(pair)
        pair[:, 1:, 1:] = D[:, 1:, 1:] == D[:, :-1, :-1] + torch.where(A[:, :n, None] == B[:, None, :m], match, -1).int()
        up[:, 1:, :] = D[:, 1:, :] == D[:, :-1, :] - 1
        left[:, :, 1:] = D[:, :, 1:] == D[:, :, :-1] - 1
        diag = pair if ties == "pair first" else pair & ~(up | left)
        go_up = ~diag & up; go_left = ~diag & ~up; go_left[:, 0, 0] = False
        del D, pair, left
        cell = torch.arange(C, device=DEV).view(1, n + 1, m + 1)
        J = torch.where(diag, cell - W - 1, torch.where(go_up, cell - W, cell - 1)).view(K, C); J[:, 0] = 0
        on = torch.zeros((K, C), dtype=torch.bool, device=DEV)
        on[torch.arange(K, device=DEV), torch.tensor([la[k] * W + lb[k] for k in blk], device=DEV)] = True
        for _ in range(max(la[k] + lb[k] for k in blk).bit_length()):
            on |= torch.zeros((K, C), dtype=torch.int32, device=DEV).scatter_add_(1, J, on.int()) > 0
            J = J.gather(1, J)
        on = on.view(K, n + 1, m + 1)
        offa = torch.tensor([oa[k] for k in blk], device=DEV); offb = torch.tensor([ob[k] for k in blk], device=DEV)
        k_, i_, j_ = (on & diag).nonzero(as_tuple=True)  # (i - 1, j - 1) paired
        amap[offa[k_] + i_ - 1] = j_ - 1
        k_, i_, j_ = (on & go_left).nonzero(as_tuple=True)  # (None, j - 1): i elements of a before it
        bgap[offb[k_] + j_ - 1] = i_
    return amap, bgap, oa, ob


def nw_lists(pairs, **kw):
    """nw() of (a, b) pairs given as lists of integers."""
    t = lambda x: torch.tensor(x, dtype=torch.long, device=DEV)
    return nw(t([x for a, _ in pairs for x in a]), [len(a) for a, _ in pairs], t([x for _, b in pairs for x in b]), [len(b) for _, b in pairs], **kw)


_EVENTS = {}  # the event side of the last job lists seen, by the identity of their event lists (kept alive here)


def _event_side(evs):
    """Per event: its job, canonical and heard phone (-1: none), reference and heard position (flat; none: one past the end),
    the number of reference phones before it in its file; the reference and heard phones (flat), their lengths and the job of
    each reference phone. Built once per list of event lists."""
    key = tuple(map(id, evs))
    if key not in _EVENTS:
        job, c_id, p_id, r_at, h_at, before, R, H, lr, lh = [], [], [], [], [], [], [], [], [], []
        nR = sum(c is not None for ev in evs for c, _ in ev); nH = sum(p is not None for ev in evs for _, p in ev)
        for f, ev in enumerate(evs):
            i = k = 0
            for c, p in ev:
                job.append(f); c_id.append(VOCAB.setdefault(c, len(VOCAB)) if c else -1); p_id.append(VOCAB.setdefault(p, len(VOCAB)) if p else -1)
                r_at.append(len(R) if c else nR); h_at.append(len(H) if p else nH); before.append(i)
                if c:
                    R.append(c_id[-1]); i += 1
                if p:
                    H.append(p_id[-1]); k += 1
            lr.append(i); lh.append(k)
        t = lambda x: torch.tensor(x, dtype=torch.long, device=DEV)
        side = dict(zip(("job", "c", "p", "r_at", "h_at", "before", "R", "H"), map(t, (job, c_id, p_id, r_at, h_at, before, R + [-3], H))))
        side.update(lr=lr, lh=lh, r_job=t([f for f, n in enumerate(lr) for _ in range(n)]))
        if len(_EVENTS) >= 8:
            _EVENTS.pop(next(iter(_EVENTS)))
        _EVENTS[key] = (evs, side)
    return _EVENTS[key][1]


class Aligned:
    """Every event of every (events, output) job, and the two alignments judge() reads (heard phones and reference phones
    against the output), as flat tensors on the GPU: the event side of _event_side(); per output phone its phone and job; amapR,
    amapH (output position paired with each reference and heard phone, -1: none, with a spare cell), bgapR, bgapH (nw's bgap of
    each output phone against the reference and the heard phones). Positions past the end name a spare cell."""

    @torch.no_grad()
    def __init__(self, jobs, ties=None, match=None):
        e = _event_side([ev for ev, _ in jobs])
        for name in ("job", "c", "p", "r_at", "h_at", "before", "R", "r_job"):
            setattr(self, name, e[name])
        ys = [ids(h) for _, h in jobs]; ly = [len(y) for y in ys]
        self.N = len(jobs)
        Y = torch.tensor([x for y in ys for x in y], dtype=torch.long, device=DEV); L = torch.tensor(ly, device=DEV)
        self.Y = torch.cat([Y, Y.new_full((1,), -4)]); self.y_job = torch.repeat_interleave(torch.arange(self.N, device=DEV), L)
        self.oY = torch.cat([L.new_zeros(1), L.cumsum(0)])
        amap, bgap, _, _ = nw(torch.cat([e["R"][:-1], e["H"]]), e["lr"] + e["lh"], torch.cat([Y, Y]), ly + ly, match, ties)
        nR, nY = len(e["R"]) - 1, len(Y)
        self.amapR, self.amapH = amap[:nR + 1].clone(), amap[nR:]  # each with its spare cell (-1)
        self.amapR[nR] = -1
        self.bgapR, self.bgapH = bgap[:nY], bgap[nY:nY + nY]
        self.has_c, self.has_p = self.c >= 0, self.p >= 0

    def output_at(self, job, j):
        """The output phone at position j (local, -1: none) of each event's job; -4 for none."""
        return self.Y[torch.where(j >= 0, self.oY[job] + j, len(self.Y) - 1)]

    def per_job(self, x, job):
        return torch.zeros(self.N, dtype=torch.float64, device=DEV).index_add_(0, job, x.double())


COLUMNS = ("usual TR", "usual FR", "usual FA", "intermediate TR", "intermediate FR", "intermediate FA", "strict TR", "strict FR",
           "strict FA", "places TR", "places FR", "places FA", "heard TR", "heard FR", "heard FA", "correct diagnoses",
           "usual true rejections", "usual true acceptances", "edits", "phones heard")


@torch.no_grad()
def counts(jobs, ties=None, match=None):
    """judge()'s counts of every (events, output) job, on the GPU, as a jobs x 20 float64 tensor (COLUMNS; f1_public.judged's
    vector): TR, FR, FA under the usual rule, the intermediate (usual plus one false rejection per output phone paired with no
    heard phone), the strict, places only and heard-phone rules; correct diagnoses, usual true rejections and acceptances, edits
    between heard phones and output, phones heard. ties, match: the aligner (default TIES, MATCH)."""
    a = Aligned(jobs, ties, match); c, p, J = a.c, a.p, a.job
    jH = torch.where(a.has_p, a.amapH[a.h_at], -1); yH = a.output_at(J, jH)
    jR = torch.where(a.has_c, a.amapR[a.r_at], -1); yR = a.output_at(J, jR)
    same = a.has_p & (yH == p); ok = a.has_c & (yR == c)
    eq = a.has_c & a.has_p & (c == p); sub = a.has_c & a.has_p & (c != p); ins = ~a.has_c & a.has_p; dele = a.has_c & ~a.has_p
    sub_tr = sub & (same | (jH < 0) | (yH != c))
    uTR = sub_tr | (ins & (jH >= 0)) | (dele & ~ok)
    uFR = eq & ~same
    uFA = (sub & ~sub_tr) | (ins & (jH < 0)) | (dele & ok)
    uTA = eq & same
    uCD = (sub & same) | (ins & same) | (dele & (jR < 0))
    wTR, wFR, wFA = a.has_c & ~eq & ~ok, eq & ~ok, a.has_c & ~eq & ok
    ed = (a.has_p & (jH < 0)) | (a.has_p & (jH >= 0) & (yH != p))
    # Added output phones (unpaired with any reference phone) and added heard phones, by place: the strict rule pairs them.
    G = int(a.before.max()) + 2 if len(a.before) else 2
    extra = torch.zeros(a.N * G, dtype=torch.float64, device=DEV).index_add_(0, (J * G + a.before)[ins], torch.ones(int(ins.sum()), dtype=torch.float64, device=DEV)).view(a.N, G)
    lone = a.bgapR >= 0
    added = torch.zeros(a.N * G, dtype=torch.float64, device=DEV).index_add_(0, (a.y_job * G + a.bgapR)[lone], torch.ones(int(lone.sum()), dtype=torch.float64, device=DEV)).view(a.N, G)
    lone_heard = a.per_job(a.bgapH >= 0, a.y_job)
    pj = lambda x: a.per_job(x, J)
    u = [pj(uTR), pj(uFR), pj(uFA)]; cd = pj(uCD)
    s = [pj(wTR) + torch.minimum(added, extra).sum(1), pj(wFR) + (added - extra).clamp(min=0).sum(1), pj(wFA) + (extra - added).clamp(min=0).sum(1)]
    w = [pj(wTR), pj(wFR), pj(wFA)]
    return torch.stack(u + [u[0], u[1] + lone_heard, u[2]] + s + w + [cd, u[1], u[2] + u[0] - cd] + [cd, u[0], pj(uTA), pj(ed) + lone_heard, pj(a.has_p)], 1)


def f1(c):
    P, R = c["TR"] / max(1, c["TR"] + c["FR"]), c["TR"] / max(1, c["TR"] + c["FA"])
    return 2 * P * R / max(1e-9, P + R), P, R


def total(C):
    """The scores of summed counts (counts()'s columns)."""
    t = [int(x) for x in C.sum(0).tolist()]
    rule = lambda i: dict(zip(("TR", "FR", "FA"), t[3 * i:3 * i + 3]))
    return {"usual F1, precision, recall": [round(x, 4) for x in f1(rule(0))], "strict": [round(x, 4) for x in f1(rule(2))], "places only": [round(x, 4) for x in f1(rule(3))],
            "usual false rejections, diagnosis errors": [round(t[1] / max(1, t[1] + t[17]), 4), round(1 - t[15] / max(1, t[0]), 4)],
            "phone error rate": round(t[18] / t[19], 4)}


def readers(train):
    by = defaultdict(list)
    for r in train:
        by[sentence(r)].append((r["speaker_id"], r["native_language"], events(r)))
    return by


def text_tallies(rows, by):
    """For each row: its reference phones and, per other reader of its sentence, (same first language, [(reference place, what
    that reader was heard to say there)]) at the places where the two readings' reference phones are paired and equal. The
    alignments of the reference sequences are made on the GPU (nw), all at once."""
    pairs, jobs = {}, []
    for r in rows:
        ref = [c for c, _ in events(r) if c]; others = []
        for spk, l1, ev in by.get(sentence(r), []):
            if spk != r["speaker_id"]:
                own = [(c, p) for c, p in ev if c]; key = (tuple(ref), tuple(c for c, _ in own))
                pairs.setdefault(key, len(pairs)); others.append((l1 == r["native_language"], own, key))
        jobs.append((ref, others))
    keys = list(pairs)
    amap, _, oa, _ = nw_lists([(ids(a), ids(b)) for a, b in keys]); amap = amap.tolist()
    res = []
    for ref, others in jobs:
        votes = []
        for near, own, key in others:
            o = oa[pairs[key]]
            votes.append((near, [(i, own[j][1]) for i in range(len(ref)) for j in [amap[o + i]] if j >= 0 and own[j][0] == ref[i]]))
        res.append((ref, votes))
    return res


def text_only(tally, limit, near):
    """What the other readers of the sentence said, where enough of them missed the reference (text_tallies' row). No audio."""
    ref, readers_ = tally; votes = [Counter() for _ in ref]; miss = [0] * len(ref); n = [0] * len(ref)
    for same_l1, at in readers_:
        w = near if same_l1 else 1
        for i, said in at:
            n[i] += w
            if said != ref[i]:
                miss[i] += w; votes[i][said] += w
    said = [votes[i].most_common(1)[0][0] if n[i] and miss[i] / n[i] >= limit else ref[i] for i in range(len(ref))]
    return [p for p in said if p]


# The base recognizer's tokens in the corpus' phones.
ARPA = {"ɑ": "AA", "ɒ": "AA", "æ": "AE", "a": "AE", "ʌ": "AH", "ə": "AH", "ɐ": "AH", "ɔ": "AO", "aʊ": "AW", "aɪ": "AY", "b": "B", "tʃ": "CH", "d": "D", "ð": "DH", "ɛ": "EH", "e": "EH", "ɚ": "ER",
        "ɜ": "ER", "ɝ": "ER", "eɪ": "EY", "f": "F", "ɡ": "G", "h": "HH", "ɪ": "IH", "ᵻ": "IH", "i": "IY", "dʒ": "JH", "k": "K", "l": "L", "ɫ": "L", "m": "M", "n": "N", "ŋ": "NG", "oʊ": "OW", "əʊ": "OW", "o": "OW",
        "ɔɪ": "OY", "p": "P", "ɹ": "R", "r": "R", "ɾ": "T", "s": "S", "ʃ": "SH", "t": "T", "θ": "TH", "ʊ": "UH", "u": "UW", "v": "V", "w": "W", "j": "Y", "z": "Z", "ʒ": "ZH", "ɛɹ": "EH R", "ɪɹ": "IH R",
        "ʊɹ": "UH R", "ɔɹ": "AO R", "ɑɹ": "AA R", "oɹ": "AO R", "aɪɚ": "AY ER", "aɪə": "AY AH", "əl": "AH L", "iə": "IY AH", "ʔ": "T", "n̩": "AH N"}


def normalised(x):
    """A waveform (numpy, mono or channels last) on the GPU, mono, zero mean and unit variance (numpy's variance: no correction)."""
    x = torch.from_numpy(x).to(DEV)
    x = x if x.ndim == 1 else x.mean(1)
    return (x - x.mean()) / torch.sqrt(x.var(correction=0) + 1e-7)


def first_two(lp, blank, known, name):
    """Greedy CTC decoding of T x V log posteriors on the GPU: [(phones of each emitted token, phones of the best other token
    among those with an equivalent at that frame)], and the emitted tokens."""
    best = lp.argmax(-1)
    second = lp.masked_fill(~known, -1e9).scatter(1, best[:, None], -1e9).argmax(-1)
    keep = (best != blank) & (best != torch.cat([best.new_full((1,), -1), best[:-1]]))
    b, s = best[keep].tolist(), second[keep].tolist()
    return [(name(x), name(y)) for x, y in zip(b, s)], b


def base_output(test):
    """{file: [(phones said, phones of the second choice)]}."""
    import soundfile as sf

    from layer_probe import load_ctc
    from saa_common import vocab_of
    vocab, blank = vocab_of(data, "base"); tok = {i: t for t, i in vocab.items()}; model = load_ctc("facebook/wav2vec2-xlsr-53-espeak-cv-ft").cuda().eval(); lost = Counter(); res = {}
    name = lambda t: ARPA.get(tok.get(t, "").replace("ː", ""), "").split()
    known = torch.tensor([bool(name(i)) for i in range(model.config.vocab_size)]).cuda()
    for r in test:
        x, _ = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        with torch.no_grad():
            lp = model(normalised(x)[None]).logits[0].log_softmax(-1)
        said, emitted = first_two(lp, blank, known, name)
        lost.update(tok.get(b) for b in emitted if not name(b))
        res[f"{r['speaker_id']}_{r['utterance_id']}"] = said
    print("tokens without an equivalent:", dict(+lost)); return res


if __name__ == "__main__":
    train, test = (pq.read_table(data / "l2arctic-manual" / f"{s}.parquet", columns=PARQUET_COLUMNS + ["audio"] * (s == "test")).to_pylist() for s in ("train", "test")); by = readers(train); key = lambda r: f"{r['speaker_id']}_{r['utterance_id']}"
    truth = {key(r): events(r) for r in test}; base = base_output(test); rng = random.Random(0); H = {}
    print("test files whose sentence the training learners read:", sum(sentence(r) in by for r in test), "of", len(test), "; missed phones:", round(sum(c != p for e in truth.values() for c, p in e) / sum(map(len, truth.values())), 4), flush=True)
    run = lambda hyp, truth_, ties=None, match=None: total(counts([(truth_[k], hyp[k]) for k in truth_], ties, match))
    t_truth = {key(r): events(r) for r in train}; grid = {}
    t_tally, tally = text_tallies(train, by), text_tallies(test, by)
    for near in (1, 3, 10):
        for limit in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            grid[near, limit] = run({key(r): text_only(t, limit, near) for r, t in zip(train, t_tally)}, t_truth)["usual F1, precision, recall"][0]
    plain = max((g for g in grid if g[0] == 1), key=grid.get); l1 = max(grid, key=grid.get); print("limits chosen on the training learners:", plain, l1)
    H["reference phones as they are"] = {k: [c for c, _ in e if c] for k, e in truth.items()}
    H["text only"] = {key(r): text_only(t, plain[1], 1) for r, t in zip(test, tally)}
    H["text only, and the first language"] = {key(r): text_only(t, l1[1], l1[0]) for r, t in zip(test, tally)}
    H["all 39 phones for each reference phone"] = {k: PHONES * sum(c is not None for c, _ in e) for k, e in truth.items()}
    for v, h in json.loads((out / "l2a" / "per-mdd.json").read_text(encoding="utf8")).items():
        H[f"PER-MDD, {v}"] = h
    H["base recognizer"] = {k: [p for a, _ in s for p in a] for k, s in base.items()}
    H["base, second choice added"] = {k: [p for a, b in s for p in a + b] for k, s in base.items()}
    for n in (1, 2, 4):
        H[f"base, {n} random phone{'s' * (n > 1)} added after each"] = {k: [p for a, _ in s for p in a + [rng.choice(PHONES) for _ in range(n)]] for k, s in base.items()}
    res = {"limits": [plain, l1]}
    for name, h in H.items():
        res[name] = run(h, truth); r = res[name]
        print(f"{name:52s} usual F1 {100 * r['usual F1, precision, recall'][0]:5.1f} | strict {100 * r['strict'][0]:5.1f} | places only {100 * r['places only'][0]:5.1f} (P {100 * r['places only'][1]:.1f}, R {100 * r['places only'][2]:.1f}) | PER {100 * r['phone error rate']:6.1f}", flush=True)
    u = res["PER-MDD, as the paper"]; print("PER-MDD here: P, R", u["usual F1, precision, recall"][1:], "FRR, DER", u["usual false rejections, diagnosis errors"], "; paper: 0.718, 0.676, 0.044, 0.378")
    for ties, match in (("gap first", 1), ("pair first", 0), ("gap first", 0)):  # 0: the plain edit distance
        r = {n: run(H[n], truth, ties, match)["usual F1, precision, recall"][0] for n in ("text only", "PER-MDD, as the paper", "PER-MDD, other sentences only", "base recognizer", "base, second choice added", "base, 1 random phone added after each")}
        res[f"usual F1, {ties}, match {match}"] = r; print(ties, match, r, flush=True)
    (out / "saa" / "f1-protocol.json").write_text(json.dumps(res, indent=1), encoding="utf8")
