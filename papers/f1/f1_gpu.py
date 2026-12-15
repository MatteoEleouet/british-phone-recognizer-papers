# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""f1_protocol.judge and f1_public.judged on CUDA, for many files at once (METHODOLOGY.md §4.64).

align: f1_protocol.align (Needleman-Wunsch, match +1, mismatch and gap -1; traceback from the end, the pair first, then a gap in
the first sequence, then a gap in the second) for a batch of pairs: the score tables row by row for every pair at once (the left
neighbour unrolled as a running maximum), then the traceback, one step of every pair at once, on the GPU.
judged: judge's count walk over every event of every file as tensor operations, giving f1_public.judged's vector (TR, FR, FA of
the usual, intermediate, strict, places-only and heard-phone rules; correct diagnoses, usual TR, usual TA, edits, phones heard)
followed by the new rule's TR, FR, FA (strict with diagnosis: a strict true rejection kept only with the heard phone, the others
counted as false acceptances).
measures: F1 (f1_protocol.f1's formula), precision and recall of each rule, DER, false rejection rate and PER from summed count
vectors, any leading shape (one row per bootstrap draw).
weights: f1_public.py's 1000 joint resamplings of speakers and sentences (numpy's generator, seed 0, the same integers), counted
on the GPU.

Strings only become integer ids here; every count, alignment, sum and percentile runs on the GPU.
"""
import numpy as np
import torch

DEV = "cuda"
RULES = ("usual", "intermediate", "strict", "places only", "heard phone", "strict with diagnosis")
WIDTH = 23


def _tables(A, B):
    """Needleman-Wunsch score tables (int32, P x (n+1) x (m+1)) of the padded id rows A (P x n, padding -2) and B (P x m, -1)."""
    P, n = A.shape; m = B.shape[1]
    j = torch.arange(m + 1, device=DEV, dtype=torch.int32)
    D = torch.empty((P, n + 1, m + 1), dtype=torch.int32, device=DEV)
    D[:, 0] = -j
    for i in range(1, n + 1):
        s = torch.where(B == A[:, i - 1:i], 1, -1).int()
        t = torch.maximum(D[:, i - 1, :-1] + s, D[:, i - 1, 1:] - 1)
        t = torch.cat([torch.full((P, 1), -i, dtype=torch.int32, device=DEV), t], 1)
        D[:, i] = torch.cummax(t + j, 1).values - j
    return D


def align(A, la, B, lb):
    """f1_protocol.align of every row pair. Returns at_a (P x n: the b index paired with each a, -1 for a gap), at_b (P x m: the a
    index, -1 for a gap), gap_b (P x m: for an unpaired b, the number of a before it in the alignment), mismatched pairs and gaps
    (P each). Padding cells hold -9."""
    P, n = A.shape; m = B.shape[1]
    D = _tables(A, B)
    rows = torch.arange(P, device=DEV)
    i, j = la.clone(), lb.clone()
    at_a = torch.full((P, max(n, 1)), -9, dtype=torch.long, device=DEV)
    at_b = torch.full((P, max(m, 1)), -9, dtype=torch.long, device=DEV)
    gap_b = torch.full((P, max(m, 1)), -9, dtype=torch.long, device=DEV)
    mism = torch.zeros(P, dtype=torch.long, device=DEV); gaps = torch.zeros(P, dtype=torch.long, device=DEV)
    Ap = torch.cat([A, torch.full((P, 1), -2, dtype=A.dtype, device=DEV)], 1); Bp = torch.cat([B, torch.full((P, 1), -1, dtype=B.dtype, device=DEV)], 1)
    for _ in range(int((la + lb).max())):
        act = (i > 0) | (j > 0)
        im, jm = (i - 1).clamp(min=0), (j - 1).clamp(min=0)
        cur = D[rows, i, j]
        a, b = Ap[rows, im], Bp[rows, jm]
        diag = act & (i > 0) & (j > 0) & (D[rows, im, jm] + torch.where(a == b, 1, -1) == cur)
        up = act & ~diag & (i > 0) & (D[rows, im, j] - 1 == cur)
        left = act & ~diag & ~up
        at_a[rows, im] = torch.where(diag, jm, torch.where(up, -1, at_a[rows, im]))
        at_b[rows, jm] = torch.where(diag, im, torch.where(left, -1, at_b[rows, jm]))
        gap_b[rows, jm] = torch.where(left, i, gap_b[rows, jm])
        mism += diag & (a != b); gaps += up | left
        i, j = i - (diag | up).long(), j - (diag | left).long()
    assert not bool(((i > 0) | (j > 0)).any()), "a traceback did not reach the start"
    return at_a, at_b, gap_b, mism, gaps


class Ids(dict):
    def __missing__(self, x):
        self[x] = len(self)
        return self[x]


def _pad(seqs, fill):
    m = max([len(s) for s in seqs] + [1])
    out = np.full((len(seqs), m), fill, dtype=np.int64)
    for k, s in enumerate(seqs):
        out[k, :len(s)] = s
    return torch.from_numpy(out).to(DEV), torch.tensor([len(s) for s in seqs], device=DEV)


def _block(jobs, ids):
    """judged vectors (P x WIDTH) of a block of (events, hypothesis) jobs."""
    ev = [[(-1 if c is None else ids[c], -1 if p is None else ids[p]) for c, p in e] for e, _ in jobs]
    R, lr = _pad([[c for c, _ in e if c >= 0] for e in ev], -2)
    H, lh = _pad([[p for _, p in e if p >= 0] for e in ev], -2)
    Y, ly = _pad([[ids[x] for x in h] for _, h in jobs], -1)
    rA, rB, rG, _, _ = align(R, lr, Y, ly)  # canonical phones and output
    hA, hB, _, hM, hG = align(H, lh, Y, ly)  # heard phones and output
    # The events, padded: canonical id, heard id, index among heard phones, index among canonical phones, canonical phones before.
    E = []
    for e in ev:
        k = i = 0; rows = []
        for c, p in e:
            rows.append((c, p, k if p >= 0 else 0, i if c >= 0 else 0, i)); k += p >= 0; i += c >= 0
        E.append(rows)
    L = max([len(e) for e in E] + [1])
    T = np.full((len(E), L, 5), -1, dtype=np.int64); T[:, :, 2:] = 0
    for f, rows in enumerate(E):
        if rows:
            T[f, :len(rows)] = rows
    T = torch.from_numpy(T).to(DEV); C, Pp, K, I, G = T.unbind(-1)
    Yp = torch.cat([Y, torch.full((len(jobs), 1), -1, dtype=Y.dtype, device=DEV)], 1)
    said = lambda j: torch.gather(Yp, 1, torch.where(j >= 0, j, Yp.shape[1] - 1))  # -1 where no output phone
    jh, jr = torch.gather(hA, 1, K.clamp(max=hA.shape[1] - 1)), torch.gather(rA, 1, I.clamp(max=rA.shape[1] - 1))
    hasc, hasp = C >= 0, Pp >= 0
    corr, sub, ins, dele = hasc & hasp & (C == Pp), hasc & hasp & (C != Pp), ~hasc & hasp, hasc & ~hasp
    same = hasp & (jh >= 0) & (said(jh) == Pp)
    ok = hasc & (jr >= 0) & (said(jr) == C)
    trc = same | (jh < 0) | (said(jh) != C)
    n = lambda x: x.long().sum(1)
    uTA, uFR = n(corr & same), n(corr & ~same)
    uTR = n(sub & trc) + n(ins & (jh >= 0)) + n(dele & ~ok)
    uFA = n(sub & ~trc) + n(ins & (jh < 0)) + n(dele & ok)
    uCD = n(sub & same) + n(ins & same) + n(dele & (jr < 0))
    wTA, wFR, wFA, wTR = n(corr & ok), n(corr & ~ok), n((sub | dele) & ok), n((sub | dele) & ~ok)
    sCDp = n(sub & (jr >= 0) & (said(jr) == Pp)) + n(dele & (jr < 0))
    # Between places: the output's unpaired phones and the learner's insertions, per gap (and per phone, for the diagnosis).
    gaps, V = rA.shape[1] + 1, len(ids) + 1
    lone = rB == -1
    added = torch.zeros((len(jobs), gaps), dtype=torch.long, device=DEV).scatter_add_(1, rG.clamp(min=0), lone.long())
    extra = torch.zeros((len(jobs), gaps), dtype=torch.long, device=DEV).scatter_add_(1, G.clamp(min=0), ins.long())
    ya = torch.zeros((len(jobs), gaps * V), dtype=torch.int32, device=DEV).scatter_add_(1, rG.clamp(min=0) * V + Y.clamp(min=0)[:, :rG.shape[1]], lone.int())
    ye = torch.zeros((len(jobs), gaps * V), dtype=torch.int32, device=DEV).scatter_add_(1, G.clamp(min=0) * V + Pp.clamp(min=0), ins.int())
    gTR, gFR, gFA = torch.minimum(added, extra).sum(1), (added - extra).clamp(min=0).sum(1), (extra - added).clamp(min=0).sum(1)
    gCD = torch.minimum(ya, ye).long().sum(1)
    sTR, sFR, sFA, sCD = wTR + gTR, wFR + gFR, wFA + gFA, sCDp + gCD
    addH = n(hB == -1)
    cols = [uTR, uFR, uFA, uTR, uFR + addH, uFA, sTR, sFR, sFA, wTR, wFR, wFA, uCD, uFR, uFA + uTR - uCD,
            uCD, uTR, uTA, hM + hG, lh, sCD, sFR, sFA + sTR - sCD]
    return torch.stack(cols, 1).double()


def judged(jobs, ids=None, cells=6e7, most=4096):
    """judged vectors (len(jobs) x WIDTH, float64, on the GPU) of (events, hypothesis) jobs, in blocks of similar length."""
    ids = Ids() if ids is None else ids
    size = [(len(e) + 1) * (len(h) + 1) for e, h in jobs]
    order = sorted(range(len(jobs)), key=lambda k: size[k])
    out = torch.zeros((len(jobs), WIDTH), dtype=torch.float64, device=DEV)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and stop - start < most and (stop - start + 1) * size[order[stop]] <= cells:
            stop += 1
        idx = order[start:stop]
        out[torch.tensor(idx, device=DEV)] = _block([jobs[k] for k in idx], ids)
        start = stop
    return out


def _f1(tr, fr, fa):
    one = torch.ones_like(tr)
    p, r = tr / torch.maximum(one, tr + fr), tr / torch.maximum(one, tr + fa)
    return 2 * p * r / torch.clamp(p + r, min=1e-9), p, r


def measures(c):
    """{measure: tensor} from summed judged vectors c (... x WIDTH)."""
    res = {}
    for k, rule in enumerate(RULES):
        a = 3 * k if k < 5 else 20
        res[f"{rule} F1"], res[f"{rule} precision"], res[f"{rule} recall"] = _f1(c[..., a], c[..., a + 1], c[..., a + 2])
    one = torch.ones_like(c[..., 0])
    res["diagnosis error rate"] = 1 - c[..., 15] / torch.maximum(one, c[..., 16])
    res["false rejection rate"] = c[..., 1] / torch.maximum(one, c[..., 1] + c[..., 17])
    res["phone error rate"] = c[..., 18] / c[..., 19]
    return res


def weights(files, draws=1000, seed=0):
    """f1_public.py's joint resamplings (draws x files, float64 on the GPU): the same numpy integers, counted on the GPU."""
    sp, se = (np.unique([f.split("_", 1)[i] for f in files], return_inverse=True) for i in (0, 1))
    rng = np.random.default_rng(seed); a, b = [], []
    for _ in range(draws):  # the order f1_public.py draws them in: speakers, then sentences
        a.append(rng.integers(len(sp[0]), size=len(sp[0]))); b.append(rng.integers(len(se[0]), size=len(se[0])))
    count = lambda x, k: torch.zeros((draws, k), dtype=torch.float64, device=DEV).scatter_add_(1, torch.as_tensor(np.array(x), device=DEV), torch.ones((draws, len(x[0])), dtype=torch.float64, device=DEV))
    s_idx, e_idx = torch.as_tensor(sp[1], device=DEV), torch.as_tensor(se[1], device=DEV)
    return count(a, len(sp[0]))[:, s_idx] * count(b, len(se[0]))[:, e_idx]


def interval(point, draws):
    """[point, 2.5 %, 97.5 %] (numpy's linear percentiles), rounded to six decimals."""
    q = torch.quantile(draws, torch.tensor([0.025, 0.975], dtype=draws.dtype, device=DEV))
    return [round(float(point), 6), round(float(q[0]), 6), round(float(q[1]), 6)]
