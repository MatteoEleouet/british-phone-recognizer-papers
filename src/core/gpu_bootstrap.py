"""The phone-stratified AUC of saa_common.Strata for every bootstrap draw at once, on the GPU.

Strata.auc(w) loops over draws on the CPU; here the draws are one batched tensor: the sounds are put once in Strata's order (per
phone, by score, stable sort), and for a block of draws the weighted Mann-Whitney sums of every phone come from one cumulative sum
along that order, shifted back at each phone's start. Same strata, same order, same formula as Strata, in float64: a draw's AUC
equals Strata's to rounding.

A draw's weight of a sound is a product of factors, each a count per resampled unit (speakers, words, prompts) taken at the
sound's unit: factors = [(counts, draws x units), (unit of each sound)] (core_eval.py's and second_opinion.py's draws).

Usage: from gpu_bootstrap import StrataGPU; StrataGPU(score, err, phone).auc(factors) -> numpy array, one AUC per draw.
align_many(a, bs): saa_common.align(a, b) for many b at once (the « written » analyses align every learner's reading).
two_stage_weights(cluster): the weights of a bootstrap over clusters, then items within each (voices, then changes).
"""
import numpy as np
import torch


class StrataGPU:
    def __init__(self, score, err, phone, device="cuda"):
        order, stratum = [], []
        for p in np.unique(phone):
            i = np.where((phone == p) & ~np.isnan(score))[0]
            if err[i].any() and (~err[i]).any():
                order.append(i[np.argsort(score[i], kind="stable")]); stratum.append(np.full(len(i), len(stratum)))
        self.device, self.strata = device, len(order)
        order = np.concatenate(order)
        self.order = torch.as_tensor(order, device=device)
        self.stratum = torch.as_tensor(np.concatenate(stratum), device=device)
        self.err = torch.as_tensor(err[order], dtype=torch.float64, device=device)

    def auc(self, factors, block=200):
        """One AUC per draw; factors: [(counts: draws x units, unit of each sound)], their product weighs each sound."""
        counts = [torch.as_tensor(np.asarray(c), dtype=torch.float64, device=self.device) for c, _ in factors]
        units = [torch.as_tensor(np.asarray(u), device=self.device)[self.order] for _, u in factors]
        result = []
        for start in range(0, counts[0].shape[0], block):
            x = torch.ones((min(block, counts[0].shape[0] - start), len(self.order)), dtype=torch.float64, device=self.device)
            for c, u in zip(counts, units):
                x *= c[start:start + block][:, u]
            neg = x * (1 - self.err); pos = x * self.err
            zero = torch.zeros((x.shape[0], self.strata), dtype=torch.float64, device=self.device)
            negs, poss = zero.index_add(1, self.stratum, neg), zero.index_add(1, self.stratum, pos)
            before = torch.cumsum(negs, 1) - negs  # the negative weight of the strata placed before each one
            below = torch.cumsum(neg, 1) - before[:, self.stratum] - neg / 2
            num, den = (pos * below).sum(1), (poss * negs).sum(1)
            result.append(torch.where(den > 0, num / den, torch.full_like(num, float("nan"))))
        return torch.cat(result).cpu().numpy()


def grid_factors(speaker_counts, word_counts, unit_word):
    """StrataGPU factors for a raveled speakers x units array whose sounds are weighed by their speaker's count times their word's
    (core_eval.py's Archive draws): speaker_counts draws x speakers, word_counts draws x words, unit_word the word of each unit, -1
    for a unit in no resampled word (weight 0)."""
    S, unit_word, word_counts = np.shape(speaker_counts)[1], np.asarray(unit_word), np.asarray(word_counts, dtype=float)
    words = word_counts.shape[1]
    wc = np.concatenate([word_counts, np.zeros((len(word_counts), 1))], 1)  # column `words`: weight 0
    return [(speaker_counts, np.repeat(np.arange(S), len(unit_word))), (wc, np.tile(np.where(unit_word >= 0, unit_word, words), S))]


def two_stage_weights(cluster, draws=2000, seed=0, device="cuda"):
    """The weight of every item in each draw of a two-stage bootstrap (clusters with replacement, then, for each pick of a cluster,
    its items with replacement; synth_degraded.py's draws), as a (draws + 1) x items float64 tensor whose row 0 is all ones (the
    estimate). A cluster picked c times contributes c x n uniform draws among its n items, which is the same distribution."""
    _, idx = np.unique(np.asarray(cluster), return_inverse=True)
    K, N = idx.max() + 1, len(idx)
    g = torch.Generator(device=device).manual_seed(seed)
    picks = torch.randint(0, K, (draws, K), generator=g, device=device)
    times = torch.zeros((draws, K), dtype=torch.long, device=device).scatter_add_(1, picks, torch.ones_like(picks))
    W = torch.zeros((draws, N), dtype=torch.float64, device=device)
    for k in range(K):
        items = torch.as_tensor(np.flatnonzero(idx == k), device=device)
        n, most = len(items), int(times[:, k].max())
        if most == 0:
            continue
        r = torch.randint(0, n, (draws, most * n), generator=g, device=device)
        keep = (torch.arange(most * n, device=device)[None] < times[:, k:k + 1] * n).double()
        W[:, items] += torch.zeros((draws, n), dtype=torch.float64, device=device).scatter_add_(1, r, keep)
    return torch.cat([torch.ones((1, N), dtype=torch.float64, device=device), W])


def align_many(a, bs, device="cuda"):
    """saa_common.align(a, b) for every b of bs: the Levenshtein tables on the GPU, one row for every b at once (the left neighbour
    unrolled: d[i, j] = min over k <= j of t[k] + j - k, t the cell reached from above or the diagonal, t[0] = i), then the walk
    back of align, which reads only the table, on the CPU. Same tables, so the same alignments."""
    names = {}
    ids = lambda s: [names.setdefault(x, len(names)) for x in s]
    n, m = len(a), max(len(b) for b in bs)
    A = torch.tensor(ids(a), device=device)
    B = torch.full((len(bs), m), -1, device=device)  # -1 matches nothing; columns past a b's end never reach its own cells
    for k, b in enumerate(bs):
        B[k, :len(b)] = torch.tensor(ids(b), device=device, dtype=B.dtype)
    j = torch.arange(m + 1, device=device, dtype=torch.int32)
    D = torch.empty((len(bs), n + 1, m + 1), dtype=torch.int32, device=device)
    D[:, 0] = j
    for i in range(1, n + 1):
        t = torch.minimum(D[:, i - 1, 1:] + 1, D[:, i - 1, :-1] + (B != A[i - 1]).int())
        t = torch.cat([torch.full((len(bs), 1), i, dtype=torch.int32, device=device), t], 1)
        D[:, i] = torch.cummin(t - j, 1).values + j
    D = D.cpu().numpy()
    result = []
    for k, b in enumerate(bs):
        d, at, i, jj = D[k], [None] * n, n, len(b)
        while i > 0 and jj > 0:
            if d[i, jj] == d[i - 1, jj - 1] + (a[i - 1] != b[jj - 1]):
                at[i - 1] = jj - 1; i -= 1; jj -= 1
            elif d[i, jj] == d[i - 1, jj] + 1:
                i -= 1
            else:
                jj -= 1
        result.append(at)
    return result


class TiedStrata:
    """The Mann-Whitney pieces of saa_common.auc (ties count half, NaN scores left out) within each stratum, for many weightings
    at once (factors as StrataGPU's): per draw and stratum, the weight of the pairs an error wins (mw: an error above a correct
    item, half for a tie), the weight of the scored errors and correct items (pos, neg) and of all of them, scored or not
    (pos_all, neg_all; auc_family counts those). The items are sorted once on the GPU by stratum, then score; a tie group (same
    stratum, same score) takes half its correct weight. With integer weights every sum is exact in float64, so a ratio equals the
    CPU's rank-based one to rounding. Used by auc_family_many (saa_common.auc_family), stratified_many (saa_common.phone_stratified)
    and auc_many (saa_common.auc)."""

    def __init__(self, score, err, stratum, device="cuda"):
        self.device = device
        _, code = np.unique(np.asarray(stratum), return_inverse=True)  # stratum labels to integers (no arithmetic)
        code = code.reshape(-1)
        self.strata = int(code.max()) + 1 if len(code) else 0
        s = torch.as_tensor(np.asarray(score, dtype=np.float64).reshape(-1), device=device)
        self.code = torch.as_tensor(code, device=device)
        self.err = torch.as_tensor(np.asarray(err, dtype=bool).reshape(-1), device=device).double()
        idx = torch.nonzero(~torch.isnan(s))[:, 0]
        idx = idx[torch.sort(s[idx], stable=True).indices]
        idx = idx[torch.sort(self.code[idx], stable=True).indices]
        self.order = idx
        sv, cv = s[idx], self.code[idx]
        new = torch.ones(len(idx), dtype=torch.bool, device=device)
        new[1:] = (sv[1:] != sv[:-1]) | (cv[1:] != cv[:-1])
        self.group = torch.cumsum(new.long(), 0) - 1  # tie group of each scored item, in sorted order
        self.groups = int(self.group[-1]) + 1 if len(idx) else 0
        group_stratum = cv[new]
        first = torch.searchsorted(group_stratum, torch.arange(max(self.strata, 1), device=device))
        self.start = first.clamp(max=max(self.groups - 1, 0))[group_stratum]  # first group of each group's stratum

    def parts(self, factors, block=200):
        """dict of draws x strata float64 tensors (cuda): mw, pos, neg, pos_all, neg_all. factors: [(counts: draws x units, unit of
        each item)]; None = one draw, every weight 1."""
        if factors is None:
            factors = [(np.ones((1, 1)), np.zeros(len(self.code), dtype=np.int64))]
        counts = [torch.as_tensor(np.asarray(c, dtype=np.float64), device=self.device) for c, _ in factors]
        units = [torch.as_tensor(np.asarray(u, dtype=np.int64).reshape(-1), device=self.device) for _, u in factors]
        D, K = counts[0].shape[0], self.strata
        out = {k: [] for k in ("mw", "pos", "neg", "pos_all", "neg_all")}
        code_o, err_o = self.code[self.order], self.err[self.order]
        for a in range(0, D, block):
            x = torch.ones((min(block, D - a), len(self.code)), dtype=torch.float64, device=self.device)
            for c, u in zip(counts, units):
                x *= c[a:a + block][:, u]
            zero = lambda n: torch.zeros((x.shape[0], n), dtype=torch.float64, device=self.device)
            out["pos_all"].append(zero(K).index_add(1, self.code, x * self.err))
            out["neg_all"].append(zero(K).index_add(1, self.code, x * (1 - self.err)))
            xs = x[:, self.order]
            pos, neg = xs * err_o, xs * (1 - err_o)
            out["pos"].append(zero(K).index_add(1, code_o, pos))
            out["neg"].append(zero(K).index_add(1, code_o, neg))
            if self.groups:
                neg_g = zero(self.groups).index_add(1, self.group, neg)
                before = torch.cumsum(neg_g, 1) - neg_g  # correct weight of the groups placed before, in any stratum
                below = before - before[:, self.start] + neg_g / 2  # within the group's stratum, ties half
                out["mw"].append(zero(K).index_add(1, code_o, pos * below[:, self.group]))
            else:
                out["mw"].append(zero(K))
        return {k: torch.cat(v) for k, v in out.items()}


def _ratio(num, den):
    return torch.where(den > 0, num / torch.where(den > 0, den, 1.0), torch.full_like(num, float("nan")))


def auc_many(score, err, factors=None):
    """saa_common.auc(score[err], score[~err]) under every draw of factors (None: once, unweighted): a numpy array (draws)."""
    p = TiedStrata(score, err, np.zeros(len(np.asarray(score)), dtype=np.int64)).parts(factors)
    return _ratio(p["mw"][:, 0], p["pos"][:, 0] * p["neg"][:, 0]).cpu().numpy()


def stratified_many(score, err, stratum, factors=None):
    """saa_common.phone_stratified (NaN scores left out first, each stratum weighted by its scored error/correct pairs) under every
    draw: a numpy array (draws)."""
    p = TiedStrata(score, err, stratum).parts(factors)
    pairs = p["pos"] * p["neg"]
    use = pairs > 0
    return _ratio(torch.where(use, p["mw"], 0.0).sum(1), torch.where(use, pairs, 0.0).sum(1)).cpu().numpy()


def auc_family_many(score, err, phone, speaker, counts):
    """saa_common.auc_family over the speakers of every draw: the items of all speakers (score, err, phone, speaker index into the
    columns of counts), counts draws x speakers (how many times a draw picks each speaker: saa_common.bootstrap_picks' resamples
    as counts). A speaker picked c times weighs c, the same as auc_family over the picked list. dict of numpy arrays (draws):
    pooled, per_speaker (the mean of the picked speakers' own AUCs, those with an error and a correct item), phone_stratified
    (each phone's AUC over its scored items, weighted by all its error/correct pairs, scored or not, as auc_family)."""
    counts = np.asarray(counts, dtype=np.float64)
    speaker = np.asarray(speaker, dtype=np.int64)
    factors = [(counts, speaker)]
    p = TiedStrata(score, err, np.zeros(len(speaker), dtype=np.int64)).parts(factors)
    pooled = _ratio(p["mw"][:, 0], p["pos"][:, 0] * p["neg"][:, 0])
    own = TiedStrata(score, err, speaker)  # strata = the speakers present, in sorted order of their index
    o = own.parts(None)
    present = np.unique(speaker)
    a = _ratio(o["mw"][0], o["pos"][0] * o["neg"][0])
    eligible = (o["pos_all"][0] > 0) & (o["neg_all"][0] > 0)
    w = torch.as_tensor(counts[:, present], device=a.device) * eligible.double()
    picked_nan = ((w > 0) & torch.isnan(a)).any(1)
    per = _ratio((w * torch.where(torch.isnan(a), 0.0, a)).sum(1), w.sum(1))
    per = torch.where(picked_nan, torch.full_like(per, float("nan")), per)
    q = TiedStrata(score, err, phone).parts(factors)
    use = (q["pos_all"] > 0) & (q["neg_all"] > 0)
    auc_p = _ratio(q["mw"], q["pos"] * q["neg"])
    weight = q["pos_all"] * q["neg_all"]
    strat = _ratio(torch.where(use, auc_p * weight, 0.0).sum(1), torch.where(use, weight, 0.0).sum(1))
    return {"pooled": pooled.cpu().numpy(), "per_speaker": per.cpu().numpy(), "phone_stratified": strat.cpu().numpy()}


def pick_counts(picks, ids):
    """saa_common.bootstrap_picks' resamples (lists of ids) as counts, draws x len(ids)."""
    at = {s: k for k, s in enumerate(ids)}
    return np.array([np.bincount([at[s] for s in p], minlength=len(ids)) for p in picks], dtype=np.float64)


def stratum_weighted_auc(score, err, phone, factors, phone_counts, block=200, device="cuda"):
    """StrataGPU's AUC where each stratum's pairs are also weighed once by a count per draw: phone_counts (draws x phones, column p
    the count of phone p; phones are integers 0..P-1) multiplies a stratum's numerator and denominator, so that a stratum drawn k
    times counts as k copies of it (latent_errors.py's sounds; the count put in each item's weight would count its pairs k squared
    times). factors as StrataGPU.auc's (the items' weights). score, err, phone: numpy arrays or tensors (items). Strata's order
    (per phone, by score, a stable sort: ties by item index) and sums, all on the GPU, float64; a CUDA tensor, one AUC per draw."""
    t = lambda a, dtype: (a if torch.is_tensor(a) else torch.as_tensor(np.asarray(a))).to(device, dtype).reshape(-1)
    score, err, phone = t(score, torch.float64), t(err, torch.bool), t(phone, torch.long)
    idx = torch.nonzero(~torch.isnan(score))[:, 0]
    P = int(phone.max()) + 1
    has = lambda e: torch.zeros(P, dtype=torch.long, device=device).index_add(0, phone[idx], e[idx].long()) > 0
    usable = has(err) & has(~err)  # Strata keeps a phone only with an error and a correct scored item
    idx = idx[usable[phone[idx]]]
    idx = idx[torch.sort(score[idx], stable=True).indices]
    order = idx[torch.sort(phone[idx], stable=True).indices]  # by phone, then score, then index
    kept = torch.nonzero(usable)[:, 0]
    stratum = torch.searchsorted(kept, phone[order])
    e = err[order].double()
    counts = [(c if torch.is_tensor(c) else torch.as_tensor(np.asarray(c))).to(device, torch.float64) for c, _ in factors]
    units = [t(u, torch.long)[order] for _, u in factors]
    phone_counts = torch.as_tensor(phone_counts, device=device).double()
    result = []
    for start in range(0, counts[0].shape[0], block):
        x = torch.ones((min(block, counts[0].shape[0] - start), len(order)), dtype=torch.float64, device=device)
        for c, u in zip(counts, units):
            x *= c[start:start + block][:, u]
        neg, pos = x * (1 - e), x * e
        zero = torch.zeros((x.shape[0], len(kept)), dtype=torch.float64, device=device)
        negs, poss = zero.index_add(1, stratum, neg), zero.index_add(1, stratum, pos)
        before = torch.cumsum(negs, 1) - negs
        below = torch.cumsum(neg, 1) - before[:, stratum] - neg / 2
        sw = phone_counts[start:start + block][:, kept]
        num, den = (sw * zero.index_add(1, stratum, pos * below)).sum(1), (sw * poss * negs).sum(1)
        result.append(torch.where(den > 0, num / den, torch.full_like(num, float("nan"))))
    return torch.cat(result)


def blocking_sync(device=0):
    """Makes the CPU sleep, instead of spinning on a core, while it waits for the GPU (a .tolist(), .item() or synchronize):
    sets CU_CTX_SCHED_BLOCKING_SYNC on the device's primary context, which torch then uses. Call it before anything touches
    CUDA; afterwards (context already active) it changes nothing. Returns the driver's status (0: set; -1: no CUDA driver)."""
    import ctypes
    try:
        cu = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return -1
    dev = ctypes.c_int()
    if cu.cuInit(0) or cu.cuDeviceGet(ctypes.byref(dev), device):
        return -1
    return cu.cuDevicePrimaryCtxSetFlags_v2(dev, 4)  # 4: CU_CTX_SCHED_BLOCKING_SYNC
