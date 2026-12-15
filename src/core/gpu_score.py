"""The paper's error score of a unit (saa_common.unit_gop's « lpr » on merged posteriors, paper/scoring_checks.score's two
ratios) on the GPU, for many utterances at once, and the log-linear pool of two recognizers' posteriors (METHODOLOGY.md §4.60).

Per utterance: log posteriors (log_softmax of the raw logits, float64), summed over the tokens of each broad phone
(saa_common.merged's groups), CTC forced alignment of the expected reading (saa_common.viterbi: the same recursion, the same
first-maximum tie-breaking, the same end state), then per token the mean over its frames of log p(token) minus the best other
symbol (blank included, and without blank), per unit the mean over its tokens that got frames, negated: higher = more likely an
error; NaN without frames. Equal to the CPU scores to rounding (checked by distill_identity.py against the cached ones).

score(align, scored=None): the alignment comes from `align` (a list of T x J merged log posteriors, one per utterance); each
entry of `scored` (default [align]) is a list of the same shapes, scored on those frames. A pair as the papers read it is the
mean of score([a])[0] and score([b])[0], each recognizer on its own alignment.
"""
import json

import numpy as np
import torch

import logits_store
from saa_common import broad, merged, spell

DEV = "cuda"


def raw_logits(path):
    """A recording's logits.py outputs (uint32 T, uint32 V, float32 T x V) as a float32 array: logits_store's, from its pack
    when there is one, else from its own file."""
    return logits_store.raw_logits(path)


class Merger:
    """saa_common.merged on the GPU: log posteriors summed over the tokens of each broad phone; .names as merged's."""

    def __init__(self, vocab, blank, key):
        merged(np.zeros((1, max(vocab.values()) + 1)), vocab, blank, key)
        from saa_common import _MERGED
        groups, self.names = _MERGED[key]
        width = max(len(g) for g in groups)
        # -1 marks the padding of short groups: at each call it becomes the column of -inf appended after the recognizer's last
        # output. (It was max(vocab ids) + 1, which is a real output when the vocabulary lists fewer symbols than the model
        # writes, as the TIMIT recognizers' and heads' vocabularies do: that output was then summed into every short group.)
        self.index = torch.tensor([g + [-1] * (width - len(g)) for g in groups], device=DEV)

    def __call__(self, lp):
        """lp: T x V log posteriors (float64) -> T x J merged."""
        padded = torch.cat([lp, torch.full_like(lp[:, :1], -torch.inf)], 1)
        return torch.logsumexp(padded[:, torch.where(self.index < 0, lp.shape[1], self.index)], -1)


def log_post(logits):
    return torch.as_tensor(np.asarray(logits), device=DEV).double().log_softmax(-1)


def pool(a, b):
    """The log-linear pool (normalised geometric mean, equal weights) of two log posteriors of the same shape."""
    return ((a + b) / 2).log_softmax(-1)


def tokens_of(reading, names, spell_unit=None):
    toks = [spell(broad(u), names) if spell_unit is None else spell_unit(u, names) for u in reading]
    return toks, [t for ts in toks for t in ts], [k for k, ts in enumerate(toks) for _ in ts]


def _margins(lp, tok):
    """lp[t, tok] - max over other symbols, with blank (column 0) among them and without, for frames t and their tokens tok."""
    x = lp.gather(1, tok[:, None])[:, 0]
    top, arg = lp.topk(2, 1)
    other = torch.where(arg[:, 0] == tok, top[:, 1], top[:, 0])
    nb_top, nb_arg = lp[:, 1:].topk(2, 1)
    nb_other = torch.where(nb_arg[:, 0] + 1 == tok, nb_top[:, 1], nb_top[:, 0])
    return torch.stack([x - other, x - nb_other], 1)


@torch.no_grad()
def score(align, readings, names, scored=None, block=48, spell_unit=None):
    """Per utterance a units x 2 array (with blank, without blank) for each entry of `scored`: a list over entries of lists over
    utterances. `align`: merged log posteriors (cuda, float64), one per utterance; `readings`: the expected units."""
    scored = [align] if scored is None else scored
    result = [[None] * len(align) for _ in scored]
    for start in range(0, len(align), block):
        idx = list(range(start, min(start + block, len(align))))
        spelled = [tokens_of(readings[i], names, spell_unit) for i in idx]
        B, T = len(idx), max(align[i].shape[0] for i in idx)
        S = max(2 * len(flat) + 1 for _, flat, _ in spelled)
        J = align[idx[0]].shape[1]
        ext = torch.zeros((B, S), dtype=torch.long, device=DEV)
        ext_n = torch.zeros(B, dtype=torch.long, device=DEV)
        lens = torch.tensor([align[i].shape[0] for i in idx], device=DEV)
        lp = torch.full((B, T, J + 1), -torch.inf, dtype=torch.float64, device=DEV)  # column J: -inf, for padded states
        for b, i in enumerate(idx):
            flat = spelled[b][1]
            e = [0]
            for t in flat:
                e += [t, 0]
            ext[b] = J; ext[b, :len(e)] = torch.tensor(e, device=DEV); ext_n[b] = len(e)
            lp[b, :align[i].shape[0], :J] = align[i]
        emit = lp.gather(2, ext[:, None, :].expand(B, T, S))  # B x T x S
        prev2 = torch.cat([torch.full((B, 2), -1, device=DEV, dtype=torch.long), ext[:, :-2]], 1)
        can_skip = (torch.arange(S, device=DEV)[None] >= 2) & (ext != 0) & (ext != J) & (ext != prev2)
        dp = torch.full((B, S), -torch.inf, dtype=torch.float64, device=DEV)
        dp[:, 0] = emit[:, 0, 0]; dp[:, 1] = emit[:, 0, 1]
        end = dp.clone()
        bp = torch.zeros((T, B, S), dtype=torch.int8, device=DEV)
        ninf = torch.full((B, 1), -torch.inf, dtype=torch.float64, device=DEV)
        for t in range(1, T):
            step = torch.cat([ninf, dp[:, :-1]], 1)
            skip = torch.where(can_skip, torch.cat([ninf, ninf, dp[:, :-2]], 1), -torch.inf)
            best = torch.stack([dp, step, skip])
            arg = best.argmax(0)  # the first maximum, as numpy's argmax
            dp = best.gather(0, arg[None])[0] + emit[:, t]
            bp[t] = arg.to(torch.int8)
            end = torch.where((lens - 1 == t)[:, None], dp, end)
        rows = torch.arange(B, device=DEV)
        last, before = end[rows, ext_n - 1], end[rows, ext_n - 2]
        s = torch.where(last >= before, ext_n - 1, ext_n - 2)
        n_tok = S // 2
        sums = [torch.zeros((B, n_tok, 2), dtype=torch.float64, device=DEV) for _ in scored]
        frames = torch.zeros((B, n_tok), dtype=torch.float64, device=DEV)
        lps = [torch.full((B, T, J), -torch.inf, dtype=torch.float64, device=DEV) for _ in scored]
        for k, entry in enumerate(scored):
            for b, i in enumerate(idx):
                assert entry[i].shape == align[i].shape, (entry[i].shape, align[i].shape)
                lps[k][b, :entry[i].shape[0]] = entry[i]
        for t in range(T - 1, -1, -1):
            active = t <= lens - 1
            on = active & (s % 2 == 1)
            if on.any():
                b = rows[on]; k_tok = s[on] // 2; tok = ext[b, s[on]]
                frames.index_put_((b, k_tok), torch.ones_like(k_tok, dtype=torch.float64), accumulate=True)
                for k in range(len(scored)):
                    sums[k].index_put_((b, k_tok), _margins(lps[k][b, t], tok), accumulate=True)
            s = torch.where(active, s - bp[t, rows, s].long(), s)
        frames_c = frames.cpu().numpy()
        for k in range(len(scored)):
            tok_mean = (sums[k] / frames[..., None].clamp(min=1)).cpu().numpy()
            for b, i in enumerate(idx):
                toks, flat, owner = spelled[b]
                a, n = np.zeros((len(toks), 2)), np.zeros(len(toks))
                for j, o in enumerate(owner):
                    if frames_c[b, j] > 0:
                        a[o] += tok_mean[b, j]; n[o] += 1
                with np.errstate(invalid="ignore", divide="ignore"):
                    result[k][i] = -np.where(n[:, None] > 0, a / n[:, None], np.nan)
    return result


@torch.no_grad()
def edit_distances(hyps, refs):
    """Levenshtein distance of every pair (hyps[k], refs[k]) of integer sequences, on the GPU, one row of every pair's table at a
    time (gpu_bootstrap.align_many's recursion: the left neighbour unrolled by a running minimum)."""
    K = len(hyps)
    n, m = max(1, max(len(h) for h in hyps)), max(1, max(len(r) for r in refs))
    A = torch.full((K, n), -1, dtype=torch.long, device=DEV)
    B = torch.full((K, m), -2, dtype=torch.long, device=DEV)  # padding never matches
    for k, (h, r) in enumerate(zip(hyps, refs)):
        if len(h):
            A[k, :len(h)] = torch.as_tensor(np.asarray(h, dtype=np.int64), device=DEV)
        if len(r):
            B[k, :len(r)] = torch.as_tensor(np.asarray(r, dtype=np.int64), device=DEV)
    la = torch.tensor([len(h) for h in hyps], device=DEV)
    lb = torch.tensor([len(r) for r in refs], device=DEV)
    j = torch.arange(m + 1, device=DEV)
    row = j[None].expand(K, -1).clone()  # D[0, j] = j
    result = torch.where(la == 0, lb, torch.zeros_like(lb))
    for i in range(1, n + 1):
        t = torch.minimum(row[:, 1:] + 1, row[:, :-1] + (B != A[:, i - 1:i]).long())
        t = torch.cat([torch.full((K, 1), i, dtype=torch.long, device=DEV), t], 1)
        row = torch.cummin(t - j, 1).values + j
        result = torch.where(la == i, row.gather(1, lb[:, None])[:, 0], result)
    return result.cpu().numpy()


def vocab_and_merger(data, out, run, key=None):
    from saa_common import recognizer_vocab
    vocab, blank = recognizer_vocab(data, out, run)
    return vocab, blank, Merger(vocab, blank, key or (run, len(vocab)))


def error_scores(data, out, run, items, block=48):
    """-saa_common.unit_scores(data, out, run, corpus, uid, reading)["lpr"] for every (corpus, uid, reading) of `items`, on the GPU: a
    list of arrays (one score per unit, higher = more likely an error, NaN without frames), None for a recording without outputs. A
    run « a+b » is the mean of its recognizers' scores (None when one is missing). Merged posteriors only (no UNMERGED, no mixgop)."""
    import os
    assert not os.environ.get("UNMERGED") and not run.startswith(("mixgop-", "mixll-")), "error_scores: merged CTC scores only"
    if "+" in run:
        parts = [error_scores(data, out, r, items, block) for r in run.split("+")]
        return [None if any(p[i] is None for p in parts) else np.mean([p[i] for p in parts], axis=0) for i in range(len(items))]
    files = [out / "logits" / run / corpus / f"{uid}.bin" for corpus, uid, _ in items]
    have = [i for i, f in enumerate(files) if logits_store.has_logits(f)]
    result = [None] * len(items)
    if not have:
        return result
    _, _, merge = vocab_and_merger(data, out, run)
    for start in range(0, len(have), block):
        idx = have[start:start + block]
        lps = [merge(log_post(raw_logits(files[i]))) for i in idx]
        for i, s in zip(idx, score(lps, [items[i][2] for i in idx], merge.names, block=block)[0]):
            result[i] = s[:, 0]
    return result


@torch.no_grad()
def frame_tokens(align, flats, block=48):
    """The CTC forced alignment of score() (saa_common.viterbi: the same recursion, the same first-maximum tie-breaking, the same
    end state) for many utterances: per utterance a cuda tensor, for each frame the position in flats[i] of the token it is
    aligned to, -1 for a blank frame. align: T x J log posteriors (cuda, float64; J the same within a block); flats: token ids."""
    result = [None] * len(align)
    for start in range(0, len(align), block):
        idx = list(range(start, min(start + block, len(align))))
        B, T = len(idx), max(align[i].shape[0] for i in idx)
        S = max(2 * len(flats[i]) + 1 for i in idx)
        J = align[idx[0]].shape[1]
        ext = torch.full((B, S), J, dtype=torch.long, device=DEV)
        ext_n = torch.tensor([2 * len(flats[i]) + 1 for i in idx], device=DEV)
        lens = torch.tensor([align[i].shape[0] for i in idx], device=DEV)
        lp = torch.full((B, T, J + 1), -torch.inf, dtype=torch.float64, device=DEV)  # column J: -inf, for padded states
        for b, i in enumerate(idx):
            e = [0]
            for t in flats[i]:
                e += [t, 0]
            ext[b, :len(e)] = torch.tensor(e, device=DEV)
            lp[b, :align[i].shape[0], :J] = align[i]
        emit = lp.gather(2, ext[:, None, :].expand(B, T, S))
        prev2 = torch.cat([torch.full((B, 2), -1, device=DEV, dtype=torch.long), ext[:, :-2]], 1)
        can_skip = (torch.arange(S, device=DEV)[None] >= 2) & (ext != 0) & (ext != J) & (ext != prev2)
        dp = torch.full((B, S), -torch.inf, dtype=torch.float64, device=DEV)
        dp[:, 0] = emit[:, 0, 0]
        if S > 1:
            dp[:, 1] = emit[:, 0, 1]
        end = dp.clone()
        bp = torch.zeros((T, B, S), dtype=torch.int8, device=DEV)
        ninf = torch.full((B, 1), -torch.inf, dtype=torch.float64, device=DEV)
        for t in range(1, T):
            step = torch.cat([ninf, dp[:, :-1]], 1)
            skip = torch.where(can_skip, torch.cat([ninf, ninf, dp[:, :-2]], 1), -torch.inf)
            best = torch.stack([dp, step, skip])
            arg = best.argmax(0)  # the first maximum, as numpy's argmax
            dp = best.gather(0, arg[None])[0] + emit[:, t]
            bp[t] = arg.to(torch.int8)
            end = torch.where((lens - 1 == t)[:, None], dp, end)
        rows = torch.arange(B, device=DEV)
        last, before = end[rows, ext_n - 1], end[rows, (ext_n - 2).clamp(min=0)]
        s = torch.where(last >= before, ext_n - 1, ext_n - 2)
        owner = torch.full((B, T), -1, dtype=torch.long, device=DEV)
        for t in range(T - 1, -1, -1):
            active = t <= lens - 1
            owner[:, t] = torch.where(active & (s % 2 == 1), s // 2, -1)
            s = torch.where(active, s - bp[t, rows, s].long(), s)
        for b, i in enumerate(idx):
            result[i] = owner[b, :align[i].shape[0]]
    return result


@torch.no_grad()
def gop_sf_sd(lps, readings, sounds, block=32):
    """sf_score.gop_sf_sd (GOP-SF-SD, Cao et al., arXiv:2507.16838, eq. 12) for many utterances at once: lps T x V log posteriors
    (cuda, float64, blank in column 0, V the same for all), readings token lists, sounds the columns that are sounds. Per utterance
    a cuda tensor of one score per token. The same forward and backward variables and the same sums as sf_score.py, vectorised
    over utterances and positions (padded: -inf beyond an utterance's frames and tokens); the sum over sounds is a logsumexp, so
    equal to the CPU's to rounding."""
    add, ninf = torch.logaddexp, -torch.inf
    result = [None] * len(lps)
    snd = torch.tensor(sounds, device=DEV)
    full = lambda shape: torch.full(shape, ninf, dtype=torch.float64, device=DEV)
    for start in range(0, len(lps), block):
        idx = list(range(start, min(start + block, len(lps))))
        B, T, L, V = len(idx), max(lps[i].shape[0] for i in idx), max(len(readings[i]) for i in idx), lps[idx[0]].shape[1]
        lp = full((B, T, V + 1))  # column V: the token of padded positions, -inf
        r = torch.full((B, L), V, dtype=torch.long, device=DEV)
        for b, i in enumerate(idx):
            lp[b, :lps[i].shape[0], :V] = lps[i]
            r[b, :len(readings[i])] = torch.tensor(readings[i], device=DEV)
        last = torch.tensor([lps[i].shape[0] - 1 for i in idx], device=DEV)
        Ln = torch.tensor([len(readings[i]) for i in idx], device=DEV)
        rows, k = torch.arange(B, device=DEV), torch.arange(L, device=DEV)[None]
        valid = k < Ln[:, None]
        diff = torch.zeros((B, L), dtype=torch.bool, device=DEV)
        diff[:, 1:] = (r[:, 1:] != r[:, :-1]) & valid[:, 1:]  # token k may follow token k - 1 without a blank
        nxt = torch.zeros_like(diff); nxt[:, :-1] = diff[:, 1:]
        emit, blank = lp.gather(2, r[:, None, :].expand(B, T, L)), lp[:, :, 0]
        col = full((B, 1))
        FB, FT = full((T, B, L + 1)), full((T, B, L))
        FB[0, :, 0], FT[0, :, 0] = blank[:, 0], emit[:, 0, 0]
        for t in range(1, T):
            FB[t] = add(FB[t - 1], torch.cat([col, FT[t - 1]], 1)) + blank[:, t, None]
            FT[t] = add(add(FT[t - 1], FB[t - 1, :, :L]), torch.where(diff, torch.cat([col, FT[t - 1, :, :-1]], 1), ninf)) + emit[:, t]
        BB, BT = full((T, B, L + 1)), full((T, B, L))
        init_b, init_t = full((B, L + 1)), full((B, L))
        init_b[rows, Ln], init_t[rows, Ln - 1] = blank[rows, last], emit[rows, last, Ln - 1]
        for t in range(T - 1, -1, -1):
            if t < T - 1:
                rb = add(BB[t + 1], torch.cat([BT[t + 1], col], 1)) + blank[:, t, None]
                rt = add(add(BT[t + 1], BB[t + 1, :, 1:]), torch.where(nxt, torch.cat([BT[t + 1, :, 1:], col], 1), ninf)) + emit[:, t]
            else:
                rb, rt = full((B, L + 1)), full((B, L))
            at = (last == t)[:, None]
            BB[t], BT[t] = torch.where(at, init_b, rb), torch.where(at, init_t, rt)
        whole = add(FB[last, rows, Ln], FT[last, rows, Ln - 1])
        # Any sound q in place of token k: entered from the blank before k or from token k - 1 (when it is not q), left to the
        # blank after k or to token k + 1 (when it is not q).
        y = lp[:, :, snd]
        none = torch.full((B, 1), -1, dtype=torch.long, device=DEV)
        prev_tok, next_tok = torch.cat([none, r[:, :-1]], 1), torch.cat([r[:, 1:], none], 1)
        before, after = prev_tok[:, :, None] != snd, next_tok[:, :, None] != snd
        Sq = full((B, L, len(sounds))); Sq[:, 0] = y[:, 0]
        total = full((B, L))
        final = full((B, L, 1)); final[rows, Ln - 1] = 0.0
        for t in range(T):
            if t:
                token = torch.where(before, torch.cat([col, FT[t - 1, :, :-1]], 1)[:, :, None], ninf)
                Sq = add(add(Sq, FB[t - 1, :, :L, None]), token) + y[:, t, None, :]
            o = add(BB[t + 1, :, 1:, None], torch.where(after, torch.cat([BT[t + 1, :, 1:], col], 1)[:, :, None], ninf)) if t < T - 1 else full((B, L, 1))
            o = torch.where((last == t)[:, None, None], final, o)
            total = add(total, torch.logsumexp(Sq + o, 2))
        # Nothing in place of token k: the blank before k (which also stands for the one after), or token k - 1, then token k + 1.
        joins = (k >= 1) & ((k + 1 == Ln[:, None]) | (prev_tok != next_tok))
        left = add(FB[:, :, :L], torch.where(joins[None], torch.cat([full((T, B, 1)), FT[:, :, :-1]], 2), ninf))  # T x B x L
        mid = torch.logsumexp(left[:-1] + torch.cat([BT[1:, :, 1:], full((T - 1, B, 1))], 2), 0) if T > 1 else full((B, L))
        if L > 1:
            mid[:, 0] = add(mid[:, 0], BT[0, :, 1])
        gone = torch.where(k == Ln[:, None] - 1, left[last, rows], mid)
        res = whole[:, None] - add(total, gone)
        for b, i in enumerate(idx):
            result[i] = res[b, :len(readings[i])]
    return result


@torch.no_grad()
def score_fast(align, readings, names, scored=None, block=256, spell_unit=None):
    """score(), the same recursion, tie-breaking, end state and means, with far fewer kernel launches and no synchronisation
    inside the time loops (score() waits on the GPU at every frame of its walk back): larger blocks, the best path's states kept
    on the GPU, then every frame's margin and every token's and unit's mean taken at once. Equal to score() to rounding (the sums
    over frames are taken in another order)."""
    scored = [align] if scored is None else scored
    result = [[None] * len(align) for _ in scored]
    for start in range(0, len(align), block):
        idx = list(range(start, min(start + block, len(align))))
        spelled = [tokens_of(readings[i], names, spell_unit) for i in idx]
        B, T, J = len(idx), max(align[i].shape[0] for i in idx), align[idx[0]].shape[1]
        n_tok = max(len(flat) for _, flat, _ in spelled)
        n_unit = max(len(toks) for toks, _, _ in spelled)
        S = 2 * n_tok + 1
        ext_rows, owners = [], []
        for toks, flat, owner in spelled:
            e = [0]
            for t in flat:
                e += [t, 0]
            ext_rows.append(e + [J] * (S - len(e)))
            owners.append(owner + [n_unit] * (n_tok - len(owner)))  # padded tokens belong to a unit past the last
        ext = torch.tensor(ext_rows, dtype=torch.long, device=DEV)
        owner = torch.tensor(owners, dtype=torch.long, device=DEV)
        ext_n = torch.tensor([2 * len(flat) + 1 for _, flat, _ in spelled], device=DEV)
        lens = torch.tensor([align[i].shape[0] for i in idx], device=DEV)
        pad = lambda xs: torch.nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=-torch.inf)
        lp = torch.cat([pad([align[i] for i in idx]), torch.full((B, T, 1), -torch.inf, dtype=torch.float64, device=DEV)], 2)
        emit = lp.gather(2, ext[:, None, :].expand(B, T, S))
        del lp
        prev2 = torch.cat([torch.full((B, 2), -1, device=DEV, dtype=torch.long), ext[:, :-2]], 1)
        can_skip = (torch.arange(S, device=DEV)[None] >= 2) & (ext != 0) & (ext != J) & (ext != prev2)
        dp = torch.full((B, S), -torch.inf, dtype=torch.float64, device=DEV)
        dp[:, 0] = emit[:, 0, 0]; dp[:, 1] = emit[:, 0, 1]
        end = dp.clone()
        bp = torch.zeros((T, B, S), dtype=torch.int8, device=DEV)
        ninf = torch.full((B, 1), -torch.inf, dtype=torch.float64, device=DEV)
        for t in range(1, T):
            step = torch.cat([ninf, dp[:, :-1]], 1)
            skip = torch.where(can_skip, torch.cat([ninf, ninf, dp[:, :-2]], 1), -torch.inf)
            best = torch.stack([dp, step, skip])
            arg = best.argmax(0)  # the first maximum, as numpy's argmax
            dp = best.gather(0, arg[None])[0] + emit[:, t]
            bp[t] = arg.to(torch.int8)
            end = torch.where((lens - 1 == t)[:, None], dp, end)
        del emit
        rows = torch.arange(B, device=DEV)
        last, before = end[rows, ext_n - 1], end[rows, ext_n - 2]
        s = torch.where(last >= before, ext_n - 1, ext_n - 2)
        path = torch.empty((T, B), dtype=torch.long, device=DEV)
        for t in range(T - 1, -1, -1):
            path[t] = s
            s = torch.where(t <= lens - 1, s - bp[t, rows, s].long(), s)
        del bp
        path = path.T  # B x T: the state of every frame on the best path
        on = (torch.arange(T, device=DEV)[None] < lens[:, None]) & (path % 2 == 1)
        tok_pos = torch.where(on, path // 2, 0)
        tok = ext.gather(1, path)
        flat_idx = (rows[:, None] * n_tok + tok_pos)[on]
        frames = torch.zeros(B * n_tok, dtype=torch.float64, device=DEV).index_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.float64))
        has = (frames > 0).view(B, n_tok)
        for k, entry in enumerate(scored):
            L = pad([entry[i] for i in idx])
            assert L.shape == (B, T, J), (L.shape, (B, T, J))
            x = L.gather(2, tok[..., None].clamp(max=J - 1))[..., 0]
            top, arg = L.topk(2, 2)
            nb_top, nb_arg = L[..., 1:].topk(2, 2)
            m = torch.stack([x - torch.where(arg[..., 0] == tok, top[..., 1], top[..., 0]),
                             x - torch.where(nb_arg[..., 0] + 1 == tok, nb_top[..., 1], nb_top[..., 0])], -1)[on]  # frames x 2
            del L, top, arg, nb_top, nb_arg
            sums = torch.zeros((B * n_tok, 2), dtype=torch.float64, device=DEV).index_add_(0, flat_idx, m)
            tok_mean = torch.where(has[..., None], (sums / frames.clamp(min=1)[:, None]).view(B, n_tok, 2), 0.0)
            unit_idx = (rows[:, None] * (n_unit + 1) + owner).view(-1)
            a = torch.zeros((B * (n_unit + 1), 2), dtype=torch.float64, device=DEV).index_add_(0, unit_idx, tok_mean.view(-1, 2))
            n = torch.zeros(B * (n_unit + 1), dtype=torch.float64, device=DEV).index_add_(0, unit_idx, has.view(-1).double())
            u = torch.where(n[:, None] > 0, -a / n.clamp(min=1)[:, None], torch.nan).view(B, n_unit + 1, 2).cpu().numpy()
            for b, i in enumerate(idx):
                result[k][i] = u[b, :len(spelled[b][0])]
    return result


def blank_first(lp, blank):
    """lp (T x V, cuda) with the blank's column moved to column 0, where frame_tokens and score() take it, and the new column of
    every old one (numpy). The alignment and the scores do not depend on the order of the columns."""
    V = lp.shape[1]
    perm = [blank] + [c for c in range(V) if c != blank]
    new = np.empty(V, dtype=np.int64)
    new[perm] = np.arange(V)
    return lp[:, torch.as_tensor(perm, device=lp.device)], new


@torch.no_grad()
def unit_gop_many(lps, unit_tokens, block=48):
    """saa_common.unit_gop for many utterances: lps T x V log posteriors (cuda, float64, blank in column 0, V the same for all),
    unit_tokens per utterance the token ids of each unit. Per utterance a units x 2 numpy array (gop, lpr: over the unit's tokens
    that got frames, the mean of the mean over each token's frames of log p(token), and of log p(token) minus the best other
    symbol, blank included), NaN for a unit without frames; and frame_tokens' alignments (cuda)."""
    flats = [[t for ts in u for t in ts] for u in unit_tokens]
    paths = frame_tokens(lps, flats, block)
    result = []
    for lp, units, flat, path in zip(lps, unit_tokens, flats, paths):
        n_tok, n_unit = len(flat), len(units)
        owner = torch.tensor([k for k, ts in enumerate(units) for _ in ts], dtype=torch.long, device=DEV)
        on = path >= 0
        k = path[on]
        tok = torch.tensor(flat, dtype=torch.long, device=DEV)[k]
        rows = lp[on]
        x = rows.gather(1, tok[:, None])[:, 0]
        top, arg = rows.topk(2, 1)
        other = torch.where(arg[:, 0] == tok, top[:, 1], top[:, 0])
        sums = torch.zeros((n_tok, 2), dtype=torch.float64, device=DEV).index_add_(0, k, torch.stack([x, x - other], 1))
        frames = torch.zeros(n_tok, dtype=torch.float64, device=DEV).index_add_(0, k, torch.ones_like(x))
        has = frames > 0
        mean = torch.where(has[:, None], sums / frames.clamp(min=1)[:, None], 0.0)
        a = torch.zeros((n_unit, 2), dtype=torch.float64, device=DEV).index_add_(0, owner, mean)
        n = torch.zeros(n_unit, dtype=torch.float64, device=DEV).index_add_(0, owner, has.double())
        result.append(torch.where(n[:, None] > 0, a / n.clamp(min=1)[:, None], torch.nan))
    return [r.cpu().numpy() for r in result], paths


@torch.no_grad()
def spikes(lps, flats, paths=None, hop=320, shift=200):
    """The CTC spike of every token (vot.py, retrieval.py, aspiration.py): per utterance, for each token of flats[i], its aligned
    frame of highest posterior (the latest one on a tie, as np.argmax over saa_common.viterbi's frames, listed backwards) times hop
    plus shift, in samples; None for a token without frames. lps: blank in column 0, as frame_tokens."""
    paths = frame_tokens(lps, flats) if paths is None else paths
    result = []
    for lp, flat, path in zip(lps, flats, paths):
        n = len(flat)
        on = torch.nonzero(path >= 0)[:, 0]
        k = path[on]
        v = lp[on, torch.tensor(flat, dtype=torch.long, device=DEV)[k]]
        best = torch.full((n,), -torch.inf, dtype=torch.float64, device=DEV).scatter_reduce(0, k, v, "amax")
        at = torch.full((n,), -1, dtype=torch.long, device=DEV).scatter_reduce(0, k, torch.where(v == best[k], on, -1), "amax")
        result.append([None if a < 0 else int(a) * hop + shift for a in at.cpu().tolist()])
    return result


def unit_scores_many(data, out, run, items, block=48):
    """saa_common.unit_scores(data, out, run, corpus, uid, units) for every (corpus, uid, units) of items, on the GPU: a list of
    {"gop", "lpr"} (one value per unit, NaN without frames), None for a recording without outputs. Merged posteriors and broad
    units unless UNMERGED is set, as saa_common.unit_scores; « a+b » is the mean of a's and b's scores; mixgop-/mixll- runs are
    read from mixgop.py's file by saa_common.unit_scores, which computes nothing for them."""
    import os
    from saa_common import recognizer_vocab, unit_scores
    if "+" in run:
        parts = [unit_scores_many(data, out, r, items, block) for r in run.split("+")]
        return [None if any(p[i] is None for p in parts) else {k: np.mean([p[i][k] for p in parts], axis=0) for k in ("gop", "lpr")}
                for i in range(len(items))]
    if run.startswith(("mixgop-", "mixll-")):
        return [unit_scores(data, out, run, corpus, uid, units) for corpus, uid, units in items]
    files = [out / "logits" / run / corpus / f"{uid}.bin" for corpus, uid, _ in items]
    have = [i for i, f in enumerate(files) if logits_store.has_logits(f)]
    result = [None] * len(items)
    if not have:
        return result
    vocab, blank = recognizer_vocab(data, out, run)
    merge = None if os.environ.get("UNMERGED") else Merger(vocab, blank, (run, len(vocab)))
    for start in range(0, len(have), block):
        idx = have[start:start + block]
        lps, toks = [], []
        for i in idx:
            lp = log_post(raw_logits(files[i]))
            if merge is not None:
                lps.append(merge(lp)); toks.append([spell(broad(u), merge.names) for u in items[i][2]])
            else:
                lp, new = blank_first(lp, blank)
                lps.append(lp); toks.append([[int(new[t]) for t in spell(u, vocab)] for u in items[i][2]])
        for i, r in zip(idx, unit_gop_many(lps, toks, block)[0]):
            result[i] = {"gop": r[:, 0], "lpr": r[:, 1]}
    return result


def _graph(slots, blank):
    """saa_common.viterbi_graph's graph of a reading with alternatives: nodes (k, a, p, token), the predecessors of every state
    (nodes, then the blank after each node, then the first blank, then a dummy), the start states and the end states in the order
    max() reads them."""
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
    tok = [n[3] for n in nodes] + [blank] * N + [blank, blank]
    return nodes, plist, tok, sorted(start), finals + [N + u for u in finals]


@torch.no_grad()
def graph_scores_many(lps, slots_list, blank=0, empty_lpr=50.0, block=32):
    """saa_common.graph_scores (« lpr ») for many recordings at once: the CTC forced alignment over a reading with alternatives
    (viterbi_graph's graph, recursion, first-maximum tie-breaking and end state) on the GPU, then per slot the mean over the chosen
    alternative's tokens of the mean over frames of log p(token) minus the best other symbol (blank included); empty_lpr for a slot
    left out by an empty alternative; NaN everywhere when no path fits the recording. lps: T x J log posteriors (cuda, float64);
    slots_list: one reading per recording. Returns per recording (lpr numpy array, chosen alternative of each slot or None).
    Equal to the CPU's to rounding (the sums over tokens are taken in another order)."""
    result = [None] * len(lps)
    for start_ in range(0, len(lps), block):
        idx = list(range(start_, min(start_ + block, len(lps))))
        graphs = [_graph(slots_list[i], blank) for i in idx]
        B, T = len(idx), max(lps[i].shape[0] for i in idx)
        S = max(len(g[1]) for g in graphs); W = max(max(len(p) for p in g[1]) for g in graphs)
        J = lps[idx[0]].shape[1]
        P = torch.full((B, S + 1, W), S, dtype=torch.long, device=DEV)  # state S: always -inf (the padding of every graph)
        tok = torch.full((B, S + 1), J, dtype=torch.long, device=DEV)  # column J: -inf
        lp = torch.full((B, T, J + 1), -torch.inf, dtype=torch.float64, device=DEV)
        dp = torch.full((B, S + 1), -torch.inf, dtype=torch.float64, device=DEV)
        lens = torch.tensor([lps[i].shape[0] for i in idx], device=DEV)
        dummy = []
        for b, (i, (nodes, plist, tk, start, ends)) in enumerate(zip(idx, graphs)):
            n = len(plist)
            P[b, :n] = torch.tensor([[x if x != n - 1 else S for x in p] + [S] * (W - len(p)) for p in plist], device=DEV)  # its dummy: the padding state
            tok[b, :n] = torch.tensor(tk, device=DEV)
            lp[b, :lps[i].shape[0], :J] = lps[i]
            dp[b, n - 2] = lps[i][0, blank]
            if start:
                dp[b, torch.tensor(start, device=DEV)] = lps[i][0, torch.tensor([nodes[v][3] for v in start], device=DEV)]
            dummy.append(n - 1)
        dp[torch.arange(B, device=DEV), torch.tensor(dummy, device=DEV)] = -torch.inf
        dp[:, S] = -torch.inf
        flatP = P.reshape(B, -1)
        bp = torch.zeros((T, B, S + 1), dtype=torch.int32, device=DEV)
        end = dp.clone()
        rows = torch.arange(B, device=DEV)[:, None]
        for t in range(1, T):
            cand = dp.gather(1, flatP).reshape(B, S + 1, W)
            arg = cand.argmax(2)  # the first maximum, as numpy's argmax
            bp[t] = P.gather(2, arg[:, :, None])[:, :, 0].int()
            dp = cand.gather(2, arg[:, :, None])[:, :, 0] + lp[:, t].gather(1, tok)
            dp[:, S] = -torch.inf
            end = torch.where((lens - 1 == t)[:, None], dp, end)
        ends_t = [torch.tensor(g[4], device=DEV) for g in graphs]
        best = torch.stack([e[end[b, e].argmax()] for b, e in enumerate(ends_t)])  # max(ends, key=dp): the first maximum
        fits = torch.isfinite(end[torch.arange(B, device=DEV), best])
        s = best.clone()
        n_nodes = torch.tensor([len(g[0]) for g in graphs], device=DEV)
        owner = torch.full((B, T), -1, dtype=torch.long, device=DEV)
        for t in range(T - 1, -1, -1):
            active = t <= lens - 1
            owner[:, t] = torch.where(active & (s < n_nodes), s, -1)
            if t > 0:
                s = torch.where(active, bp[t, rows[:, 0], s].long(), s)
        fits_c = fits.cpu().tolist()
        for b, (i, (nodes, _, _, _, _)) in enumerate(zip(idx, graphs)):
            K = len(slots_list[i])
            if not fits_c[b]:
                result[i] = (np.full(K, np.nan), [None] * K)
                continue
            o = owner[b, :lps[i].shape[0]]
            fr = torch.nonzero(o >= 0).flatten(); v = o[fr]
            node_tok = torch.tensor([x[3] for x in nodes], device=DEV); node_slot = torch.tensor([x[0] for x in nodes], device=DEV)
            margin = _margins(lps[i][fr], node_tok[v])[:, 0]
            zero = lambda n: torch.zeros(n, dtype=torch.float64, device=DEV)
            per_node = zero(len(nodes)).index_add_(0, v, margin) / zero(len(nodes)).index_add_(0, v, torch.ones_like(margin))
            seen = torch.unique(v)
            r = zero(K).index_add_(0, node_slot[seen], per_node[seen]); n = zero(K).index_add_(0, node_slot[seen], torch.ones_like(per_node[seen]))
            chosen = [None] * K
            for u in seen.cpu().tolist():
                chosen[nodes[u][0]] = nodes[u][1]
            result[i] = (torch.where(n > 0, r / n.clamp(min=1), empty_lpr).cpu().numpy(), chosen)
    return result


if __name__ == "__main__":
    print(json.dumps({"module": "gpu_score", "device": DEV}))
