# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED (2026-12-14, supervised run: CPU 38 % on average; learned-r7c.json reproduced, 310 of 319 values exactly, 9 of the
# vector set's by 0.0001: Newton's optimum where scipy's L-BFGS-B stopped at its tolerance; same penalties, same phones).
"""Round 7 (METHODOLOGY.md §4.7): scoring learned from human-annotated learner errors, at fixed recognizer.

For each consonant of the canonical reading, a logistic regression trained on the perceived-phone errors of the 18
L2-ARCTIC learners of round 5's training (Hu et al. 2015: features of the aligned frames, one classifier per phone).
Features of a unit, from a recognizer's CTC posteriors after forced alignment of the whole reading: the log posterior
ratio against the best other token, the mean log posterior, the log number of aligned frames (« scalar » set), plus
the log posterior ratio against each of the recognizer's K most often emitted tokens (« vector » set). The penalty is
chosen by leave-speakers-out cross-validation on the training learners (phone-stratified AUC). Tested on the six
held-out L2-ARCTIC learners (same annotators, unseen speakers) and on the Speech Accent Archive's 43 French learners
(other annotators, an L1 no training learner has); vowels, which L2-ARCTIC's evaluation does not label, keep the
recognizer's log posterior ratio. Primary metric: phone-stratified AUC, with the 95 % speaker-bootstrap interval of
the difference from the plain log posterior ratio of the same recognizer.

On the GPU: the alignment (gpu_score.frame_tokens, saa_common.viterbi's), the features, every logistic regression (all the phones
of a fit at once, Newton's method to the optimum, where scipy's L-BFGS-B stopped at its tolerance), the scores and every AUC and
bootstrap draw (gpu_bootstrap.auc_family_many, auc_many). The draws are saa_common.bootstrap_picks' as before (seed 0), as counts.

Usage (run.sh): python learned_scoring.py /data /out <recognizer> …  Writes <out>/saa/learned<OUT_TAG>.json.
paper/extra.sh runs a copy with MERGED = True (merged posteriors and broad spellings, saa_common.merged) writing to /results.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest

from gpu_bootstrap import auc_family_many, auc_many, pick_counts
from gpu_score import DEV, Merger, blank_first, frame_tokens, log_post, raw_logits
from l2a_positions import l2a_positions
from logits_store import has_logits
from saa_common import (bootstrap_picks, broad, interval, native_agreement, paragraph_reading, recognizer_vocab, spell,
                        unit_positions)

data, out, models = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
MERGED = False  # paper/extra.sh's copy sets it: merged posteriors, broad spellings and broad Archive phones
HELD_OUT = {"ABA", "ASI", "HJK", "BWC", "EBVS", "HQTV"}  # l2a_labels.py
K = 64
PENALTIES = (1.0, 10.0, 100.0, 1000.0)
MIN_CLASS = 20  # a phone needs this many errors and correct tokens in training to get a classifier
CLIP = (-10.0, 15.0)

meta = json.loads((out / "l2a" / "utterances.json").read_text(encoding="utf8"))
utterances, canonical = meta["utterances"], meta["canonical"]
# Doubtful positions are judged by the training learners only: no held-out label chooses the positions.
positions = l2a_positions(utterances, canonical, meta["american"],
                          judges={u["speaker"] for u in utterances.values()} - HELD_OUT)
speakers = json.loads((out / "saa" / "speakers.json").read_text(encoding="utf8"))
units, _, canon, seg_unit = paragraph_reading(data)
reliable, contrast, unit_errors = unit_positions(speakers, canon, seg_unit, len(units), native_agreement(speakers, canon))
french = sorted(sid for sid, s in speakers.items() if "french" in s["groups"])
saa_errors = {sid: unit_errors(speakers[sid]["transcript"]) for sid in french}


class Recognizer:
    """A recognizer's log posteriors on the GPU, raw (blank moved to column 0) or merged, and its spelling of a unit."""

    def __init__(self, model):
        own, own_blank = recognizer_vocab(data, out, model)
        self.merge = Merger(own, own_blank, (model, len(own))) if MERGED else None
        self.vocab, self.blank = (self.merge.names, 0) if MERGED else (own, own_blank)
        self.new = None

    def logp(self, f):
        """(log posteriors with the blank in column 0, the columns in the vocabulary's order for the features)."""
        lp = log_post(raw_logits(f))
        if self.merge is not None:
            return self.merge(lp), None
        moved, self.new = blank_first(lp, self.blank)
        return moved, torch.as_tensor(self.new, device=DEV)

    def spell(self, u):
        return spell(broad(u), self.vocab) if MERGED else spell(u, self.vocab)


@torch.no_grad()
def unit_features(rec, files, readings, block=48):
    """Per utterance: [lpr, gop, log frames] and the mean log ratio of the unit's token against every token (columns in the
    vocabulary's order; NaN when the alignment gave the unit no frame), and the count of each token as the frames' argmax
    (columns in the vocabulary's order), on the GPU."""
    result = []
    for a in range(0, len(files), block):
        lps, cols, toks = [], [], []
        for f, reading in zip(files[a:a + block], readings[a:a + block]):
            lp, back = rec.logp(f)
            unit_tokens = [rec.spell(u) for u in reading]
            if back is not None:
                unit_tokens = [[int(rec.new[t]) for t in ts] for ts in unit_tokens]
            lps.append(lp); cols.append(back); toks.append(unit_tokens)
        paths = frame_tokens(lps, [[t for ts in u for t in ts] for u in toks], block)
        for lp, back, unit_tokens, path in zip(lps, cols, toks, paths):
            flat = torch.tensor([t for ts in unit_tokens for t in ts], dtype=torch.long, device=DEV)
            owner = torch.tensor([k for k, ts in enumerate(unit_tokens) for _ in ts], dtype=torch.long, device=DEV)
            n_tok, n_unit, V = len(flat), len(unit_tokens), lp.shape[1]
            on = path >= 0
            k = path[on]
            rows, tok = lp[on], flat[k]
            x = rows.gather(1, tok[:, None])[:, 0]
            top, arg = rows.topk(2, 1)
            other = torch.where(arg[:, 0] == tok, top[:, 1], top[:, 0])
            frames = torch.zeros(n_tok, dtype=torch.float64, device=DEV).index_add_(0, k, torch.ones_like(x))
            has = frames > 0
            per_tok = torch.zeros((n_tok, 2), dtype=torch.float64, device=DEV).index_add_(0, k, torch.stack([x - other, x], 1))
            per_tok = torch.cat([per_tok / frames.clamp(min=1)[:, None], torch.log(frames.clamp(min=1))[:, None]], 1)
            vec_tok = torch.zeros((n_tok, V), dtype=torch.float64, device=DEV).index_add_(0, k, (x[:, None] - rows).clamp(*CLIP))
            vec_tok = vec_tok / frames.clamp(min=1)[:, None]
            per_tok, vec_tok = torch.where(has[:, None], per_tok, 0.0), torch.where(has[:, None], vec_tok, 0.0)
            cnt = torch.zeros(n_unit, dtype=torch.float64, device=DEV).index_add_(0, owner, has.double())
            scal = torch.zeros((n_unit, 3), dtype=torch.float64, device=DEV).index_add_(0, owner, per_tok) / cnt[:, None]
            vec = torch.zeros((n_unit, V), dtype=torch.float64, device=DEV).index_add_(0, owner, vec_tok) / cnt[:, None]
            scal = torch.where(cnt[:, None] > 0, scal, torch.nan)
            vec = torch.where(cnt[:, None] > 0, vec, torch.nan)
            raw = lp if back is None else lp[:, back]  # the vocabulary's column order again
            if back is not None:
                vec = vec[:, back]
            result.append((scal, vec, torch.bincount(raw.argmax(1), minlength=V).double()))
    return result


@torch.no_grad()
def fit_many(X, y, groups, penalty, iterations=100):
    """L2-penalised logistic regression (bias unpenalised) of every group of rows at once, solved by Newton's method: X (rows x
    features, cuda), y (rows), groups (rows: the fit of each row, -1 for none). Returns fits x (features + 1) weights, bias last."""
    G = int(groups.max()) + 1
    Xb = torch.cat([X, torch.ones_like(X[:, :1])], 1)
    d = Xb.shape[1]
    on = groups >= 0
    Xb, y, g = Xb[on], y[on], groups[on]
    reg = torch.full((d,), penalty, dtype=torch.float64, device=DEV); reg[-1] = 0
    w = torch.zeros((G, d), dtype=torch.float64, device=DEV)

    def loss(w):
        z = (Xb * w[g]).sum(1)
        per = torch.zeros(G, dtype=torch.float64, device=DEV).index_add_(0, g, torch.nn.functional.softplus(z) - y * z)
        return per + 0.5 * (reg * w * w).sum(1)
    current = loss(w)
    for _ in range(iterations):
        z = (Xb * w[g]).sum(1)
        p = torch.sigmoid(z)
        grad = torch.zeros((G, d), dtype=torch.float64, device=DEV).index_add_(0, g, Xb * (p - y)[:, None]) + reg * w
        hess = torch.zeros((G, d, d), dtype=torch.float64, device=DEV).index_add_(0, g, Xb[:, :, None] * Xb[:, None, :] * (p * (1 - p))[:, None, None])
        hess += torch.diag(reg)
        step = torch.linalg.solve(hess, grad[:, :, None])[:, :, 0]
        scale = torch.ones(G, dtype=torch.float64, device=DEV)
        for _ in range(30):  # halve a step that does not lower the loss (rare for this convex loss)
            trial = loss(w - scale[:, None] * step)
            worse = trial > current
            if not worse.any():
                break
            scale = torch.where(worse, scale / 2, scale)
        w = w - scale[:, None] * step
        current = loss(w)
        if float((scale[:, None] * step).abs().max()) < 1e-12:
            break
    return w


def stratified_auc(score, err, phone):
    """auc_family([0])'s phone-stratified AUC of one set of items."""
    return float(auc_family_many(score, err, phone, np.zeros(len(score), dtype=np.int64), np.ones((1, 1)))["phone_stratified"][0])


report = {"held_out": sorted(HELD_OUT), "features": {"K": K, "penalties": PENALTIES, "min_class": MIN_CLASS},
          "models": {}}
for model in models:
    rec = Recognizer(model)
    # L2-ARCTIC features of every scored consonant position.
    have = [uid for uid in utterances if has_logits(out / "logits" / model / "l2a" / f"{uid}.bin") and positions.get(uid)]
    if not have:
        print(model, "skipped, no L2-ARCTIC outputs", flush=True)
        continue
    feats_of = unit_features(rec, [out / "logits" / model / "l2a" / f"{uid}.bin" for uid in have],
                             [canonical[utterances[uid]["utt"]] for uid in have])
    emitted = torch.stack([e for uid, (_, _, e) in zip(have, feats_of) if utterances[uid]["speaker"] not in HELD_OUT]).sum(0)
    emitted[rec.blank] = 0
    top = np.argsort(-emitted.cpu().numpy())[:K]  # numpy's order of tied counts, as before
    top_t = torch.as_tensor(top, device=DEV)
    rows, S, Vt = [], [], []  # (speaker, phone, error, prompt); scalar features; vector features at the top tokens
    for uid, (scal, vec, _) in zip(have, feats_of):
        u = utterances[uid]
        ks = [k for k, _ in positions[uid]]
        ok = ~torch.isnan(scal[ks, 0]).cpu().numpy()
        for (k, err), good in zip(positions[uid], ok):
            if good:
                rows.append((u["speaker"], canonical[u["utt"]][k], bool(err), u["utt"]))
        keep = [k for k, good in zip(ks, ok) if good]
        S.append(scal[keep]); Vt.append(vec[keep][:, top_t])
    spk = np.array([r[0] for r in rows]); ph = np.array([r[1] for r in rows]); err = np.array([r[2] for r in rows])
    utt = np.array([r[3] for r in rows])
    S = torch.cat(S)
    feats = {"scalar": S, "vector": torch.cat([S, torch.cat(Vt)], 1)}
    err_t = torch.as_tensor(err, dtype=torch.float64, device=DEV)
    held_mask = np.isin(spk, list(HELD_OUT))

    def classify(X, train, test, phones, pen):
        """Per phone of `phones`, a classifier trained on its rows of `train` (standardised on them), applied to its rows of
        `test`: the scores (NaN elsewhere) and the classifiers {phone: (mean, sd, weights)}."""
        if not phones:
            return torch.full((len(rows),), torch.nan, dtype=torch.float64, device=DEV), {}
        group = np.full(len(rows), -1)
        for j, p in enumerate(phones):
            group[train & (ph == p)] = j
        g = torch.as_tensor(group, device=DEV)
        mu = torch.stack([X[g == j].mean(0) for j in range(len(phones))])
        sd = torch.stack([X[g == j].std(0, unbiased=False) for j in range(len(phones))]) + 1e-6
        row_of = torch.as_tensor(group, device=DEV).clamp(min=0)
        w = fit_many((X - mu[row_of]) / sd[row_of], err_t, g, pen)
        test_group = np.full(len(rows), -1)
        for j, p in enumerate(phones):
            test_group[test & (ph == p)] = j
        tg = torch.as_tensor(test_group, device=DEV).clamp(min=0)
        x = (X - mu[tg]) / sd[tg]
        s = (x * w[tg, :-1]).sum(1) + w[tg, -1]
        s = torch.where(torch.as_tensor(test_group >= 0, device=DEV), s, torch.nan)
        return s, {p: (mu[j], sd[j], w[j]) for j, p in enumerate(phones)}

    def train_classifiers(train, entry):
        """Per feature set, the per-phone classifiers trained on the rows of `train`, the penalty chosen by 3-fold
        leave-speakers-out cross-validation among them."""
        train_speakers = sorted(set(spk[train]))
        folds = [train_speakers[i::3] for i in range(3)]
        phones = [p for p in sorted(set(ph[train]))
                  if err[train & (ph == p)].sum() >= MIN_CLASS and (~err[train & (ph == p)]).sum() >= MIN_CLASS]
        entry.update({"train_positions": int(train.sum()), "learned_phones": phones})
        classifiers = {}
        for fs, X in feats.items():
            cv = {}
            for pen in PENALTIES:
                score = torch.full((len(rows),), torch.nan, dtype=torch.float64, device=DEV)
                for fold in folds:
                    te = train & np.isin(spk, fold); tr = train & ~te
                    fold_phones = [p for p in phones if err[tr & (ph == p)].sum() >= 5 and (~err[tr & (ph == p)]).sum() >= 5 and (te & (ph == p)).any()]
                    if fold_phones:
                        s, _ = classify(X, tr, te, fold_phones, pen)
                        score = torch.where(torch.isnan(s), score, s)
                s = score.cpu().numpy()
                m = train & ~np.isnan(s)
                cv[pen] = stratified_auc(s[m], err[m], ph[m])
            pen = max(cv, key=cv.get)
            classifiers[fs] = classify(X, train, np.zeros(len(rows), dtype=bool), phones, pen)[1]
            entry[f"{fs}_cv"] = {str(k): round(v, 4) for k, v in cv.items()}
            entry[f"{fs}_penalty"] = pen
        return classifiers

    def learned_scores(classifiers, fs, phone, X):
        """The learned score of every row of X (features of feature set fs) whose phone has a classifier and whose features
        exist; the plain log posterior ratio (negated: higher = more likely an error) elsewhere. numpy."""
        s = -X[:, 0].clone()
        for p, (mu, sd, w) in classifiers[fs].items():
            m = torch.as_tensor(np.asarray(phone) == p, device=DEV) & ~torch.isnan(X[:, 0])
            if m.any():
                s[m] = ((X[m] - mu) / sd) @ w[:-1] + w[-1]
        return s.cpu().numpy()

    def held_out_report(classifiers, test):
        """AUCs on the held-out learners' rows of `test`, and the bootstrap difference from the plain ratio."""
        held = sorted(set(spk[test]))
        sc = {"lpr": -feats["scalar"][:, 0].cpu().numpy()}
        for fs in feats:
            sc[fs] = learned_scores(classifiers, fs, ph, feats[fs])
        at = {s: k for k, s in enumerate(held)}
        idx = np.concatenate([np.where(test & (spk == s))[0] for s in held])  # auc_family's order: speaker by speaker
        spk_idx = np.array([at[s] for s in spk[idx]], dtype=np.int64)

        def family(kind, counts):
            return auc_family_many(sc[kind][idx], err[idx], ph[idx], spk_idx, counts)

        def one(kind, s):
            return family(kind, np.array([[1.0 if x == s else 0.0 for x in held]]))
        picks = pick_counts(bootstrap_picks(held), held)
        base_boot = family("lpr", picks)
        rep = {"positions": int(test.sum())}
        # Six speakers, one per L1: the percentile bootstrap under-covers, so also each speaker's gain and a sign test.
        for kind in ("scalar", "vector"):
            gains = {s: round(float(one(kind, s)["phone_stratified"][0] - one("lpr", s)["phone_stratified"][0]), 4) for s in held}
            rep[f"{kind}_gain_by_speaker"] = gains
            rep[f"{kind}_sign_test_p"] = round(binomtest(sum(g > 0 for g in gains.values()), len(gains)).pvalue, 4)
        # Per phone (all held-out learners pooled): where the vector scoring gains, with each phone's error count.
        rep["vector_gain_by_phone"] = {}
        for p in sorted(set(ph[test])):
            m = test & (ph == p)
            if err[m].sum() >= 10 and (~err[m]).sum() >= 10:
                fam = lambda kind: float(auc_many(sc[kind][m], err[m])[0])
                rep["vector_gain_by_phone"][p] = [round(fam("vector") - fam("lpr"), 4), int(err[m].sum()), int(m.sum())]
        everyone = np.ones((1, len(held)))
        for kind in sc:
            e = {k: round(float(v[0]), 4) for k, v in family(kind, everyone).items()}
            if kind != "lpr":
                boot = family(kind, picks)
                for f in boot:
                    e[f"{f}_diff"] = interval(boot[f] - base_boot[f])
            rep[kind] = e
        return rep

    entry = {"positions": int(len(rows))}
    classifiers = train_classifiers(~held_mask, entry)
    entry["l2a_held_out"] = held_out_report(classifiers, held_mask)
    # The held-out learners read the training learners' prompts: a classifier could learn where in a sentence errors
    # occur. Control: train on half of the prompts, test the held-out learners on the other half only.
    prompts = sorted(set(utt))
    half = set(prompts[::2])
    in_half = np.isin(utt, list(half))
    disjoint = {}
    disjoint_classifiers = train_classifiers(~held_mask & in_half, disjoint)
    disjoint["l2a_held_out"] = held_out_report(disjoint_classifiers, held_mask & ~in_half)
    entry["prompt_disjoint"] = {k: v for k, v in disjoint.items() if k != "learned_phones"}

    # Speech Accent Archive, French learners.
    saa_feats = unit_features(rec, [out / "logits" / model / "saa" / f"{sid}.bin" for sid in french], [units] * len(french))
    unit_phone = np.array(units)
    saa = {"lpr": {}, "scalar": {}, "vector": {}}
    for sid, (scal, vec, _) in zip(french, saa_feats):
        X = {"scalar": scal, "vector": torch.cat([scal, vec[:, top_t]], 1)}
        saa["lpr"][sid] = -scal[:, 0].cpu().numpy()
        for fs in feats:
            saa[fs][sid] = learned_scores(classifiers, fs, unit_phone, X[fs])
    saa_picks = pick_counts(bootstrap_picks(french), french)
    for name, pos in (("reliable", reliable), ("contrast", contrast)):
        phone = np.array([broad(units[k]) if MERGED else units[k] for k in pos])
        grid_spk = np.repeat(np.arange(len(french)), len(pos))
        grid_err, grid_ph = np.concatenate([saa_errors[s][pos] for s in french]), np.tile(phone, len(french))

        def saa_family(kind, counts):
            return auc_family_many(np.concatenate([saa[kind][s][pos] for s in french]), grid_err, grid_ph, grid_spk, counts)
        base_boot = saa_family("lpr", saa_picks)
        entry[f"saa_{name}"] = {}
        for kind in saa:
            e = {k: round(float(v[0]), 4) for k, v in saa_family(kind, np.ones((1, len(french)))).items()}
            if kind != "lpr":
                boot = saa_family(kind, saa_picks)
                for f in boot:
                    e[f"{f}_diff"] = interval(boot[f] - base_boot[f])
            entry[f"saa_{name}"][kind] = e
    report["models"][model] = entry
    print(model, json.dumps({k: v for k, v in entry.items() if k != "learned_phones"}, ensure_ascii=False), flush=True)
(out / "saa" / f"learned{os.environ.get('OUT_TAG', '')}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False),
                                                                          encoding="utf8")
