# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED (2026-12-14, supervised runs: `test` 1.8e-14 from PyTorch's CTC loss; the report from the cached scores reproduces
# sf.json exactly, CPU 86 % on average).
"""Segmentation-free goodness of pronunciation, GOP-SF-SD (Cao et al., arXiv:2507.16838, eq. 12), on the recognizers'
outputs already computed (METHODOLOGY.md §4.26), with core_eval.py's corpora, AUCs and bootstrap draws.

For each sound of the reading: log P(reading | audio) - log P(reading with this sound replaced by any sound or by
nothing | audio), both summed over every CTC path. Computed for every position at once from the forward and backward
variables of the reading. Broad symbols merged as everywhere (saa_common.merged).

On the GPU: the forward and backward variables of many utterances at once (gpu_score.gop_sf_sd), the merged posteriors
(gpu_score.Merger) and every draw's AUC (gpu_bootstrap.StrataGPU with core_eval.py's factors, ARCHIVE and ARCTIC: the same draws,
the same weights as saa_common.Strata's before). `test` checks the scores against PyTorch's CTC loss (on CUDA), every replacement
enumerated; `check <run>` scores a run again and compares with its cached scores.

Usage (run.sh): python sf_score.py /data /out test | check <run> | <run> …   (the first run is the reference)
Scores cached in <out>/core/sf-<run>.npz; writes <out>/saa/sf.json.
"""
import sys

runs = sys.argv[3:]; sys.argv = sys.argv[:3]
import json

import numpy as np
import torch

from core_eval import ARCHIVE, ARCTIC, L2A, SETS, U, can, data, draws, england, er, french, l_err, l_ph, out, scores, units, utt
from gpu_bootstrap import StrataGPU
from gpu_score import DEV, Merger, gop_sf_sd, log_post, raw_logits
from saa_common import broad, recognizer_vocab, spell


@torch.no_grad()
def test():
    """Against PyTorch's CTC loss on CUDA, every replacement enumerated: random posteriors, readings and sounds."""
    g = torch.Generator(device=DEV).manual_seed(0)
    worst = 0.0
    for trial in range(60):
        T, V, L = int(torch.randint(8, 16, (1,), generator=g, device=DEV)), 6, int(torch.randint(1, 5, (1,), generator=g, device=DEV))
        lp = torch.randn((T, V), generator=g, device=DEV, dtype=torch.float64).mul(2).log_softmax(-1)
        reading = torch.randint(1, V - 1, (L,), generator=g, device=DEV).tolist(); sounds = [1, 2, 3, 4]  # token 5 is no sound

        def loss(s):
            if not s:
                return float(lp[:, 0].sum())
            return -float(torch.nn.functional.ctc_loss(lp[:, None], torch.tensor([s], device=DEV), torch.tensor([T], device=DEV),
                                                       torch.tensor([len(s)], device=DEV), reduction="sum"))
        score = gop_sf_sd([lp], [reading], sounds)[0]
        whole = loss(reading)
        for k in range(L):
            a, b = reading[:k], reading[k + 1:]
            sub = torch.logsumexp(torch.tensor([loss(a + [q] + b) for q in sounds], dtype=torch.float64), 0)
            other = torch.logaddexp(sub, torch.tensor(loss(a + b), dtype=torch.float64))
            worst = max(worst, abs(float(score[k]) - (whole - float(other))))
    print("largest difference from the reference over 60 random cases:", f"{worst:.2e}"); assert worst < 1e-6


def run_scores(run, items, block=32):
    """GOP-SF-SD of every (corpus, uid) of items, averaged over each unit's tokens: one numpy array per item (NaN for a recording
    with no more frames than tokens)."""
    vocab, blank = recognizer_vocab(data, out, run)
    merge = Merger(vocab, blank, (run, len(vocab)))
    own = out / "logits" / f"sf-{run}"  # outputs written again for this score, apart from the other scripts' ones
    sounds = [i for n, i in merge.names.items() if not n.startswith(("<", "[", "|"))]
    result = [None] * len(items)
    for a in range(0, len(items), block):
        idx, lps, flats, owners = [], [], [], []
        for i in range(a, min(a + block, len(items))):
            corpus, uid = items[i]
            lp = merge(log_post(raw_logits((own if own.exists() else out / "logits" / run) / corpus / f"{uid}.bin")))
            tokens = [spell(broad(u), merge.names) for u in (units if corpus == "saa" else can[utt[uid]["utt"]])]
            flat = [t for ts in tokens for t in ts]
            owner = torch.tensor([k for k, ts in enumerate(tokens) for _ in ts], device=DEV)
            if len(lp) <= len(flat):
                result[i] = np.full(len(tokens), np.nan)
                continue
            idx.append(i); lps.append(lp); flats.append(flat); owners.append((owner, len(tokens)))
        for i, g, (owner, n) in zip(idx, gop_sf_sd(lps, flats, sounds) if idx else [], owners):
            s = torch.zeros(n, dtype=torch.float64, device=DEV).index_add_(0, owner, g)
            c = torch.zeros(n, dtype=torch.float64, device=DEV).index_add_(0, owner, torch.ones_like(g))
            result[i] = (s / c).cpu().numpy()
    return result


def compute(run):
    """A run's scores, negated as the paper's (higher = more likely an error): saa (speakers x units) and l2a (positions)."""
    uids = sorted({u for u, _, _ in L2A})
    saa = np.array(run_scores(run, [("saa", s) for s in french + england]))
    by = dict(zip(uids, run_scores(run, [("l2a", u) for u in uids])))
    return {"saa": -saa, "l2a": np.array([-by[u][k] for u, k, _ in L2A])}


if __name__ == "__main__":
    if runs == ["test"]:
        sys.exit(test())
    if runs[:1] == ["check"]:  # score a run again and compare with its cache
        z, new = np.load(out / "core" / f"sf-{runs[1]}.npz"), compute(runs[1])
        for k in ("saa", "l2a"):
            a, b = torch.as_tensor(z[k], device=DEV), torch.as_tensor(new[k], device=DEV)
            same_nan = bool((torch.isnan(a) == torch.isnan(b)).all())
            print(k, "same NaN" if same_nan else "NaN differ", "largest difference", f"{float(torch.nan_to_num(a - b).abs().max()):.2e}", flush=True)
        sys.exit()
    tile = np.tile(U, len(french)); A = {}

    def aucs(saa, l2a):
        st = {n: StrataGPU(np.where(SETS[m], saa, np.nan).ravel(), er.ravel(), tile) for n, m in (("Archive, reliable", "reliable"), ("Archive, contrasts", "contrasts"))}
        return {**{n: s.auc(ARCHIVE) for n, s in st.items()}, "L2-ARCTIC": StrataGPU(l2a, l_err, l_ph).auc(ARCTIC)}
    for run in runs:
        f = out / "core" / f"sf-{run}.npz"
        if not f.exists():
            np.savez(f, **compute(run))
        z = np.load(f); ratio = scores(run)[1]
        A[run] = {"GOP-SF-SD": aucs(z["saa"][: len(french)], z["l2a"]), "ratio": aucs(ratio["saa"][: len(french)], ratio["l2a"])}
        print(run, "scored; unscored sounds", int(np.isnan(z["saa"]).sum() + np.isnan(z["l2a"]).sum()), flush=True)
    q = lambda v: [round(float(v[0]), 4)] + [round(float(x), 4) for x in np.nanpercentile(v[1:], [2.5, 97.5])]
    report = {"AUC": {}, "minus " + runs[0]: {}, "comparisons": {}, "arms": {}}
    # Arms with several seeds: the mean of their runs, the runs resampled within each draw as core_eval.py does.
    G = {}
    for arm in dict.fromkeys(r.rsplit("-s", 1)[0] for r in runs[1:]):
        have = [r for r in runs if r.rsplit("-s", 1)[0] == arm]
        pick = np.array([[int(x * len(have)) for x in d[5][: len(have)]] if d[5] is not None else range(len(have)) for d in draws])
        mean = lambda s, c: np.take_along_axis(np.stack([A[r][s][c] for r in have]), pick.T, 0).mean(0)
        G[arm] = {s: {c: mean(s, c) for c in A[have[0]][s]} for s in A[have[0]]}
        report["arms"][f"{arm} ({len(have)}) - {runs[0]}"] = {s: {c: q(v - A[runs[0]][s][c]) for c, v in G[arm][s].items()} for s in G[arm]}
    for a, b in (("k-neutral-cl11", "k-plain-cl11"), ("k-synth-cl11", "k-neutral-cl11"), ("k-synth-cl11", "k-plain-cl11"), ("k-wide-cl11", "k-neutral-cl11"),
                 ("k-neutral-cl11", "k-head-cl11")):
        if a in G and b in G:
            report["arms"][f"{a} - {b}"] = {s: {c: q(G[a][s][c] - G[b][s][c]) for c in G[a][s]} for s in G[a]}
    for run in runs:
        for s in A[run]:
            report["AUC"].setdefault(run, {})[s] = {c: q(v) for c, v in A[run][s].items()}
            report["minus " + runs[0]].setdefault(run, {})[s] = {c: q(v - A[runs[0]][s][c]) for c, v in A[run][s].items()}
    for a, b in (("k-neutral-cl11-s0", "k-head-cl11-s0"), ("k-plain-cl11-s0", "k-head-cl11-s0"), ("k-neutral-cl11-s0", "k-plain-cl11-s0"),
                 ("k-synth-cl11-s0", "k-neutral-cl11-s0"), ("k-wide-cl11-s0", "k-neutral-cl11-s0")):
        if a in A and b in A:
            report["comparisons"][f"{a} - {b}"] = {s: {c: q(A[a][s][c] - A[b][s][c]) for c in A[a][s]} for s in A[a]}
    # How much of each loss the score changes: (run - reference) with GOP-SF-SD minus the same with the ratio.
    report["change of the loss"] = {run: {c: q((A[run]["GOP-SF-SD"][c] - A[runs[0]]["GOP-SF-SD"][c]) - (A[run]["ratio"][c] - A[runs[0]]["ratio"][c])) for c in A[run]["ratio"]}
                                    for run in runs[1:]}
    (out / "saa" / "sf.json").write_text(json.dumps(report, indent=1), encoding="utf8")
    for name, rows in report.items():
        for run, r in rows.items():
            for s, v in (r.items() if isinstance(next(iter(r.values())), dict) else [("", r)]):
                print(f"{name:26s} {run:36s} {s:10s} " + " | ".join(f"{c} {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]" for c, x in v.items()))
