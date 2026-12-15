"""Is the pair one distribution? (METHODOLOGY.md §4.60, the check written before the protocol.) The pair of §4.53 is the mean of
two recognizers' scores: the limited run read with its limit and the free run `k-synth-cl11-s0`. If a score were a function of
posterior ratios alone, read on shared frames, that mean would equal the score of their log-linear pool (the normalised
geometric mean of the two posteriors: its normaliser cancels in a ratio). The paper's score is not quite that: each recognizer is
aligned on its own posteriors, and the best competitor is taken in each one apart (the mean of two maxima is not the maximum of
the mean). Measured here, on GPU, for a slice of the 972 learners (the first 100 in sorted order):
- the vocabularies and the frame counts of the two recognizers on every recording;
- the GPU score against the CPU scores cached by window_eval.py, for each recognizer (gpu_score.py's own check);
- the pair (mean of the two scores) against: (a) the pool scored as one recognizer, pooled over the full vocabulary and then
  merged by broad phone (what a student matching the pool over its own outputs gives); (b) the pool of the merged posteriors;
  (c) the two recognizers scored on the pool's alignment and averaged (separates the alignment from the maximum);
  largest and typical differences on the reliable units, correlation, and the share of units whose two scores differ by more
  than 0.1 nat; (d) the arithmetic mean of the posteriors, the fusion Kurata and Audhkhasi (2019) distil from, for comparison;
- how often the two recognizers' spikes (frames whose most probable symbol is not blank) fall on the same frame, and, for
  comparison, how often those of round 9's two recognizers (the base and KoelLabs', whose frame-level fusion failed) do.
No AUC is computed here.

Usage (run.sh): python distill_identity.py /data /out
Writes <out>/saa/distill-identity.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.argv = sys.argv[:3]
from core_eval import SETS, data, out, units  # noqa: E402
from gpu_score import log_post, pool, raw_logits, score, vocab_and_merger  # noqa: E402

FREE, LIMITED = "k-synth-cl11-s0", "k-synth-a3m-cl11-s0@a3-9-16"
N = 100


def main():
    others = json.loads((out / "saa-others" / "speakers.json").read_text(encoding="utf8"))
    ids = sorted(others)[:N]
    va, ba, ma = vocab_and_merger(data, out, FREE)
    vb, bb, _ = vocab_and_merger(data, out, LIMITED)
    report = {"slice": f"first {N} of the 972 (sorted)", "same vocabulary": va == vb and ba == bb}
    full, merged_ = {FREE: [], LIMITED: []}, {FREE: [], LIMITED: []}
    shapes = []
    for s in ids:
        a, b = (raw_logits(out / "logits" / r / "saa-others" / f"{s}.bin") for r in (FREE, LIMITED))
        shapes.append((a.shape, b.shape))
        for r, x in ((FREE, a), (LIMITED, b)):
            lp = log_post(x); full[r].append(lp); merged_[r].append(ma(lp))
    report["same frames and outputs on every recording"] = all(x == y for x, y in shapes)
    report["outputs per frame"] = int(shapes[0][0][1])
    report["merged symbols (blank included)"] = int(merged_[FREE][0].shape[1])
    readings = [units] * N
    names = ma.names
    one = {r: np.array(score(merged_[r], readings, names)[0]) for r in (FREE, LIMITED)}  # N x units x 2
    reliable = SETS["reliable"]
    cpu = {r: np.load(out / "saa-others" / "scores" / f"{r}.npy")[:N] for r in (FREE, LIMITED)}
    report["GPU score against the cached CPU score (with blank), largest difference"] = {
        r: float(np.nanmax(np.abs(one[r][..., 0] - cpu[r]))) for r in cpu}
    report["GPU score against the cached CPU score, units unscored in one only"] = {
        r: int((np.isnan(one[r][..., 0]) != np.isnan(cpu[r])).sum()) for r in cpu}
    pair = (one[FREE] + one[LIMITED]) / 2
    pooled_full = [ma(pool(x, y)) for x, y in zip(full[FREE], full[LIMITED])]
    pooled_merged = [pool(x, y) for x, y in zip(merged_[FREE], merged_[LIMITED])]
    variants = {"(a) pool over the full vocabulary, then merged": np.array(score(pooled_full, readings, names)[0]),
                "(b) pool of the merged posteriors": np.array(score(pooled_merged, readings, names)[0])}
    on_pool = score(pooled_full, readings, names, scored=[merged_[FREE], merged_[LIMITED]])
    variants["(c) the two recognizers on the pool's alignment, averaged"] = (np.array(on_pool[0]) + np.array(on_pool[1])) / 2
    mixture = [ma(torch.logaddexp(x, y) - np.log(2)) for x, y in zip(full[FREE], full[LIMITED])]
    variants["(d) arithmetic mean of the posteriors (Kurata and Audhkhasi's fusion), then merged"] = np.array(score(mixture, readings, names)[0])
    # Spikes (Kurata and Audhkhasi 2019, coverage ratio): frames where the free run's most probable symbol is not blank, and the
    # share of them where the limited run's is not blank either, and the same symbol.
    spikes = sum(int((x.argmax(1) != 0).sum()) for x in merged_[FREE])
    shared = sum(int(((x.argmax(1) != 0) & (y.argmax(1) != 0)).sum()) for x, y in zip(merged_[FREE], merged_[LIMITED]))
    same = sum(int(((x.argmax(1) != 0) & (x.argmax(1) == y.argmax(1))).sum()) for x, y in zip(merged_[FREE], merged_[LIMITED]))
    report["spikes of the free run also a spike of the limited run (share)"] = round(shared / spikes, 4)
    report["spikes of the free run where the limited run's spike is the same symbol (share)"] = round(same / spikes, 4)
    # For comparison, round 9's two recognizers (KoelLabs' and the base, whose frame-level fusion lost round 8's gain), on the same
    # recordings: the share of the base's spikes that are spikes of KoelLabs' too, and the other way round.
    from saa_common import recognizer_vocab
    kb = recognizer_vocab(data, out, "koel")[1]
    both = base_spikes = koel_spikes = 0
    for s in ids:
        x = raw_logits(out / "logits" / "base" / "saa-others" / f"{s}.bin").argmax(1) != ba
        y = raw_logits(out / "logits" / "koel" / "saa-others" / f"{s}.bin").argmax(1) != kb
        n = min(len(x), len(y)); both += int((x[:n] & y[:n]).sum()); base_spikes += int(x[:n].sum()); koel_spikes += int(y[:n].sum())
    report["round 9's pair (base and KoelLabs): spikes of the base also a spike of KoelLabs (share)"] = round(both / base_spikes, 4)
    report["round 9's pair: spikes of KoelLabs also a spike of the base (share)"] = round(both / koel_spikes, 4)
    report["the limited run's spikes also a spike of the free run (share)"] = round(shared / sum(int((y.argmax(1) != 0).sum()) for y in merged_[LIMITED]), 4)
    report["against the pair (mean of the two scores), reliable units"] = {}
    for name, v in variants.items():
        row = {}
        for j, kind in enumerate(("with blank (the paper's score)", "without blank")):
            x, y = pair[:, reliable, j].ravel(), v[:, reliable, j].ravel()
            ok = ~np.isnan(x) & ~np.isnan(y)
            d = np.abs(x[ok] - y[ok])
            row[kind] = {"largest difference": round(float(d.max()), 6), "mean difference": round(float(d.mean()), 6),
                         "99th percentile": round(float(np.percentile(d, 99)), 6), "share above 0.1": round(float((d > 0.1).mean()), 4),
                         "mean signed (variant - pair)": round(float((y[ok] - x[ok]).mean()), 6),
                         "Pearson r": round(float(np.corrcoef(x[ok], y[ok])[0, 1]), 6),
                         "units": int(ok.sum()), "unscored in one only": int((np.isnan(x) != np.isnan(y)).sum())}
        report["against the pair (mean of the two scores), reliable units"][name] = row
    sd = {kind: round(float(np.nanstd(pair[:, reliable, j])), 4) for j, kind in enumerate(("with blank (the paper's score)", "without blank"))}
    report["spread of the pair's score (standard deviation), for scale"] = sd
    (out / "saa" / "distill-identity.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
    print(json.dumps(report, indent=1, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
