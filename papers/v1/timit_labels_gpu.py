"""The readout of §4.57 (TIMIT, dictionary labels against hand labels) on the GPU, for any seed of the two recipes (§4.59: seed 1).

timit_labels_eval.py ported to gpu_bootstrap.py: the same recognizers, test sets, scores (the paper's, without the blank, two
recognizers averaged by rank), the same 2 000 draws of speakers and words or prompts (second_opinion.py's, taken at its import), and
the same « written » share, whose draws are taken right after the runs are loaded, as there. Only the AUC of every draw and the
alignments of the written share run on CUDA. Scoring a run not yet in the cache (its first reading) is second_opinion.load's, on two
processes.

Usage (timit_labels_gpu.sh, through run.sh): python paper/timit_labels_gpu.py /data /out <results> <scores cache> <seed>
Seed 0 writes <results>/timit-labels-gpu-s0.json, to be compared with timit-labels.json (the CPU readout): the GPU check. Another seed
writes <results>/timit-labels.json: the paper's timit-labels.json with its readout under « seed <n> » and §4.59's predictions.
"""
import json
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # the CPU part (scoring a new run): two threads at most
    os.environ.setdefault(v, "1")
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "core")); sys.path.insert(1, str(Path(__file__).resolve().parent))
SEED = int(sys.argv.pop(5))  # second_opinion reads /data /out <results> <cache> from sys.argv
import second_opinion as so  # noqa: E402
from gpu_bootstrap import StrataGPU, align_many  # noqa: E402

DICT, HAND = f"x-xlsr-timitdict-s{SEED}", f"x-xlsr-timithand-s{SEED}"
RUNS = {"base": "base", "timit": "timit-xlsr", "dictionary": DICT, "hand": HAND}
ARMS = {**RUNS, **{f"base + {a}": f"base+{r}" for a, r in RUNS.items() if a != "base"}}
DIFF = [(a, "base") for a in ARMS if a != "base"] + [("base + hand", "base + dictionary"), ("hand", "dictionary"), ("base + timit", "base + hand"),
                                                     ("base + timit", "base + dictionary"), ("timit", "hand")]
TESTS = {"972 learners": "others, reliable", "L2-ARCTIC (24)": "L2-ARCTIC, all"}
SCORES = {"paper's score": 0, "without blank": 1, "ranks averaged": 3}
PAPER = Path(__file__).resolve().parent / "results"


def factors(test):
    """second_opinion.py's draws of a test as gpu_bootstrap factors (as timit_replay_eval.py)."""
    f = test["weight"]
    c = dict(zip(f.__code__.co_freevars, (x.cell_contents for x in f.__closure__)))
    first, second = (c["spk"], c["w"]) if "spk" in c else (c["si"], c["ti"])
    return [(np.stack([d[0] for d in c["d"]]), first), (np.stack([d[1] for d in c["d"]]), second)]


def score(S, T, run, i):
    """so.series's score of a run or a pair on a test (i: 0, 1 the two ratios, 3 the first averaged by rank)."""
    parts = [T["pick"](S[r][T["corpus"]])[:, i % 3] for r in run.split("+")]
    return np.mean([rankdata(x) for x in parts] if i == 3 else parts, 0)


def written(heard, at_heard, read):
    """second_opinion.written_one for every learner, the alignments on the GPU (as timit_replay_eval.py)."""
    canon, out = so.canon, []
    for h, hs, r, rs in zip(at_heard, heard, align_many(canon, read), read):
        wrong = np.array([h[i] is None or hs[h[i]] != canon[i] for i in range(len(canon))])
        expected = np.array([r[i] is not None and rs[r[i]] == canon[i] for i in range(len(canon))])
        true = np.array([(h[i] is None and r[i] is None) or (h[i] is not None and r[i] is not None and hs[h[i]] == rs[r[i]]) for i in range(len(canon))])
        out.append(np.stack([wrong, wrong & expected, wrong & true]))
    return np.array(out)


def main():
    S, texts = {}, {}
    with Pool(2) as pool:
        for r in RUNS.values():
            S[r], texts[r] = so.load(r, pool)
    d = [(np.ones(len(so.new)), np.ones(so.nw))] + [(so.count(len(so.new)), so.count(so.nw)) for _ in range(so.DRAWS)]
    report = {"runs": RUNS, "AUC": {}, "minus": {}, "written": {}}
    for tn, t in TESTS.items():
        T = so.TESTS[t]; F = factors(T)
        for sn, i in SCORES.items():
            A = {a: StrataGPU(score(S, T, r, i), T["err"], T["phone"]).auc(F) for a, r in ARMS.items() if i < 3 or r == "base" or "+" in r}
            report["AUC"].setdefault(tn, {})[sn] = {a: so.q(v) for a, v in A.items()}
            report["minus"].setdefault(tn, {})[sn] = {f"{a} - {b}": so.q(A[a] - A[b]) for a, b in DIFF if a in A and b in A}
    places = so.PLACES["reliable"]
    people = torch.tensor(np.stack([x for x, _ in d]), dtype=torch.float64, device="cuda")
    words = torch.tensor(np.stack([np.where(so.seg_w[places] >= 0, b[np.maximum(so.seg_w[places], 0)], 0.0) for _, b in d]), dtype=torch.float64, device="cuda")
    W, heard = {}, [so.segs(so.others[s]["transcript"]) for s in so.new]
    at_heard = align_many(so.canon, heard)
    for a, r in RUNS.items():
        X = written(heard, at_heard, [so.segs(texts[r][s]) for s in so.new])
        for k in range(3):  # second_opinion.written_one on the CPU, for a few learners
            assert np.array_equal(X[k], so.written_one((so.others[so.new[k]]["transcript"], texts[r][so.new[k]]))), (a, k)
        X = torch.tensor(X.astype(float)[:, :, places], device="cuda")
        T = ((people @ X.reshape(len(so.new), -1)).reshape(len(d), 3, len(places)) * words[:, None]).sum(-1).cpu().numpy()
        W[a] = T[:, 1:] / T[:, :1]
    for a in RUNS:
        report["written"][a] = {k: {"value": so.q(W[a][:, j]), "minus base": so.q(W[a][:, j] - W["base"][:, j]),
                                    "minus hand": so.q(W[a][:, j] - W["hand"][:, j])} for j, k in enumerate(("expected", "heard"))}
    m, l2 = report["minus"]["972 learners"]["paper's score"], report["minus"]["L2-ARCTIC (24)"]["paper's score"]
    pair, e = m["base + hand - base + dictionary"], report["written"]["dictionary"]["expected"]["minus hand"]
    paper = json.loads((PAPER / "timit-labels.json").read_text(encoding="utf8"))
    if SEED == 0:  # the GPU check: the CPU readout's own numbers
        diff = max(abs(x - y) for kind in ("AUC", "minus") for tn in TESTS for sn in SCORES for k, v in report[kind][tn][sn].items()
                   for x, y in zip(v, paper[kind][tn][sn][k]))
        wdiff = max(abs(x - y) for a in RUNS for k in ("expected", "heard") for x, y in zip(report["written"][a][k]["value"], paper["written"][a][k]["value"]))
        report["check against timit-labels.json (CPU)"] = {"largest difference, AUC and differences": diff, "largest difference, written": wdiff}
        (so.results / "timit-labels-gpu-s0.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
        print(json.dumps(report["check against timit-labels.json (CPU)"]), flush=True)
        return
    report["predictions (METHODOLOGY.md §4.59)"] = {
        "1: (base + hand) - (base + dictionary) above zero on the 972 with its interval, positive on L2-ARCTIC": pair[1] > 0 and l2["base + hand - base + dictionary"][0] > 0,
        "2: where the 972 err, the dictionary run writes the dictionary phone more often than the hand run": e[0] > 0}
    paper[f"seed {SEED}"] = report
    (so.results / "timit-labels.json").write_text(json.dumps(paper, indent=1, ensure_ascii=False), encoding="utf8")
    print(json.dumps({k: report[k] for k in ("minus", "written", "predictions (METHODOLOGY.md §4.59)")}, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
