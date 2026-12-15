"""Hand-labelled speech in the app's recipe (METHODOLOGY.md §4.58): the readout of k-synthtimit-cl11-s0 (the app's recipe with
TIMIT TRAIN and its hand labels replayed for a quarter of each epoch's audio) against the app's k-synth-cl11-s0 and the base.

The 972 learners and L2-ARCTIC are second_opinion.py's own (the paper's score, the phone-stratified AUC, its 2 000 draws of
speakers and words or prompts, the same draws for every recognizer), and so is the « written » share: where a learner errs,
how often a recognizer's best path writes the dictionary phone. The AUC of every draw and the written share's draws are computed
on the GPU (gpu_bootstrap.py); the scores come from second_opinion.py's cache (the new run's were cached by its first reading).
The written draws are taken first after import, as second_opinion.py does, so that the base's values equal its own.
SynthAnglish: asked errors flagged at 5 % of the British voices' error-free sounds, read from the bench's report with its rows kept
(KEEP_ROWS=1), the difference between two recognizers resampled over voices, then changes within a voice, the same draws for both.
British validation PER: each run's best_val_per in its training log.

Usage (run.sh, GPU): python paper/timit_replay_eval.py /data /out <results> <scores cache> <bench report tag> [--check]
Writes <results>/timit-replay.json. --check: only compares the GPU AUC with saa_common.Strata on the CPU, L2-ARCTIC, the app and
the new run, the first 200 draws.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "core")); sys.path.insert(1, str(Path(__file__).resolve().parent))
CHECK = "--check" in sys.argv
sys.argv = [a for a in sys.argv if a != "--check"]
TAG = sys.argv.pop(5)  # second_opinion reads /data /out <results> <cache> from sys.argv
import second_opinion as so  # noqa: E402
from gpu_bootstrap import StrataGPU, align_many  # noqa: E402

APP, NEW = "k-synth-cl11-s0", "k-synthtimit-cl11-s0"
RUNS = {"base": "base", "app": APP, "timit replay": NEW}
DIFF = [("timit replay", "app"), ("timit replay", "base"), ("app", "base")]
TESTS = {"972 learners": "others, reliable", "L2-ARCTIC (24)": "L2-ARCTIC, all"}


def factors(test):
    """second_opinion.py's draws of a test as gpu_bootstrap factors: (counts per draw, unit of each sound) for its two resampled units."""
    f = test["weight"]
    c = dict(zip(f.__code__.co_freevars, (x.cell_contents for x in f.__closure__)))
    first, second = (c["spk"], c["w"]) if "spk" in c else (c["si"], c["ti"])
    return [(np.stack([d[0] for d in c["d"]]), first), (np.stack([d[1] for d in c["d"]]), second)]


def written(heard, at_heard, read):
    """second_opinion.written_one for every learner, its alignments made on the GPU: people x (wrong, wrong and the dictionary phone
    written, wrong and the phone heard written) x places."""
    canon, out = so.canon, []
    for h, hs, r, rs in zip(at_heard, heard, align_many(canon, read), read):
        wrong = np.array([h[i] is None or hs[h[i]] != canon[i] for i in range(len(canon))])
        expected = np.array([r[i] is not None and rs[r[i]] == canon[i] for i in range(len(canon))])
        true = np.array([(h[i] is None and r[i] is None) or (h[i] is not None and r[i] is not None and hs[h[i]] == rs[r[i]]) for i in range(len(canon))])
        out.append(np.stack([wrong, wrong & expected, wrong & true]))
    return np.array(out)


def bench_difference(rows_a, rows_b, draws=2000):
    """Asked errors flagged, a - b, over the changes both read: voices resampled, then changes within a voice."""
    b = {c: f for c, _, f in rows_b}
    by = defaultdict(list)
    for c, voice, f in rows_a:
        if c in b:
            by[voice].append((f, b[c]))
    voices = sorted(by); arr = [np.array(by[v], float) for v in voices]
    every = np.concatenate(arr); rng = np.random.default_rng(0); boot = []
    for _ in range(draws):
        x = np.concatenate([arr[i][rng.integers(0, len(arr[i]), len(arr[i]))] for i in rng.integers(0, len(voices), len(voices))])
        boot.append(x[:, 0].mean() - x[:, 1].mean())
    return so.q(np.r_[every[:, 0].mean() - every[:, 1].mean(), boot]) + [len(every)]


def check(S):
    """GPU against saa_common.Strata on one small case: L2-ARCTIC, the app and the new run, the first 200 draws."""
    T, n = so.TESTS["L2-ARCTIC, all"], 200
    gpu, cpu = {}, {}
    for r in (APP, NEW):
        s = T["pick"](S[r][T["corpus"]])[:, 0]
        cpu[r] = np.array([so.Strata(s, T["err"], T["phone"]).auc(T["weight"](j)) for j in range(n)])
        gpu[r] = StrataGPU(s, T["err"], T["phone"]).auc([(c[:n], u) for c, u in factors(T)])
    d_cpu, d_gpu = cpu[NEW] - cpu[APP], gpu[NEW] - gpu[APP]
    print(json.dumps({"largest difference of a draw's AUC": {r: float(np.abs(cpu[r] - gpu[r]).max()) for r in cpu},
                      "point estimates (draw 0), CPU and GPU": {r: [float(cpu[r][0]), float(gpu[r][0])] for r in cpu},
                      "new - app over 199 draws, CPU": so.q(d_cpu), "new - app over 199 draws, GPU": so.q(d_gpu)}, indent=1), flush=True)


def main():
    S, texts = {}, {}
    for r in RUNS.values():
        S[r], texts[r] = so.load(r, None)  # all cached: nothing is scored again
    d = [(np.ones(len(so.new)), np.ones(so.nw))] + [(so.count(len(so.new)), so.count(so.nw)) for _ in range(so.DRAWS)]
    if CHECK:
        return check(S)
    report = {"runs": RUNS, "AUC, paper's score": {}, "minus": {}, "written": {}}
    for tn, t in TESTS.items():
        T = so.TESTS[t]
        A = {a: StrataGPU(T["pick"](S[r][T["corpus"]])[:, 0], T["err"], T["phone"]).auc(factors(T)) for a, r in RUNS.items()}
        report["AUC, paper's score"][tn] = {a: so.q(v) for a, v in A.items()}
        report["minus"][tn] = {f"{a} - {b}": so.q(A[a] - A[b]) for a, b in DIFF}
    # Where the 972 err, the share of places where each run writes the dictionary (canonical) phone, and what was heard.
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
        T = ((people @ X.reshape(len(so.new), -1)).reshape(len(d), 3, len(places)) * words[:, None]).sum(-1).cpu().numpy()  # draws x 3
        W[a] = T[:, 1:] / T[:, :1]
    for a in RUNS:
        report["written"][a] = {k: {"value": so.q(W[a][:, j]), "minus base": so.q(W[a][:, j] - W["base"][:, j]),
                                    "minus app": so.q(W[a][:, j] - W["app"][:, j])} for j, k in enumerate(("expected", "heard"))}
    log = lambda r: [json.loads(x) for x in (so.out / "asr" / "runs" / r / "log.jsonl").read_text(encoding="utf8").splitlines()]
    per = {a: next(x["best_val_per"] for x in log(r) if "best_val_per" in x) for a, r in RUNS.items() if a != "base"}
    report["British validation PER (best_val_per)"] = per
    bench = json.loads((so.out / "saa" / f"{TAG}.json").read_text(encoding="utf8"))
    flagged = lambda r: bench[r]["at 5 % flagged in error-free British takes"]
    report["SynthAnglish"] = {"asked errors flagged": {a: flagged(r)["asked errors flagged"] for a, r in RUNS.items()},
                              "asked errors flagged, French-accented voices": {a: flagged(r)["asked errors flagged, French-accented voices"] for a, r in RUNS.items()},
                              "normal British variants flagged": {a: flagged(r)["normal British variants flagged"] for a, r in RUNS.items()},
                              "writes (all changes)": {a: bench[r]["hears"]["all changes"] for a, r in RUNS.items()},
                              "paired": {a: bench[r]["paired"]["all changes"] for a, r in RUNS.items()},
                              "minus": {f"{a} - {b}": bench_difference(bench[RUNS[a]]["rows"], bench[RUNS[b]]["rows"]) for a, b in DIFF}}
    m, l2 = report["minus"]["972 learners"]["timit replay - app"], report["minus"]["L2-ARCTIC (24)"]["timit replay - app"]
    e = report["written"]["timit replay"]["expected"]["minus app"]
    s = report["SynthAnglish"]["minus"]["timit replay - app"]
    report["predictions"] = {
        "1: timit replay - app >= +0.01 on the 972, interval above zero; point estimate positive on L2-ARCTIC": m[0] >= 0.01 and m[1] > 0 and l2[0] > 0,
        "2: where the 972 err, it writes the dictionary phone less often than the app": e[0] < 0,
        "3: British validation PER at most 1 point (absolute) worse than the app's": per["timit replay"] - per["app"] <= 0.01,
        "4: SynthAnglish, asked errors flagged at least the app's, within 0.02": s[0] >= -0.02}
    # The base must give second_opinion.json's own numbers.
    old = json.loads((Path(__file__).resolve().parent / "results" / "second_opinion.json").read_text(encoding="utf8"))
    report["check against second_opinion.json"] = {
        "AUC base, 972": [report["AUC, paper's score"]["972 learners"]["base"], old["AUC"]["others, reliable"]["with blank"]["base"]],
        "AUC base, L2-ARCTIC": [report["AUC, paper's score"]["L2-ARCTIC (24)"]["base"], old["AUC"]["L2-ARCTIC, all"]["with blank"]["base"]],
        "written expected, base": [report["written"]["base"]["expected"]["value"], old["written"]["others, reliable"]["base"]["expected"]["value"]]}
    (so.results / "timit-replay.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
