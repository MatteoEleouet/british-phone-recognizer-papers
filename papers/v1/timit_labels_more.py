"""Two exploratory additions to the readout of §4.57 (TIMIT, dictionary labels against hand labels), chosen after its results at
a referee's request; written into timit-labels.json beside the readout, which they leave as it is. On the GPU (gpu_bootstrap.py).

1. « r-coloured vowels left out ». The dictionary run's vocabulary keeps eSpeak NG en-us's r-coloured vowels as single symbols
   (ɑːɹ, ɔːɹ, ɛɹ, …), while the hand run's table writes a vowel then ɹ. The readout sums posteriors by broad phone
   (saa_common.merged), and broad("ɔːɹ") is not broad("ɔː"): at a British vowel written before an r, the dictionary run's own
   symbol for that vowel is not counted as it. The notation, not only the content of the labels, can then lower the dictionary
   run. The 972 learners' comparison is repeated without every vowel unit of a word whose eSpeak en-us reading holds one of the
   dictionary vocabulary's r-coloured symbols that the hand vocabulary lacks, on the same draws of speakers and words.
2. « weights ». The base averaged with each run under every weight λ of the run, as weights.py (the paper's Figure « weights »)
   does for the controls and the TIMIT recognizer: s = (1 − λ) s_base + λ s_run, each λ against λ = 0, the same draws.

A first version computed both on the CPU (2 processes); this one gives the same numbers on CUDA (compared in its output).
Usage (timit_labels_more.sh, through run.sh): python paper/timit_labels_more.py /data /out <results> <scores cache>
Writes <results>/timit-labels.json: the paper's timit-labels.json with the two blocks.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "core")); sys.path.insert(1, str(Path(__file__).resolve().parent))
import second_opinion as so  # noqa: E402  (reads /data /out <results> <cache> from sys.argv)
from gpu_bootstrap import StrataGPU  # noqa: E402
from saa_common import PARAGRAPH, broad, segs  # noqa: E402


def factors(test):
    """second_opinion.py's draws of a test as gpu_bootstrap factors (as timit_replay_eval.py)."""
    f = test["weight"]
    c = dict(zip(f.__code__.co_freevars, (x.cell_contents for x in f.__closure__)))
    first, second = (c["spk"], c["w"]) if "spk" in c else (c["si"], c["ti"])
    return [(np.stack([d[0] for d in c["d"]]), first), (np.stack([d[1] for d in c["d"]]), second)]


DICT, HAND, TIMIT = "x-xlsr-timitdict-s0", "x-xlsr-timithand-s0", "timit-xlsr"
NAME = {"base": "base", DICT: "dictionary", HAND: "hand", TIMIT: "timit"}
VOWEL = set("aeiouyɑɒɔəɛɜɪʊʌæɐɚɝɨʉᵻ")
PAPER = Path(__file__).resolve().parent / "results"
WTESTS = {"new learners": "others, reliable", "L2-ARCTIC": "L2-ARCTIC, all"}


def espeak(word):
    said = subprocess.run(["espeak-ng", "-q", "-v", "en-us", "--ipa", "--sep= ", word], capture_output=True, text=True).stdout
    return [t.replace("ˈ", "").replace("ˌ", "").replace("-", "") for t in said.replace("\n", " ").split(" ") if t.strip("ˈˌ-")]


def main():
    S = {r: so.load(r, None)[0] for r in NAME}  # all cached
    paper = json.loads((PAPER / "timit-labels.json").read_text(encoding="utf8"))
    lambdas = json.loads((PAPER / "weights.json").read_text(encoding="utf8"))["lambdas"]
    best_timit = {t: json.loads((PAPER / "weights.json").read_text(encoding="utf8"))[t]["TIMIT"]["best lambda"] for t in WTESTS}
    vocab = {r: json.loads((so.out / "logits" / r / "vocab.json").read_text(encoding="utf8"))["vocab"] for r in (DICT, HAND)}
    compound = sorted(t for t in vocab[DICT] if t not in vocab[HAND] and len(segs(t)) > 1 and (any(c in t for c in "ɹɚ") or t.endswith("ə")))
    words = [w.strip(".,:;").lower() for w in PARAGRAPH.split()]
    marked = [any(t in compound for t in espeak(w)) for w in words]
    out = np.array([marked[so.unit_word[k]] and any(c in VOWEL for c in broad(u)) for k, u in enumerate(so.units)])
    T = so.TESTS["others, reliable"]; n = T["speakers"]; keep = np.tile(so.SETS["reliable"] & (so.unit_w >= 0), n)
    assert keep.sum() == len(T["err"]), "the main test's units are not those of SETS['reliable']"
    sub = ~np.tile(out, n)[keep]; F = [(c, u[sub]) for c, u in factors(T)]
    pick = lambda r: np.mean([T["pick"](S[x][T["corpus"]])[:, 0] for x in r.split("+")], 0)[sub]
    arms = {"base": "base", "dictionary": DICT, "hand": HAND, "base + dictionary": f"base+{DICT}", "base + hand": f"base+{HAND}", "base + timit": f"base+{TIMIT}"}
    A = {a: StrataGPU(pick(r), T["err"][sub], T["phone"][sub]).auc(F) for a, r in arms.items()}
    diffs = [("dictionary", "base"), ("hand", "base"), ("base + dictionary", "base"), ("base + hand", "base"), ("base + hand", "base + dictionary"), ("base + timit", "base + hand")]
    e = T["err"]
    r_report = {"chosen after the results": True, "symbols": compound, "words": sorted({w for w, m in zip(words, marked) if m}),
                "units left out of the paragraph": int(out[so.SETS["reliable"] & (so.unit_w >= 0)].sum()),
                "units, all learners": [int(sub.sum()), int(len(sub))], "errors, all learners": [int(e[sub].sum()), int(e.sum())],
                "AUC": {a: so.q(v) for a, v in A.items()}, "minus": {f"{a} - {b}": so.q(A[a] - A[b]) for a, b in diffs}}
    V = {}
    for t, name in WTESTS.items():
        W = so.TESTS[name]; Fw = factors(W)
        for r in (DICT, HAND, TIMIT):
            a, b = (W["pick"](S[x][W["corpus"]])[:, 0] for x in ("base", r))
            for lam in (lambdas if r != TIMIT else [best_timit[t]]):
                s = np.where(np.isnan(a) | np.isnan(b), np.nan, (1 - lam) * a + lam * np.nan_to_num(b))
                V[t, r, lam] = StrataGPU(s, W["err"], W["phone"]).auc(Fw)
    w_report = {"chosen after the results": True, "lambdas": lambdas}
    for t in WTESTS:
        for r in (DICT, HAND):
            zero = V[t, r, 0.0]; rows = [so.q(V[t, r, lam] - zero) for lam in lambdas]; best = int(np.argmax([x[0] for x in rows]))
            w_report.setdefault(t, {})[NAME[r]] = {"minus lambda 0": rows, "best lambda": lambdas[best], "at the best lambda": rows[best],
                                                   "lambdas whose interval is above zero": [lam for lam, x in zip(lambdas, rows) if x[1] > 0],
                                                   "TIMIT at its best lambda minus this run at its best": so.q(V[t, TIMIT, best_timit[t]] - V[t, r, lambdas[best]])}
        h, d = (w_report[t][k]["best lambda"] for k in ("hand", "dictionary"))
        w_report[t]["hand at its best minus dictionary at its best"] = so.q(V[t, HAND, h] - V[t, DICT, d])
    for t, tn in (("new learners", "972 learners"), ("L2-ARCTIC", "L2-ARCTIC (24)")):  # λ = 0.5 is the readout's equal weight
        for k in ("dictionary", "hand"):
            a, b = w_report[t][k]["minus lambda 0"][10], paper["minus"][tn]["paper's score"][f"base + {k} - base"]
            assert max(abs(x - y) for x, y in zip(a, b)) < 1e-6, (t, k, a, b)
    # Against the first version, computed on the CPU (saa_common.Strata), when it is there.
    cpu = {"r": paper.get("r-coloured vowels left out, 972 learners (exploratory)"), "w": paper.get("weights (exploratory)")}
    if cpu["r"] and cpu["w"]:
        r_diff = max(abs(x - y) for k in r_report["minus"] for x, y in zip(r_report["minus"][k], cpu["r"]["minus"][k]))
        w_diff = max(abs(x - y) for t in WTESTS for k in ("dictionary", "hand") for row, old in zip(w_report[t][k]["minus lambda 0"], cpu["w"][t][k]["minus lambda 0"])
                     for x, y in zip(row, old))
        print(json.dumps({"largest difference against the CPU version": {"r-coloured": r_diff, "weights": w_diff}}), flush=True)
    paper["r-coloured vowels left out, 972 learners (exploratory)"] = r_report
    paper["weights (exploratory)"] = w_report
    (so.results / "timit-labels.json").write_text(json.dumps(paper, indent=1, ensure_ascii=False), encoding="utf8")
    print(json.dumps({"r": r_report["minus"], "w": {t: {k: w_report[t][k]["at the best lambda"] for k in ("dictionary", "hand")} for t in WTESTS}},
                     ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
