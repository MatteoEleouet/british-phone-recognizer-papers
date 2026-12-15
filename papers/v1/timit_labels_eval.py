# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: through second_opinion.py's GPU functions (scores, StrataGPU AUCs, align_many, the written sums on CUDA); reproduces timit-labels.json's own keys bit for bit.
"""Same audio, other labels (METHODOLOGY.md §4.57): the readout of x-xlsr-timitdict-s0 (TIMIT TRAIN, eSpeak NG en-us labels) and
x-xlsr-timithand-s0 (the same utterances, TIMIT's hand labels), beside the base and the public TIMIT recognizer.

Everything is second_opinion.py's own: scores of a sound (the paper's score, without the blank, two recognizers averaged by rank),
two recognizers averaged score by score with equal weights, the test sets (the 972 new learners' reliable places, the 24
L2-ARCTIC learners), the phone-stratified AUC and its 2 000 draws of speakers and words or prompts, and the « written » share:
where a learner errs, how often a recognizer's best path writes the dictionary phone (prediction 4). The written draws are taken
first after import, as second_opinion.py does, so that the base's and the TIMIT recognizer's values equal its own.

On the GPU, through second_opinion.py's functions: scoring a run read for the first time, every draw's AUC, the alignments and the
sums over draws of the written share.

Usage (timit_labels_eval.sh): RESULTS_DIR=<results> CACHE_DIR=<scores cache> ./run.sh paper/timit_labels_eval.py /results /cache
Writes <results>/timit-labels.json.
"""
import json

import numpy as np

import second_opinion as so  # noqa: E402  (reads /data /out <results> <cache> from sys.argv)

DICT, HAND = "x-xlsr-timitdict-s0", "x-xlsr-timithand-s0"
RUNS = {"base": "base", "timit": "timit-xlsr", "dictionary": DICT, "hand": HAND}
ARMS = {**{a: r for a, r in RUNS.items()}, **{f"base + {a}": f"base+{r}" for a, r in RUNS.items() if a != "base"}}
DIFF = [(a, "base") for a in ARMS if a != "base"] + [("base + hand", "base + dictionary"), ("hand", "dictionary"), ("base + timit", "base + hand"),
                                                     ("base + timit", "base + dictionary"), ("timit", "hand")]
TESTS = {"972 learners": "others, reliable", "L2-ARCTIC (24)": "L2-ARCTIC, all"}
SCORES = {"paper's score": 0, "without blank": 1, "ranks averaged": 3}


def main():
    S, texts = {}, {}
    for r in RUNS.values():
        S[r], texts[r] = so.load(r)
    so.S = S  # so.series reads its module's S
    d = [(np.ones(len(so.new)), np.ones(so.nw))] + [(so.count(len(so.new)), so.count(so.nw)) for _ in range(so.DRAWS)]
    jobs = [(t, i, r) for t in TESTS.values() for i in SCORES.values() for r in ARMS.values() if i < 3 or r == "base" or "+" in r]
    V = {j: so.series(j) for j in jobs}
    report = {"runs": RUNS, "AUC": {}, "minus": {}, "written": {}}
    for tn, t in TESTS.items():
        for sn, i in SCORES.items():
            A = {a: V[t, i, r][:, 0] for a, r in ARMS.items() if (t, i, r) in V}
            report["AUC"].setdefault(tn, {})[sn] = {a: so.q(v) for a, v in A.items()}
            report["minus"].setdefault(tn, {})[sn] = {f"{a} - {b}": so.q(A[a] - A[b]) for a, b in DIFF if a in A and b in A}
    # Where the 972 err, the share of places where each run writes the dictionary (canonical) phone, and what was heard.
    places = so.PLACES["reliable"]; W = {}
    at_heard = so.align_many(so.canon, [so.segs(so.others[s]["transcript"]) for s in so.new])
    for a, r in RUNS.items():
        X = so.written_many([so.others[s]["transcript"] for s in so.new], [texts[r][s] for s in so.new], at_heard)
        W[a] = so.written_shares(X, d, places)
    for a in RUNS:
        report["written"][a] = {k: {"value": so.q(W[a][:, j]), "minus base": so.q(W[a][:, j] - W["base"][:, j]),
                                    "minus hand": so.q(W[a][:, j] - W["hand"][:, j])} for j, k in enumerate(("expected", "heard"))}
    m, l2 = report["minus"]["972 learners"]["paper's score"], report["minus"]["L2-ARCTIC (24)"]["paper's score"]
    hand, dic, pair = m["base + hand - base"], m["base + dictionary - base"], m["base + hand - base + dictionary"]
    e = report["written"]["dictionary"]["expected"]["minus hand"]
    report["predictions"] = {
        "1: base + hand - base >= +0.013 on the 972, interval above zero": hand[0] >= 0.013 and hand[1] > 0,
        "2: base + dictionary - base < half of base + hand - base on the 972": dic[0] < hand[0] / 2,
        "3: (base + hand) - (base + dictionary) above zero on the 972 with its interval, positive on L2-ARCTIC": pair[1] > 0 and l2["base + hand - base + dictionary"][0] > 0,
        "4: where the 972 err, the dictionary run writes the dictionary phone more often than the hand run": e[0] > 0}
    # The base and the TIMIT recognizer must give second_opinion.json's own numbers.
    old = json.loads((so.results / "second_opinion.json").read_text(encoding="utf8"))
    report["check against second_opinion.json"] = {
        "base + timit - base, 972": [m["base + timit - base"], old["minus"]["others, reliable"]["with blank"]["base + timit - base"]],
        "written expected, base": [report["written"]["base"]["expected"]["value"], old["written"]["others, reliable"]["base"]["expected"]["value"]],
        "written expected, timit": [report["written"]["timit"]["expected"]["value"], old["written"]["others, reliable"]["timit"]["expected"]["value"]]}
    (so.results / "timit-labels.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
    print(json.dumps({k: report[k] for k in ("minus", "written", "predictions", "check against second_opinion.json")}, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
