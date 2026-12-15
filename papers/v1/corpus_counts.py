# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Counts of the training, validation and calibration sets that the paper quotes, read from the label files alone.

Usage (score_cached.sh): python corpus_counts.py /data /out <results folder>   Writes corpus_counts.json.
"""
import collections
import difflib
import json
import re
import sys
from pathlib import Path

data, out, results = map(Path, sys.argv[1:4])
PARAGRAPH = ("Please call Stella. Ask her to bring these things with her from the store: Six spoons of fresh snow peas, "
             "five thick slabs of blue cheese, and maybe a snack for her brother Bob. We also need a small plastic snake "
             "and a big toy frog for the kids. She can scoop these things into three red bags, and we will go meet her "
             "Wednesday at the train station.")
load = lambda name: json.loads((out / "asr" / name).read_text(encoding="utf8"))
words = lambda t: re.sub(r"[^a-z' ]", " ", t.lower().replace("’", "'")).split()


def grams(text):
    x = words(text)
    return {tuple(x[i:i + 4]) for i in range(len(x) - 3)}


def speaker(l):
    return l["id"].split("_")[0] if l["corpus"].startswith("vctk") else "_".join(l["id"].split("_")[:2])


report, test = {}, grams(PARAGRAPH)
first = load("labels.json")
report["paragraph in OpenSLR 83 southern"] = {
    s: {"utterances": len(rows), "speakers": len({speaker(l) for l in rows}), "with paragraph": len(hit), "speakers with paragraph": len({speaker(l) for l in hit})}
    for s in ("asr", "asr-val", "head") for rows in [[l for l in first if l["split"] == s]] for hit in [[l for l in rows if grams(l["text"]) & test]]}
read = {" ".join(words(l["text"])) for l in first if l["split"] == "asr"}
val = [l for l in first if l["split"] == "asr-val"]
report["earlier validation utterances whose sentence is also trained on"] = [sum(" ".join(words(l["text"])) in read for l in val), len(val)]
for name in ("cl1", "cl3", "cl5", "cl11", "cl21"):
    rows = load(f"{name}_labels.json")
    train, v = [l for l in rows if l["split"] == "fr-train"], [l for l in rows if l["split"] == "fr-val"]
    report[name] = {"utterances": len(train), "speakers": len({speaker(l) for l in train}), "phones": sum(len(l["ids"]) for l in train),
                    "validation utterances": len(v), "validation speakers": len({speaker(l) for l in v}),
                    "corpora": dict(collections.Counter(l["corpus"].split("-")[0] for l in train))}
cal = load("calibration.json")
report["calibration"] = {"utterances": len(cal), "speakers": len({speaker(l) for l in cal}), "phones": sum(len(l["ids"]) for l in cal)}
before = {l["id"]: l["ids"] for l in load("cl11_labels.json")}
for kind in ("neutral", "synth", "wide", "wide25"):
    total = replaced = dropped = 0
    for l in load(f"{kind}-cl11_labels.json"):
        if l["split"] != "fr-train":
            continue
        a, b = before[l["id"].removeprefix("synth_")], l["ids"]
        total += len(a); dropped += len(a) - len(b)
        if len(a) == len(b):
            replaced += sum(x != y for x, y in zip(a, b))
        else:
            replaced += sum(min(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op == "replace")
    report[f"{kind}-cl11 labels changed"] = {"phones": total, "replaced": replaced, "dropped": dropped, "share": round((replaced + dropped) / total, 4)}
(results / "corpus_counts.json").write_text(json.dumps(report, indent=1), encoding="utf8")
print(json.dumps(report, indent=1))
