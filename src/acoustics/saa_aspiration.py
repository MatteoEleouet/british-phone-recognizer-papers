"""Aspiration, a blind spot of broad-IPA training (METHODOLOGY.md §6.3): French speakers often produce English
word-initial /p t k/ unaspirated, which British listeners can hear as /b d g/. Training labels from espeak-ng en-gb
never write aspiration, yet the base recognizer's vocabulary has aspirated tokens (pʰ tʰ kʰ, from other languages).

On the Speech Accent Archive, at the paragraph's stressed word-initial voiceless stops (please, call, peas, plastic,
toy, kids, train): (1) how often the judges wrote aspiration, England natives vs French learners, among stops heard as
the right consonant; (2) whether each recognizer's posterior separates the stops the judges heard aspirated from the
ones heard unaspirated: score = mean over the stop's aligned frames of log p(Cʰ) - log p(C), AUC within each group (England natives, French
learners: the groups differ in aspiration rate, accent and recording, so a pooled AUC would measure the groups), and
their weighted mean, with a speaker-level bootstrap stratified by group (2.5 / 97.5 %). An AUC below 0.5 is separation
in the opposite direction, not its absence.

Usage (run.sh): python saa_aspiration.py /data /out base <run> …  Writes <out>/saa/aspiration.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

from logits_store import has_logits
from saa_common import PARAGRAPH, align, auc, load_logp, paragraph_reading, recognizer_vocab, segs, unit_gop

data, out, models = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
speakers = json.loads((out / "saa" / "speakers.json").read_text(encoding="utf8"))
units, unit_word, canon, seg_unit = paragraph_reading(data)
words = [w.strip(".,:;").lower() for w in PARAGRAPH.split()]
TARGETS = {"please", "call", "peas", "plastic", "toy", "kids", "train"}
STOPS = {"p", "t", "k"}
# Canonical positions of the targets' first segment, and their unit.
targets = [i for i in range(len(canon))
           if canon[i] in STOPS and words[unit_word[seg_unit[i]]] in TARGETS
           and (i == 0 or unit_word[seg_unit[i - 1]] != unit_word[seg_unit[i]])]

groups = {"england": [], "french": []}
for sid, s in speakers.items():
    for g in groups:
        if g in s["groups"]:
            groups[g].append(sid)
label = {}  # (sid, position) -> 1 aspirated, 0 unaspirated (stops heard as the right consonant)
for g, ids in groups.items():
    for sid in ids:
        hk = segs(speakers[sid]["transcript"], keep="ʰ")
        h = [x.replace("ʰ", "") for x in hk]
        c2h = align(canon, h)
        for i in targets:
            j = c2h[i]
            if j is not None and h[j] == canon[i]:
                label[sid, i] = int("ʰ" in hk[j])
report = {"targets": [words[unit_word[seg_unit[i]]] for i in targets], "human": {}}
for g, ids in groups.items():
    vals = [v for (sid, _), v in label.items() if sid in ids]
    report["human"][g] = {"stops": len(vals), "aspirated_rate": round(float(np.mean(vals)), 4)}
print("judges wrote aspiration:", report["human"], flush=True)

everyone = groups["england"] + groups["french"]
rng = np.random.default_rng(0)
report["auc"] = {}
models = [m for m in models if has_logits(out / "logits" / m / "saa" / f"{everyone[0]}.bin")]
for model in models:
    vocab, blank = recognizer_vocab(data, out, model)
    score = {}
    for sid in everyone:
        logp = load_logp(out / "logits" / model / "saa" / f"{sid}.bin")
        _, _, first = unit_gop(logp, units, vocab, blank)
        for i in targets:
            c = canon[i]
            fr = first[seg_unit[i]]
            if (sid, i) in label and fr and c + "ʰ" in vocab:
                score[sid, i] = float(np.mean(logp[fr, vocab[c + "ʰ"]] - logp[fr, vocab[c]]))
    if not score:  # a vocabulary without aspirated stops (ZIPA, PhoneticXEUS, POWSM) cannot be scored
        print(model, "skipped: no aspirated tokens", flush=True)
        continue

    def within(ids):
        pos = [score[sid, i] for sid in ids for i in targets if (sid, i) in score and label[sid, i] == 1]
        neg = [score[sid, i] for sid in ids for i in targets if (sid, i) in score and label[sid, i] == 0]
        return auc(pos, neg), len(pos) * len(neg)

    def stratified(by_group):
        parts = [within(ids) for ids in by_group]
        w = sum(n for _, n in parts)
        return sum(a * n for a, n in parts) / w, [a for a, _ in parts]
    point, (a_eng, a_fr) = stratified([groups["england"], groups["french"]])
    boot = np.sort([stratified([list(rng.choice(groups[g], len(groups[g]))) for g in ("england", "french")])[0]
                    for _ in range(2000)])
    report["auc"][model] = {"auc_within_groups": round(point, 4), "ci_2.5_97.5": [round(float(boot[50]), 4), round(float(boot[1949]), 4)],
                            "auc_england": round(a_eng, 4), "auc_french": round(a_fr, 4)}
    print(model, report["auc"][model], flush=True)
(out / "saa" / "aspiration.json").write_text(json.dumps(report, indent=1), encoding="utf8")
