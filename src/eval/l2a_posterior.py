# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED (2026-12-14, supervised runs: CPU 31-41 % on average, under one core; seeds, testB and testC files reproduced exactly).
"""Posterior-based detection of real learner errors on L2-ARCTIC (METHODOLOGY.md §6.3 beyond French L1): 24 learners,
6 L1s (Arabic, Mandarin, Hindi, Korean, Spanish, Vietnamese), human perceived phones.

The corpus gives what was heard (ARPAbet mapped to IPA, a US convention), and the annotators judged it against the
American dictionary reading of the prompt. A learner's error is a position of the American reading (espeak-ng en-us,
put in the transcriptions' convention) where their transcription differs. (A majority vote over the learners was
tried first and dropped: where most learners miss a sound, /ð/ in "the", the vote loses that sound.) Scored
positions are consonants (no convention changes them) of the American reading that match a consonant of the British
reading (espeak-ng en-gb, the recognizers' labels; consonant sequences aligned): post-vocalic /ɹ/ drops out; an
American flap is read as /t/. Positions heard as wrong for at least 75 % of the learners are left out (more likely a
reference mismatch). Recognizers are compared on the utterances every one of them scored; three AUCs (pooled,
mean per speaker, phone-stratified) with a 2000-resample speaker bootstrap (95 %) on the log posterior ratio.

GOP (« gop ») and log posterior ratio (« lpr ») and AUC as in saa_posterior.py: the canonical British reading force-aligned to each learner's outputs, mean log
posterior per unit; AUC of -GOP separating errors from correct positions, pooled over learners, speaker-level bootstrap
of the difference with the first recognizer, and per L1.

On the GPU: the scores (gpu_score.unit_scores_many, saa_common.unit_scores' to rounding, UNMERGED honoured) and the three AUCs of
every draw at once (gpu_bootstrap.auc_family_many, saa_common.auc_family's for a picked list of speakers). The draws are
saa_common.bootstrap_picks' as before (seed 0), as counts.

Usage (run.sh): python l2a_posterior.py /data /out base <run> … [gbphone] [mixgop-L<n> …]. Writes <out>/l2a/posterior.json.
UNMERGED=1 reproduces the files written before 2026-12-12, 15:00 (posterior-night.json, posterior-<held out>-seeds/testB/testC).
"""
import functools
import json
import os
import sys
from pathlib import Path

import numpy as np

from gpu_bootstrap import auc_family_many, pick_counts
from gpu_score import unit_scores_many
from l2a_positions import l2a_positions
from saa_common import bootstrap_picks, interval

data, out, models = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
meta = json.loads((out / "l2a" / "utterances.json").read_text(encoding="utf8"))
utterances, canonical, american = meta["utterances"], meta["canonical"], meta["american"]
speakers = sorted({u["speaker"] for u in utterances.values()})
# L2A_SPEAKERS=ABA,ASI,…: evaluate on these learners only (the six held out of round 5's training, l2a_labels.py).
subset = [s for s in os.environ.get("L2A_SPEAKERS", "").split(",") if s]
# Positions heard as wrong by most learners are dropped (l2a_positions.py), judged by the learners outside the subset.
positions = l2a_positions(utterances, canonical, american, judges=set(speakers) - set(subset) if subset else None)
if subset:
    speakers = [s for s in speakers if s in subset]
    utterances = {k: u for k, u in utterances.items() if u["speaker"] in subset}
l1_of = {u["speaker"]: u["l1"] for u in utterances.values()}
n_pos = sum(len(positions[u]) for u in utterances)
n_err = sum(e for u in utterances for _, e in positions[u])
print(f"scored consonant positions {n_pos}, errors {n_err} ({100 * n_err / n_pos:.1f} %)", flush=True)

scores = {}
uids = list(utterances)
for model in models:
    for kind in ("gop", "lpr"):
        scores[model, kind] = {}
    for uid, s in zip(uids, unit_scores_many(data, out, model, [("l2a", uid, canonical[utterances[uid]["utt"]]) for uid in uids])):
        if s is not None:
            for kind in ("gop", "lpr"):
                scores[model, kind][uid] = s[kind]
# Recognizers are compared on the same utterances: those every recognizer scored (a recognizer with none is skipped).
models = [m for m in models if scores[m, "gop"]]
common = set(utterances)
for m in models:
    common &= set(scores[m, "gop"])
print("recognizers", models, "| utterances scored by all:", len(common), "of", len(utterances), flush=True)

# Every scored position of the common utterances, speaker by speaker (the order of auc_family's concatenation).
rows = [(spk, uid, k, err) for spk in speakers for uid in utterances if uid in common and utterances[uid]["speaker"] == spk
        for k, err in positions[uid]]
spk_of = np.array([speakers.index(r[0]) for r in rows], dtype=np.int64)
err_of = np.array([r[3] for r in rows], dtype=bool)
ph_of = np.array([canonical[utterances[r[1]]["utt"]][r[2]] for r in rows])


@functools.lru_cache(maxsize=None)
def column(key):
    """The error score (minus the GOP or the ratio) of every position."""
    return np.array([-scores[key][uid][k] for _, uid, k, _ in rows], dtype=float)


def family(key, counts):
    """auc_family of a score under each row of counts (draws x speakers)."""
    return auc_family_many(column(key), err_of, ph_of, spk_of, counts)


every = np.ones((1, len(speakers)))
picks = pick_counts(bootstrap_picks(speakers), speakers)
report = {"positions": n_pos, "errors": n_err, "speakers": len(speakers), "common_utterances": len(common), "models": {}}
base_boot = family((models[0], "lpr"), picks)
for model in models:
    entry = {}
    for kind in ("gop", "lpr"):
        for f, v in family((model, kind), every).items():
            entry[f"{kind}_{f}"] = round(float(v[0]), 4)
        entry["by_l1_" + kind] = {l1: round(float(family((model, kind), np.array([[1.0 if l1_of[s] == l1 else 0.0 for s in speakers]]))["pooled"][0]), 4)
                                  for l1 in sorted(set(l1_of.values()))}
    if model != models[0]:  # bootstrap on the log posterior ratio (the better score, saa_control.py)
        boot = family((model, "lpr"), picks)
        for f in boot:
            entry[f"lpr_{f}_diff"] = interval(boot[f] - base_boot[f])
    report["models"][model] = entry
    print(model, entry, flush=True)
name = ("posterior-" + "-".join(subset) if subset else "posterior") + os.environ.get("OUT_TAG", "") + ".json"
(out / "l2a" / name).write_text(json.dumps(report, indent=1), encoding="utf8")
