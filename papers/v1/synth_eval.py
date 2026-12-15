# GPU-VERIFIED: scores, alignments and draws on CUDA; supervised run 2026-12-14 (rerun after the gpu_score.Merger fix).
"""Paper 1's two claims on SynthAnglish, the synthetic set (METHODOLOGY.md §4.61): secondary, diagnostic evidence. Each sentence is
read by one voice with and without an asked error; nobody checked that the asked errors were realised.

- written: at each asked change, whether the recognizer's greedy output has the dictionary phone (paper 1's figure on written
  phones: greedy symbols, broad segments, Levenshtein alignment with the expected reading), or the asked one (reported beside);
- flagged: the share of asked changes whose score (paper 1's Equation 1, summed by broad phone, blank among the competitors; a pair is
  the mean of two unit scores) is above the 95th percentile of the unit scores of the British voices' error-free takes.
Changes: every change of one sound into another or into nothing in the takes with an error that have their error-free twin, kept
where every recognizer read scores the changed unit in both takes. 95 % intervals: 2 000 draws of voices, then changes within a
voice, the same for every recognizer; an arm of three seeds also picks three seeds with replacement in each draw. All on the GPU.

Usage (the bench runner, which mounts the set on /bench and takes the GPU lock):
  python paper/synth_eval.py /data /out /bench <prefix>
<prefix>: the folder of the set's outputs under <out>/logits/<run>/ (the bench's local name). Writes <out>/saa/synth-paper1.json,
neutral names, no voice names; copy it to paper/results/synthanglish.json.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
import json  # noqa: E402
import sys  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "core"))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from gpu_bootstrap import align_many, two_stage_weights  # noqa: E402
from gpu_score import log_post, raw_logits, score, vocab_and_merger  # noqa: E402
from saa_common import is_consonant, segs  # noqa: E402

torch.set_num_threads(2)
data, out, bench, prefix = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
DRAWS = 2000
DICT = [f"k-neutral-cl11-s{s}" for s in range(3)]
SINGLE = ["base", "timit-xlsr", *DICT, *(f"x-xlsr-timit{k}-s{s}" for k in ("dict", "hand") for s in (0, 1))]
NOTE = {"e": "ɛ"}  # the set writes the DRESS vowel « e » in some readings; paper 1's readings, and the American vocabularies, « ɛ »

takes = {a["id"]: a for a in (json.loads(l) for l in (bench / "annotations.jsonl").read_text(encoding="utf8").splitlines())}
ids = sorted(takes)


def units_of(a):
    units, starts = [], []
    for w in a["words"]:
        starts.append(len(units)); units += [NOTE.get(u, u) for u in w["phones_expected"]]
    return units, starts


READING = {t: units_of(takes[t])[0] for t in ids}
pairs = defaultdict(dict)
for a in takes.values():
    pairs[a["pair"], a["voice"]][a["kind"]] = a
rows = []  # (mut take, ctl take, unit index, expected phone, asked phone or '', voice); the bench's changes
for (_, voice), k in sorted(pairs.items(), key=lambda x: str(x[0])):
    if "mut" not in k or "ctl" not in k:
        continue
    _, starts = units_of(k["mut"])
    for e in k["mut"]["errors"] + k["mut"]["variants"]:
        if isinstance(e["correct_phone"], str) and e["correct_phone"] and isinstance(e["mutated_phone"], str):
            i = starts[e["word_index"]] + e["phone_index"]
            rows.append((k["mut"]["id"], k["ctl"]["id"], i, READING[k["mut"]["id"]][i], NOTE.get(e["mutated_phone"], e["mutated_phone"]), voice))
british_clean = [t for t in ids if takes[t]["kind"] == "native" and takes[t]["speaker_group"] == "british"]

# ---- Scores and greedy outputs of every recognizer, on the GPU ----------------------------------------------------------------------
S, TEXT = {}, {}
for run in SINGLE:
    vocab, blank, merger = vocab_and_merger(data, out, run)
    symbol = {}
    for t, i in vocab.items():  # the first name of an output, as second_opinion.py
        symbol.setdefault(i, "" if t.startswith("<") or t in ("|", "[PAD]", "[UNK]", "sil", " ") else t)
    S[run], TEXT[run] = {}, {}
    for start in range(0, len(ids), 240):
        chunk = ids[start:start + 240]
        raw = [raw_logits(out / "logits" / run / prefix / f"{t}.bin") for t in chunk]
        merged_lp = [merger(log_post(x)) for x in raw]
        for t, s in zip(chunk, score(merged_lp, [READING[t] for t in chunk], merger.names)[0]):
            S[run][t] = s[:, 0]
        for t, x in zip(chunk, raw):
            b = torch.as_tensor(np.asarray(x), device="cuda").argmax(1).cpu().numpy()
            TEXT[run][t] = "".join(symbol.get(int(k), "") for k, p in zip(b, np.r_[-1, b[:-1]]) if k != p and k != blank)
        del merged_lp
    torch.cuda.empty_cache()
    print(run, "scored", flush=True)

keep = [r for r in rows if all(np.isfinite(S[run][r[0]][r[2]]) and np.isfinite(S[run][r[1]][r[2]]) for run in SINGLE)]
print(len(rows), "asked changes,", len(keep), "scored by every recognizer", flush=True)
voices = [r[5] for r in keep]
W = two_stage_weights(voices, DRAWS, seed=0)  # (DRAWS + 1) x changes
seed_pick = torch.as_tensor(np.random.default_rng(0).integers(0, 3, (DRAWS, 3)), device="cuda")


def shares(x, among=None):
    """Share per draw of a 0/1 vector over the kept changes, or over those of `among` (row 0: the estimate)."""
    x = torch.as_tensor(np.asarray(x, float), device="cuda")
    m = torch.ones_like(x) if among is None else torch.as_tensor(np.asarray(among, float), device="cuda")
    return (W @ (x * m)) / (W @ m)


def arm(vectors, among=None):
    """One run: its shares; three seeds: their mean, and in each draw the mean of three seeds picked with replacement."""
    v = torch.stack([shares(x, among) for x in vectors])
    if len(v) == 1:
        return v[0]
    return torch.cat([v[:, :1].mean(0), v[seed_pick.T, torch.arange(1, DRAWS + 1, device="cuda")[None]].mean(0)])


q = lambda v: [round(float(v[0]), 4)] + [round(float(x), 4) for x in np.percentile(v[1:].cpu().numpy(), [2.5, 97.5])]

# ---- Written: the dictionary phone, or the asked one, at each asked change ----------------------------------------------------------
by_take = defaultdict(list)
for n, r in enumerate(keep):
    by_take[r[0]].append(n)
DICT_W = {run: np.zeros(len(keep)) for run in SINGLE}
ASKED_W = {run: np.zeros(len(keep)) for run in SINGLE}
for t, ns in by_take.items():
    canon, owner = [], []
    for k, u in enumerate(READING[t]):
        for s in segs(u):
            canon.append(s); owner.append(k)
    changed = {keep[n][2]: keep[n][4] for n in ns}
    asked, asked_owner = [], []
    for k, u in enumerate(READING[t]):
        for s in segs(changed[k]) if k in changed else segs(u):
            asked.append(s); asked_owner.append(k)
    reads = [segs(TEXT[run][t]) for run in SINGLE]
    at_c = align_many(canon, reads) if any(reads) else [[None] * len(canon) for _ in reads]
    at_a = align_many(asked, reads) if any(reads) and asked else [[None] * len(asked) for _ in reads]
    for run, read, ac, aa in zip(SINGLE, reads, at_c, at_a):
        for n in ns:
            k, said = keep[n][2], keep[n][4]
            mine = [j for j, o in enumerate(owner) if o == k]
            DICT_W[run][n] = all(ac[j] is not None and read[ac[j]] == canon[j] for j in mine)
            if said:
                theirs = [j for j, o in enumerate(asked_owner) if o == k]
                ASKED_W[run][n] = bool(theirs) and all(aa[j] is not None and read[aa[j]] == asked[j] for j in theirs)
            else:
                ASKED_W[run][n] = all(ac[j] is None for j in mine)
consonant = np.array([is_consonant(r[3]) for r in keep])

WRITTEN = {"base": ["base"], "dictionary labels": DICT, "TIMIT recognizer": ["timit-xlsr"]}
WRITTEN |= {f"TIMIT audio, {k} labels, seed {s}": [f"x-xlsr-timit{k[:4]}-s{s}"] for k in ("dictionary", "hand") for s in (0, 1)}
report = {"note": "SynthAnglish (synthetic voices, asked errors not checked by a listener), METHODOLOGY.md §4.61; [value, low, high].",
          "asked changes": len(rows), "changes": len(keep), "voices": len(set(voices)), "consonant changes": int(consonant.sum()),
          "written": {}, "written, differences": {}, "flagged": {}, "flagged, differences": {}, "thresholds": {}}
A = {}
for name, runs in WRITTEN.items():
    A[name] = {"dictionary phone": arm([DICT_W[r] for r in runs]), "asked phone": arm([ASKED_W[r] for r in runs]),
               "dictionary phone, consonant changes": arm([DICT_W[r] for r in runs], consonant)}
    report["written"][name] = {k: q(v) for k, v in A[name].items()}
for a, b in [("dictionary labels", "base"), ("TIMIT recognizer", "base")] + [(f"TIMIT audio, dictionary labels, seed {s}", f"TIMIT audio, hand labels, seed {s}") for s in (0, 1)]:
    report["written, differences"][f"{a} - {b}"] = {k: q(A[a][k] - A[b][k]) for k in A[a]}

# ---- Flagged at 5 % of the British voices' error-free phones -------------------------------------------------------------------------
def flagged(runs):
    """Per change, 1 when the mean of the runs' unit scores is above the threshold set on the British error-free takes."""
    mean = lambda t: np.mean([S[r][t] for r in runs], 0)
    limit = float(np.nanpercentile(np.concatenate([mean(t) for t in british_clean]), 95))
    return np.array([float(mean(r[0])[r[2]] > limit) for r in keep]), limit


FLAGGED = {"base": [["base"]], "dictionary labels": [[r] for r in DICT], "TIMIT recognizer": [["timit-xlsr"]],
           "base + TIMIT recognizer": [["base", "timit-xlsr"]], "base + dictionary labels": [["base", r] for r in DICT]}
FLAGGED |= {f"base + TIMIT audio, {k} labels, seed {s}": [["base", f"x-xlsr-timit{k[:4]}-s{s}"]] for k in ("dictionary", "hand") for s in (0, 1)}
F = {}
for name, arms in FLAGGED.items():
    got = [flagged(runs) for runs in arms]
    F[name] = arm([x for x, _ in got])
    report["flagged"][name] = q(F[name]); report["thresholds"][name] = [round(l, 4) for _, l in got]
DIFF = [("base + TIMIT recognizer", "base"), ("base + dictionary labels", "base"), ("base + TIMIT recognizer", "base + dictionary labels"),
        ("dictionary labels", "base")]
DIFF += [(f"base + TIMIT audio, {k} labels, seed {s}", "base") for k in ("dictionary", "hand") for s in (0, 1)]
DIFF += [(f"base + TIMIT audio, hand labels, seed {s}", f"base + TIMIT audio, dictionary labels, seed {s}") for s in (0, 1)]
for a, b in DIFF:
    report["flagged, differences"][f"{a} - {b}"] = q(F[a] - F[b])
(out / "saa" / "synth-paper1.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
print(json.dumps(report, indent=1, ensure_ascii=False), flush=True)
