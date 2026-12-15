# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""SynthAnglish for §4.60 (METHODOLOGY.md), on the GPU: the bench's operating point, as its own script computes it (local, CPU, no
longer run), for the recognizers of the pair's distillation.

The bench's definitions, unchanged: a take's units are its words' expected phones; a unit's score is minus the mean, over its tokens
that get frames, of the mean over those frames of log p(token) minus the best other output (blank included), after CTC forced
alignment of the expected reading on the recognizer's own (unmerged) posteriors, each phone spelled in the recognizer's vocabulary
or, failing that, by its nearest symbol (the bench's table); a fusion is the mean of its recognizers' unit scores. The threshold is
the 95th percentile of the unit scores of the British voices' error-free takes. An asked change counts where the changed unit is
scored in the take with the error and in its error-free twin; it is flagged when its score in the take with the error is above
the threshold. Normal British variants: the changes of the variant takes, flagged the same way. Intervals: 2 000 draws of voices,
then changes within a voice (gpu_bootstrap.two_stage_weights); a difference between two recognizers is read on the changes both
score, with the same draws.

Check: the point estimates of the bench's earlier reports (and, where they kept them, its per-change flags) for the recognizers
they share with this script are reproduced, and the largest difference is written.

Usage (the bench runner, which mounts the set on /bench and takes the GPU lock):
  python paper/distill_synth.py /data /out /bench <prefix> [<earlier report name> ...]
<prefix>: the folder of the set's outputs under <out>/logits/<run>/ (the bench's local name). Writes <out>/saa/distill-synth.json.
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

from gpu_bootstrap import two_stage_weights  # noqa: E402
from gpu_score import log_post, raw_logits, score_fast  # noqa: E402
from saa_common import recognizer_vocab, spell  # noqa: E402

torch.set_num_threads(2)
data, out, bench, prefix, earlier = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5:]
DRAWS = 2000
APP, LIMITED = "k-synth-cl11-s0", "k-synth-a3m-cl11-s0@a3-9-16"
NAMES = {"base": "base", "app": APP, "limited run": LIMITED, "pair": f"{LIMITED}+{APP}", "student": "k-distill-cl11-s0",
         "student, 4-bit": "app-distill-q4", "app, 4-bit": "app-synth-q4"}
DIFF = [("student", "app"), ("student", "pair"), ("student", "limited run"), ("student, 4-bit", "student"), ("student, 4-bit", "app, 4-bit")]
# The bench's nearest symbols for phones a vocabulary lacks.
NEAREST = {"e": ["ɛ"], "a": ["æ"], "ɒ": ["ɑ", "ɑː", "ɔ"], "əʊ": ["oʊ"], "ɜː": ["ɝ", "ɚ", "ɜ"], "ɜ": ["ɝ", "ɚ"], "eə": ["ɛɹ", "ɛ"], "ɪə": ["ɪɹ", "iə", "ɪ"],
           "ʊə": ["ʊɹ", "ʊ"], "ɔː": ["ɔ", "ɑ"], "ɑː": ["ɑ"], "iː": ["i"], "uː": ["u"], "i": ["iː", "ɪ"], "u": ["uː", "ʊ"], "ɐ": ["ə", "ʌ"], "ᵻ": ["ɪ"],
           "o": ["oʊ", "ɔ"], "ɔ": ["ɔː", "ɑ"], "y": ["uː", "u"], "ø": ["ə"], "œ": ["ə"], "ʁ": ["ɹ", "r"], "r": ["ɹ"], "x": ["k"], "ɲ": ["n"], "ʔ": ["t"],
           "ɑ̃": ["ɑ", "ɑː"], "ɔ̃": ["ɔ", "oʊ"], "ɛ̃": ["ɛ"], "œ̃": ["ə"], "ɫ": ["l"], "ɾ": ["d", "t"], "n̩": ["n"], "l̩": ["l"], "əl": ["l"]}


def spelled(u, vocab):
    try:
        return spell(u, vocab)
    except KeyError:
        for near in NEAREST.get(u, []) + NEAREST.get(u.replace("ː", ""), []):
            try:
                return spell(near, vocab)
            except KeyError:
                continue
        raise


takes = {a["id"]: a for a in (json.loads(l) for l in (bench / "annotations.jsonl").read_text(encoding="utf8").splitlines())}
ids = list(takes)
pairs = defaultdict(dict)
for a in takes.values():
    pairs[a["pair"], a["voice"]][a["kind"]] = a


def units_of(a):
    units, starts = [], []
    for w in a["words"]:
        starts.append(len(units)); units += w["phones_expected"]
    return units, starts


def changes(a):
    _, starts = units_of(a)
    return [(starts[e["word_index"]] + e["phone_index"], e["correct_phone"], e["mutated_phone"]) for e in a["errors"] + a["variants"]
            if isinstance(e["correct_phone"], str) and e["correct_phone"] and isinstance(e["mutated_phone"], str)]


@torch.no_grad()
def ensure_outputs(run):
    """A fine-tuned run's outputs on the set's takes, written if missing, as the bench's reader writes them (each take normalised
    to zero mean and unit variance, fp32, one take at a time; uint32 T, uint32 V, float32 T x V)."""
    import soundfile as sf
    from layer_probe import load_ctc
    root = out / "logits" / run / prefix
    todo = [p for p in sorted((bench / "wav").glob("*.wav")) if not (root / f"{p.stem}.bin").exists()]
    if not todo:
        return
    root.mkdir(parents=True, exist_ok=True)
    model = load_ctc(out / "asr" / "runs" / run / "ckpt-best").to("cuda").eval()
    for p in todo:
        x, sr = sf.read(p, dtype="float32")
        assert sr == 16000, p
        x = torch.as_tensor(x, device="cuda")
        x = (x - x.mean()) / torch.sqrt(x.var(unbiased=False) + 1e-7)
        lg = model(x[None]).logits[0].float().cpu().numpy()
        (root / f"{p.stem}.bin").write_bytes(np.array(lg.shape, dtype="<u4").tobytes() + lg.astype("<f4").tobytes())
    del model; torch.cuda.empty_cache()
    print(run, len(todo), "outputs written", flush=True)


def unit_scores(run):
    """{take: unit scores} of one recognizer, on the GPU."""
    vocab, blank = recognizer_vocab(data, out, run)
    assert blank == 0, (run, blank)  # gpu_score's alignment and margins take the blank as output 0
    res = {}
    for start in range(0, len(ids), 240):
        chunk = ids[start:start + 240]
        lps = [log_post(raw_logits(out / "logits" / run / prefix / f"{t}.bin")) for t in chunk]
        for t, s in zip(chunk, score_fast(lps, [units_of(takes[t])[0] for t in chunk], vocab, block=240, spell_unit=spelled)[0]):
            res[t] = s[:, 0]
        del lps; torch.cuda.empty_cache()
    print(run, "scored", flush=True)
    return res


SINGLE = {}


def scores_of(spec):
    parts = spec.split("+")
    for p in parts:
        if p not in SINGLE:
            SINGLE[p] = unit_scores(p)
    return {t: np.mean([SINGLE[p][t] for p in parts], 0) for t in ids}


def operating_point(spec):
    """Rows (change key, voice, flagged), variant flags (voice, flagged) and the threshold of one recognizer or fusion."""
    S = scores_of(spec)
    clean = torch.as_tensor(np.concatenate([S[t] for t, a in takes.items() if a["kind"] == "native" and a["speaker_group"] == "british"]), device="cuda")
    limit = float(torch.nanquantile(clean[~torch.isnan(clean)], 0.95))  # numpy's nanpercentile: linear interpolation
    rows = []
    for (pid, voice), k in pairs.items():
        bad = k.get("mut")
        if bad is None or "ctl" not in k:
            continue
        for i, _, _ in changes(bad):
            if np.isfinite(S[bad["id"]][i] - S[k["ctl"]["id"]][i]):
                rows.append((f'{bad["id"]}:{i}', voice, float(S[bad["id"]][i] > limit)))
    var = [(a["voice"], float(S[a["id"]][i] > limit)) for a in takes.values() if a["kind"] == "variant" for i, _, _ in changes(a)
           if np.isfinite(S[a["id"]][i])]
    return rows, var, limit


def share(flags, voices):
    W = two_stage_weights(voices, DRAWS, seed=0)
    x = torch.as_tensor(np.asarray(flags, float), device="cuda")
    v = ((W @ x) / W.sum(1)).cpu().numpy()
    return [round(float(v[0]), 4)] + [round(float(y), 4) for y in np.percentile(v[1:], [2.5, 97.5])] + [len(flags)]


def difference(rows_a, rows_b):
    b = {c: f for c, _, f in rows_b}
    common = [(v, f, b[c]) for c, v, f in rows_a if c in b]
    W = two_stage_weights([v for v, _, _ in common], DRAWS, seed=0)
    x = torch.as_tensor(np.array([f - g for _, f, g in common]), device="cuda")
    v = ((W @ x) / W.sum(1)).cpu().numpy()
    return [round(float(v[0]), 4)] + [round(float(y), 4) for y in np.percentile(v[1:], [2.5, 97.5])] + [len(common)]


def main():
    ensure_outputs(NAMES["student"])
    got ={spec: operating_point(spec) for spec in sorted(set(NAMES.values()))}
    report = {"asked errors flagged": {n: share([f for _, _, f in got[s][0]], [v for _, v, _ in got[s][0]]) for n, s in NAMES.items()},
              "normal British variants flagged": {n: share([f for _, f in got[s][1]], [v for v, _ in got[s][1]]) for n, s in NAMES.items()},
              "threshold": {n: round(got[s][2], 4) for n, s in NAMES.items()},
              "minus": {f"{a} - {b}": difference(got[NAMES[a]][0], got[NAMES[b]][0]) for a, b in DIFF}}
    check = {}
    for name in earlier:  # the bench's earlier reports: its point estimates, and its per-change flags where it kept them
        old = json.loads((out / "saa" / f"{name}.json").read_text(encoding="utf8"))
        for spec in old:
            if spec not in got:
                continue
            o = old[spec]["at 5 % flagged in error-free British takes"]
            rows, var, _ = got[spec]
            mine = {"asked errors flagged": np.mean([f for _, _, f in rows]), "normal British variants flagged": np.mean([f for _, f in var])}
            c = {k: [round(float(mine[k]), 4), o[k][0]] for k in mine}
            if "rows" in old[spec]:
                theirs = {k: f for k, _, f in old[spec]["rows"]}
                c["changes whose flag differs"] = sum(theirs.get(k) != int(f) for k, _, f in rows) + len(set(theirs) - {k for k, _, _ in rows})
            check[f"{len(check)}: {spec}"] = c
    report["check against the bench's earlier reports [here, there]"] = check
    (out / "saa" / "distill-synth.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
    print(json.dumps(report, indent=1, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
