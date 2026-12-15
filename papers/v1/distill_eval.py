# GPU-VERIFIED: scores (gpu_score.score_fast), greedy PER (gpu_score.edit_distances), KL sums and every draw's AUC (StrataGPU) on CUDA.
"""The pair distilled into one recognizer (METHODOLOGY.md §4.60): the readout, on the GPU.

Recognizers: the base, the app's run k-synth-cl11-s0, the limited run k-synth-a3m-cl11-s0 read with its limit, their pair (the
mean of the two scores, as §4.53), their pool read as one recognizer (the log-linear pool of their posteriors over the full
vocabulary, then merged and scored: the target the student was trained to match), the student k-distill-cl11-s0, its 4-bit copy
(export_app.py, read on CUDA) and the app's 4-bit copy model_q4.onnx (§4.55's app-synth-q4).

Every score is computed here from the raw outputs (gpu_score.py: the paper's score and the score without blank; equal to the
CPU scores to rounding, checked again below against second_opinion.py's cache for the base and the app). Tests, draws and AUC
are second_opinion.py's: the 972 learners (reliable units) and L2-ARCTIC (24 learners), the phone-stratified AUC, 2 000 draws of
speakers and words or prompts, the same draws for every recognizer, every draw's AUC on the GPU (gpu_bootstrap.py).
Agreement on the 972 learners' recordings: mean KL per frame of the pool to the student and to each teacher, and of the student
to its 4-bit copy, with the share of frames whose most probable symbol is the same; 95 % over the draws of speakers.
British PER: the student's best_val_per (the checkpoint's criterion, §4.58's measure); and greedy PER on the 724 « asr-val »
utterances (§4.55's measure, speaker-level resampling) for the student, its 4-bit copy, the app and the app's 4-bit copy.
SynthAnglish: read from <out>/saa/distill-synth.json, written on the GPU by paper/distill_synth.py (the set is mounted by the bench
runner only).
Everything is computed on the GPU; the CPU only reads files and prints.

Usage (run.sh, GPU): python paper/distill_eval.py /data /out <results> <scores cache>
Writes <results>/distill.json. With --gate (step 1, before any training): the base, the app's run, the limited run, the pair and
the pool only, AUC and their differences; writes <results>/distill-gate.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "core")); sys.path.insert(1, str(Path(__file__).resolve().parent))
GATE = "--gate" in sys.argv
sys.argv = [a for a in sys.argv if a != "--gate"]
# second_opinion reads /data /out <results> <cache> from sys.argv
import core_eval  # noqa: E402
import saa_common  # noqa: E402
if not hasattr(core_eval, "Strata"):  # core_eval now bootstraps on the GPU; second_opinion and scoring_checks still import its CPU
    core_eval.Strata = saa_common.Strata  # Strata, which this script never calls (its AUCs are gpu_bootstrap.StrataGPU's)
import second_opinion as so  # noqa: E402
from gpu_bootstrap import StrataGPU  # noqa: E402
from gpu_score import Merger, edit_distances, log_post, pool, raw_logits, score_fast  # noqa: E402
from saa_common import recognizer_vocab  # noqa: E402

APP, LIMITED, STUDENT = "k-synth-cl11-s0", "k-synth-a3m-cl11-s0@a3-9-16", "k-distill-cl11-s0"
SINGLE = {"base": "base", "app": APP, "limited run": LIMITED, "student": STUDENT, "student, 4-bit": "app-distill-q4", "app, 4-bit": "app-synth-q4"}
TESTS = {"972 learners": "others, reliable", "L2-ARCTIC (24)": "L2-ARCTIC, all",
         "L2-ARCTIC, held out, new sentences": "L2-ARCTIC, held out, new sentences"}  # the last reported, not predicted
WANT = {"L2-ARCTIC (24)": 0.017, "972 learners": 0.009}  # the gain over the app's run the gate and prediction 2 ask (§4.60)
DIFF = [("student", "app"), ("student", "pair"), ("student", "base"), ("student", "pool"), ("pool", "pair"), ("pool", "app"),
        ("pair", "app"), ("pair", "base"), ("limited run", "app"), ("student, 4-bit", "student"), ("student, 4-bit", "app, 4-bit"),
        ("app, 4-bit", "app"), ("student", "limited run")]
CHUNK = 256


def factors(test):
    """second_opinion.py's draws of a test as gpu_bootstrap factors (as timit_replay_eval.py)."""
    if "factors" in test:
        return test["factors"]
    f = test["weight"]
    c = dict(zip(f.__code__.co_freevars, (x.cell_contents for x in f.__closure__)))
    first, second = (c["spk"], c["w"]) if "spk" in c else (c["si"], c["ti"])
    return [(np.stack([d[0] for d in c["d"]]), first), (np.stack([d[1] for d in c["d"]]), second)]


vocab, blank = recognizer_vocab(so.data, so.out, "base")
merge = Merger(vocab, blank, ("distill", len(vocab)))
CORPORA = {"saa-others": (so.new, [so.units] * len(so.new)), "l2a": (so.UTT, [so.can[so.utt[u]["utt"]] for u in so.UTT])}


def logits(run, corpus, uid):
    return raw_logits(so.out / "logits" / run / corpus / f"{uid}.bin")


def corpus_scores(kind, corpus):
    """Scores (utterances x units x 2) of one recognizer, or of the pool (kind = ("pool", a, b)), on one corpus."""
    ids, readings = CORPORA[corpus]
    res = []
    for start in range(0, len(ids), CHUNK):
        part = ids[start:start + CHUNK]
        if isinstance(kind, tuple):
            lps = [merge(pool(log_post(logits(kind[1], corpus, u)), log_post(logits(kind[2], corpus, u)))) for u in part]
        else:
            assert recognizer_vocab(so.data, so.out, kind) == (vocab, blank), kind
            lps = [merge(log_post(logits(kind, corpus, u))) for u in part]
        res += score_fast(lps, readings[start:start + CHUNK], merge.names, block=CHUNK)[0]
        del lps; torch.cuda.empty_cache()
    return res


def as_arrays(per_corpus):
    """second_opinion.py's layout: {saa-others: speakers x units x 3, l2a: positions x 3}; the third score left out (NaN)."""
    others = np.stack(per_corpus["saa-others"])
    l2a = np.full((len(so.L2A), 3), np.nan)
    for u, s in zip(so.UTT, per_corpus["l2a"]):
        for n, k in so.POS.get(u, []):
            l2a[n, :2] = s[k]
    return {"saa-others": np.concatenate([others, np.full(others.shape[:2] + (1,), np.nan)], -1), "l2a": l2a}


def agreement(draws):
    """Per speaker of the 972: summed KL(pool || x) for x = student, app, limited run; KL(student || 4-bit copy); frames; frames where
    student and 4-bit copy agree; then ratios over the draws of speakers."""
    rows = []
    for u in so.new:
        a, b, s, q = (log_post(logits(r, "saa-others", u)) for r in (APP, LIMITED, STUDENT, SINGLE["student, 4-bit"]))
        p = pool(a, b)
        kl = lambda t, x: float((t.exp() * (t - x)).sum())
        rows.append([kl(p, s), kl(p, a), kl(p, b), kl(s, q), len(p), float((s.argmax(1) == q.argmax(1)).sum())])
    R = torch.tensor(rows, dtype=torch.float64, device="cuda"); W = torch.as_tensor(np.asarray(draws), dtype=torch.float64, device="cuda")
    S = W @ R  # draws x 6: every column summed over the draw's speakers
    frames = S[:, 4]
    v = {"KL(pool || student)": S[:, 0] / frames, "KL(pool || app)": S[:, 1] / frames, "KL(pool || limited run)": S[:, 2] / frames,
         "KL(student || its 4-bit copy)": S[:, 3] / frames, "frames where the 4-bit copy's most probable symbol is the student's": S[:, 5] / frames}
    v["KL(pool || student) - the smaller teacher's"] = v["KL(pool || student)"] - torch.minimum(v["KL(pool || app)"], v["KL(pool || limited run)"])
    return {k: so.q(x.cpu().numpy()) for k, x in v.items()} | {"frames": int(R[:, 4].sum())}


def per_rows(run):
    """(speaker, errors, phones) per « asr-val » utterance, greedy CTC as quant_eval.py; run = ("pool", a, b) decodes the pool (the
    most probable symbol of the mean of the two log posteriors at each frame)."""
    labels = [l for l in json.loads((so.out / "asr" / "labels.json").read_text(encoding="utf8")) if l["split"] == "asr-val"]
    hyps = []
    for lab in labels:
        rel = Path(lab["wav"]).with_suffix(".bin")
        if isinstance(run, tuple):
            best = log_post(raw_logits(so.out / "logits" / run[1] / rel)) + log_post(raw_logits(so.out / "logits" / run[2] / rel))
        else:
            best = log_post(raw_logits(so.out / "logits" / run / rel))
        best = best.argmax(-1)
        keep = (best != torch.cat([best.new_full((1,), -1), best[:-1]])) & (best != 0)  # greedy CTC: repeats merged, blank dropped
        hyps.append(best[keep].cpu().numpy())
    errors = edit_distances(hyps, [lab["ids"] for lab in labels])
    return [("_".join(lab["id"].split("_")[:2]), int(e), len(lab["ids"])) for lab, e in zip(labels, errors)]


def pers(runs):
    """Greedy PER on the 724 « asr-val » utterances, 2 000 draws of speakers (as quant_eval.py): {name: draws}."""
    rows = {a: per_rows(r) for a, r in runs.items()}
    spk = sorted({s for r in rows.values() for s, _, _ in r}); at = {s: i for i, s in enumerate(spk)}
    g = torch.Generator(device="cuda").manual_seed(0)
    picks = torch.randint(0, len(spk), (so.DRAWS, len(spk)), generator=g, device="cuda")
    P = torch.cat([torch.ones((1, len(spk)), dtype=torch.float64, device="cuda"),
                   torch.zeros((so.DRAWS, len(spk)), dtype=torch.float64, device="cuda").scatter_add_(1, picks, torch.ones_like(picks, dtype=torch.float64))])
    out = {}
    for a, rr in rows.items():
        who = torch.tensor([at[s] for s, _, _ in rr], device="cuda")
        e = torch.zeros(len(spk), dtype=torch.float64, device="cuda").index_add_(0, who, torch.tensor([float(x) for _, x, _ in rr], dtype=torch.float64, device="cuda"))
        n = torch.zeros(len(spk), dtype=torch.float64, device="cuda").index_add_(0, who, torch.tensor([float(k) for _, _, k in rr], dtype=torch.float64, device="cuda"))
        out[a] = (P @ e / (P @ n)).cpu().numpy()
    return out


def anchors(report):
    """The pair's AUC against §4.53's two-readings.json (its point estimates)."""
    old = json.loads((so.out / "saa" / "two-readings.json").read_text(encoding="utf8"))["AUC"]["limited run + free run"]
    a = report["AUC, paper's score"]
    return {"pair, L2-ARCTIC: here and in two-readings.json": [a["L2-ARCTIC (24)"]["pair"][0], old["L2-ARCTIC"][0]],
            "pair, 972: here and in two-readings.json": [a["972 learners"]["pair"][0], old["new learners"][0]]}


def gate():
    S = {name: as_arrays({c: corpus_scores(SINGLE[name], c) for c in CORPORA}) for name in ("base", "app", "limited run")}
    S["pool"] = as_arrays({c: corpus_scores(("pool", APP, LIMITED), c) for c in CORPORA})
    S["pair"] = {c: (S["app"][c] + S["limited run"][c]) / 2 for c in CORPORA}
    report = {"GPU scores against the CPU's caches": cache_check(S)}
    diff = [("pool", "app"), ("pool", "pair"), ("pool", "base"), ("pair", "app"), ("pair", "base")]
    report |= aucs(S, diff)
    report["anchors"] = anchors(report)
    m = report["minus, paper's score"]
    report["gate: pool - app above zero on both corpora (intervals) and at least +0.017 (L2-ARCTIC) and +0.009 (972)"] = all(
        m[t]["pool - app"][1] > 0 and m[t]["pool - app"][0] >= WANT[t] for t in WANT)
    per = pers({"app": APP, "limited run": "k-synth-a3m-cl11-s0@a3-9-16", "pool": ("pool", APP, LIMITED)})
    report["British PER, 724 asr-val, greedy"] = {a: so.q(v) for a, v in per.items()}
    (so.results / "distill-gate.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)


def cache_check(S):
    """The GPU scores against the CPU's: the base's and the app's run's in second_opinion.py's cache (both scores), the limited
    run's in core_eval.py's (L2-ARCTIC) and window_eval.py's (the 972) caches (the paper's score)."""
    check = {}
    for name, run in (("base", "base"), ("app", APP)):
        cached, _ = so.load(run, None)
        for c in CORPORA:
            a, b = S[name][c][..., :2], cached[c][..., :2]
            check[f"{name}, {c}"] = {"largest difference": float(np.nanmax(np.abs(a - b))), "unscored in one only": int((np.isnan(a) != np.isnan(b)).sum())}
    old = {"l2a": np.load(so.out / "core" / f"{LIMITED}.npz")["l2a"], "saa-others": np.load(so.out / "saa-others" / "scores" / f"{LIMITED}.npy")}
    for c in CORPORA:
        a, b = S["limited run"][c][..., 0], old[c]
        check[f"limited run, {c}"] = {"largest difference": float(np.nanmax(np.abs(a - b))), "unscored in one only": int((np.isnan(a) != np.isnan(b)).sum())}
    return check


def aucs(S, diff):
    report = {}
    for j, sname in enumerate(("paper's score", "without blank")):
        report[f"AUC, {sname}"], report[f"minus, {sname}"] = {}, {}
        for tn, t in TESTS.items():
            T = so.TESTS[t]; F = factors(T)
            A = {a: StrataGPU(T["pick"](S[a][T["corpus"]])[:, j], T["err"], T["phone"]).auc(F) for a in S}
            report[f"AUC, {sname}"][tn] = {a: so.q(v) for a, v in A.items()}
            report[f"minus, {sname}"][tn] = {f"{a} - {b}": so.q(A[a] - A[b]) for a, b in diff}
    return report


def main():
    S = {name: as_arrays({c: corpus_scores(run, c) for c in CORPORA}) for name, run in SINGLE.items()}
    S["pool"] = as_arrays({c: corpus_scores(("pool", APP, LIMITED), c) for c in CORPORA})
    S["pair"] = {c: (S["app"][c] + S["limited run"][c]) / 2 for c in CORPORA}
    report = {"recognizers": SINGLE | {"pair": f"mean of the scores of {APP} and {LIMITED}", "pool": f"log-linear pool of {APP} and {LIMITED}"}}
    report["GPU scores against the CPU's caches"] = cache_check(S)
    report |= aucs(S, DIFF)
    report["anchors"] = anchors(report)
    speakers = factors(so.TESTS["others, reliable"])[0][0]  # draws x speakers of the 972
    report["agreement, 972 learners' recordings"] = agreement(speakers)
    log = lambda r: [json.loads(x) for x in (so.out / "asr" / "runs" / r / "log.jsonl").read_text(encoding="utf8").splitlines()]
    report["British validation PER (best_val_per)"] = {a: next(x["best_val_per"] for x in log(r) if "best_val_per" in x)
                                                     for a, r in (("app", APP), ("limited run", "k-synth-a3m-cl11-s0"), ("student", STUDENT))}
    per = pers({"app": APP, "app, 4-bit": "app-synth-q4", "limited run": LIMITED, "pool": ("pool", APP, LIMITED), "student": STUDENT,
                "student, 4-bit": SINGLE["student, 4-bit"]})
    report["British PER, 724 asr-val, greedy"] = {a: so.q(v) for a, v in per.items()} | {
        "student - pool": so.q(per["student"] - per["pool"]), "student - limited run": so.q(per["student"] - per["limited run"]),
        "student, 4-bit - student": so.q(per["student, 4-bit"] - per["student"]), "student, 4-bit - app, 4-bit": so.q(per["student, 4-bit"] - per["app, 4-bit"])}
    v = log(STUDENT)
    report["student's validation KL to the pool, by epoch"] = [[x["epoch"], x.get("val_kl_to_pool"), x["val_per"]] for x in v if "epoch" in x]
    app_dir = so.out / "asr" / "runs"
    report["file, MB"] = {"student, 4-bit": round((app_dir / STUDENT / "app" / "model_q4.onnx").stat().st_size / 1e6, 1),
                          "app, 4-bit": round((app_dir / APP / "app" / "model_q4.onnx").stat().st_size / 1e6, 1)}
    report["SynthAnglish"] = json.loads((so.out / "saa" / "distill-synth.json").read_text(encoding="utf8"))
    m = report["minus, paper's score"]
    d = lambda pair, test: m[test][pair]
    L, N = "L2-ARCTIC (24)", "972 learners"
    bs = report["SynthAnglish"]["minus"]
    variants = report["SynthAnglish"]["normal British variants flagged"]
    pr = report["British PER, 724 asr-val, greedy"]
    ag = report["agreement, 972 learners' recordings"]
    report["predictions"] = {
        "1: the gate (pool - app above zero on both corpora, at least +0.017 and +0.009) and pool - pair >= -0.010 on both":
            all(d("pool - app", t)[1] > 0 and d("pool - app", t)[0] >= WANT[t] and d("pool - pair", t)[0] >= -0.010 for t in WANT),
        "2: student - app above zero on both corpora (intervals), at least +0.017 (L2-ARCTIC) and +0.009 (972)":
            all(d("student - app", t)[1] > 0 and d("student - app", t)[0] >= WANT[t] for t in WANT),
        "3: student - pair >= -0.010 on both corpora (point estimates)": all(d("student - pair", t)[0] >= -0.010 for t in WANT),
        "4: SynthAnglish, student - app >= +0.05, paired interval above zero": bs["student - app"][0] >= 0.05 and bs["student - app"][1] > 0,
        "5: greedy PER (724 asr-val) of the student at most 1 point above the pool's and below the limited run's":
            pr["student - pool"][0] <= 0.01 and pr["student - limited run"][0] < 0,
        "6: KL(pool || student) below the smaller teacher's on the 972 (interval below zero)": ag["KL(pool || student) - the smaller teacher's"][2] < 0,
        "7: 4-bit copy: within +-0.010 of the student on both corpora, intervals within +-0.015; PER within 0.5 point; SynthAnglish within 0.03":
            all(abs(d("student, 4-bit - student", t)[0]) <= 0.010 and -0.015 <= d("student, 4-bit - student", t)[1] and d("student, 4-bit - student", t)[2] <= 0.015 for t in WANT)
            and abs(pr["student, 4-bit - student"][0]) <= 0.005 and abs(bs["student, 4-bit - student"][0]) <= 0.03}
    rule = {"(a) student 4-bit - app 4-bit above zero on both corpora (intervals)": all(d("student, 4-bit - app, 4-bit", t)[1] > 0 for t in WANT),
            "(b) SynthAnglish asked errors, student 4-bit - app 4-bit >= -0.02": bs["student, 4-bit - app, 4-bit"][0] >= -0.02,
            "(c) SynthAnglish normal variants flagged, student 4-bit at most app 4-bit + 0.10": variants["student, 4-bit"][0] - variants["app, 4-bit"][0] <= 0.10,
            "(d) PER (724 asr-val) of the student 4-bit at most 2.5 points above the app 4-bit's": pr["student, 4-bit - app, 4-bit"][0] <= 0.025,
            "(e) file at most 270 MB": report["file, MB"]["student, 4-bit"] <= 270}
    report["app rule"] = rule | {"ship (all of a-e; then thresholds, the owner's listening and the browser check)": all(rule.values())}
    (so.results / "distill.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    gate() if GATE else main()
