# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised run (GPU_VERIFY=1) finished unstopped 2026-12-14 (10-11 % CPU, GPU busy); KL, decoding, edit distances and AUCs on CUDA; output checked against the saved JSON (GPU_PORT.md).
"""What the app's 4-bit copies of a recognizer lose against full precision (METHODOLOGY.md §4.55): the paper's AUC on L2-ARCTIC
and on the 972 learners within other_encoder_eval.py's shared resamplings; agreement of the frame posteriors with fp32 on the
972 learners' recordings (mean KL(fp32 ‖ copy) per frame, share of frames with the same most probable token; 95 % over
resamplings of speakers, each copy's KL also as a ratio to the current file's); British validation PER (greedy, « asr-val »,
per_eval.py's decoding, speaker-level resampling).

On the GPU: every draw's AUC (window_eval.two_aucs), the frame KL and agreement, the greedy decoding and its edit distances
(gpu_score.edit_distances), the resampled ratios. The draws are the same numpy draws as before (seed 0, same order).

Usage (run.sh): python quant_eval.py /data /out
Writes <out>/saa/quantization.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.argv = sys.argv[:3]
from core_eval import out, scores
from gpu_score import edit_distances, log_post, raw_logits
from logits_store import has_logits
from window_eval import DRAWS, ids, interval, others_scores, two_aucs

FP32 = "k-synth-cl11-s0"
COPIES = {"4-bit, current": "app-synth-q4", "4-bit, MSE range": "app-synth-q4mse", "4-bit, 8 bits where sensitive": "app-synth-q4mix8"}
CPU = "app-synth"  # the current file read earlier on the CPU (Round K): L2-ARCTIC and PER only, a check of the provider
FILES = {"4-bit, current": "model_q4.onnx", "4-bit, MSE range": "model_q4_mse.onnx", "4-bit, 8 bits where sensitive": "model_q4_mix8.onnx"}
BLANK = 0


@torch.no_grad()
def agreement():
    """Per copy, per recording of the 972: summed KL(fp32 ‖ copy), frames, frames agreeing on the most probable token (recordings x
    3). Each fp32 output is read once for the three copies."""
    rows = {name: [] for name in COPIES}
    for speaker in ids:
        a = log_post(raw_logits(out / "logits" / FP32 / "saa-others" / f"{speaker}.bin"))
        pa, top = a.exp(), a.argmax(1)
        for name, run in COPIES.items():
            b = log_post(raw_logits(out / "logits" / run / "saa-others" / f"{speaker}.bin"))
            assert a.shape == b.shape, (run, speaker, a.shape, b.shape)
            rows[name].append(torch.stack([(pa * (a - b)).sum(), torch.tensor(float(len(a)), device="cuda", dtype=torch.float64),
                                           (top == b.argmax(1)).sum().double()]))
    return {name: torch.stack(r) for name, r in rows.items()}


@torch.no_grad()
def per_rows(run):
    """(speaker, errors, phones) per « asr-val » utterance, greedy CTC as per_eval.py; None if an output is missing."""
    labels = [l for l in json.loads((out / "asr" / "labels.json").read_text(encoding="utf8")) if l["split"] == "asr-val"]
    paths = [out / "logits" / run / Path(lab["wav"]).with_suffix(".bin") for lab in labels]
    if not all(has_logits(p) for p in paths):
        return None
    hyps = []
    for p in paths:
        best = torch.as_tensor(raw_logits(p), device="cuda").argmax(-1)
        keep = (best != torch.cat([best.new_full((1,), -1), best[:-1]])) & (best != BLANK)
        hyps.append(best[keep].tolist())
    errors = edit_distances(hyps, [lab["ids"] for lab in labels])
    return [("_".join(lab["id"].split("_")[:2]), int(e), len(lab["ids"])) for lab, e in zip(labels, errors)]


if __name__ == "__main__":
    rng = np.random.default_rng(0)  # the speaker draws (window_eval.SPEAKER_DRAWS), then the PER's speaker draws, as drawn before
    W = torch.as_tensor(np.array([np.ones(len(ids))] + [np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)).astype(float)
                                                         for _ in range(DRAWS)]), device="cuda")
    runs = {"fp32": FP32, **COPIES}
    got = {run: scores(run)[1] for run in list(runs.values()) + [CPU]}
    there = {name: others_scores(run) for name, run in runs.items()}
    agree = agreement()
    pers = {name: per_rows(run) for name, run in list(runs.items()) + [("4-bit, current, CPU", CPU)]}
    auc = {name: two_aucs(got[run]["l2a"], there[name]) for name, run in runs.items()}
    auc["4-bit, current, CPU"] = {"L2-ARCTIC": two_aucs(got[CPU]["l2a"], there["4-bit, current"])["L2-ARCTIC"]}
    report = {"AUC": {n: {c: interval(v) for c, v in vals.items()} for n, vals in auc.items()},
              "minus fp32": {f"{n} - fp32": {c: interval(auc[n][c] - auc["fp32"][c]) for c in auc[n]} for n in auc if n != "fp32"},
              "minus the current file": {f"{n} - 4-bit, current": {c: interval(auc[n][c] - auc["4-bit, current"][c]) for c in auc[n]}
                                         for n in COPIES if n != "4-bit, current"}}
    kl, same = {}, {}
    for name, a in agree.items():
        kl[name] = (W @ a[:, 0] / (W @ a[:, 1])).cpu().numpy(); same[name] = (W @ a[:, 2] / (W @ a[:, 1])).cpu().numpy()
    report["agreement with fp32, 972 learners"] = {
        n: {"mean KL per frame": interval(kl[n]), "frames with the same token": interval(same[n]),
            "KL / current file's KL": interval(kl[n] / kl["4-bit, current"])} for n in agree}
    report["agreement with fp32, 972 learners"]["frames"] = int(agree["4-bit, current"][:, 1].sum())
    per = {}
    base = pers["fp32"]
    spk = sorted({s for s, _, _ in base}); at = {s: i for i, s in enumerate(spk)}
    P = torch.as_tensor(np.array([np.ones(len(spk))] + [np.bincount(rng.integers(0, len(spk), len(spk)), minlength=len(spk)).astype(float)
                                                          for _ in range(DRAWS)]), device="cuda")
    for name, rows in pers.items():
        if rows is None:
            continue
        e, n = torch.zeros(len(spk), dtype=torch.float64, device="cuda"), torch.zeros(len(spk), dtype=torch.float64, device="cuda")
        k = torch.as_tensor([at[s] for s, _, _ in rows], device="cuda")
        e.index_add_(0, k, torch.as_tensor([float(x) for _, x, _ in rows], dtype=torch.float64, device="cuda"))
        n.index_add_(0, k, torch.as_tensor([float(x) for _, _, x in rows], dtype=torch.float64, device="cuda"))
        per[name] = (P @ e / (P @ n)).cpu().numpy()
    report["British validation PER"] = {n: interval(v) for n, v in per.items()}
    report["British validation PER minus fp32"] = {n: interval(v - per["fp32"]) for n, v in per.items() if n != "fp32"}
    app = out / "asr" / "runs" / FP32 / "app"
    report["size, MB"] = {n: round((app / f).stat().st_size / 1e6, 1) for n, f in FILES.items()} | {"fp32": round((out / "asr" / "runs" / FP32 / "model.onnx").stat().st_size / 1e6, 1)}
    (out / "saa" / "quantization.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
    for section, rows in report.items():
        print(f"== {section}")
        if not isinstance(rows, dict):
            continue
        for name, row in rows.items():
            print(f"  {name:48}", row if not isinstance(row, dict) else " | ".join(f"{c}: {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]" for c, v in row.items()), flush=True)
