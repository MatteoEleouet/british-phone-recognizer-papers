# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: supervised run (GPU_VERIFY=1, --check-only) finished unstopped 2026-12-14; scores and pack checks on CUDA.
"""Compacts <out>/logits: each run's per-recording files (uint32 T, uint32 V, float32 T x V; thousands per run) become one pack
per corpus (logits_store.py's format), in float16 when the paper's scores survive it, else float32; the originals are deleted once
the pack written on disk is read back and checked. One line per run in <out>/logits/compaction.jsonl (COMPACTION.md).

Per run: the files of the corpora that carry the paper's unit scores (saa, l2a, saa-others) are read onto the GPU and scored twice,
from the float32 logits and from their float16 rounding: gpu_score's error score (merged log posteriors with the fixed Merger, the
CTC alignment of the expected reading, minus the mean log posterior ratio per unit), for the Archive's French and England speakers
(core_eval), the L2-ARCTIC utterances and the 972 learners (window_eval). The run goes to float16 when no score moves by more than
1e-3 of its value (--rel); a run without those corpora stays float32. Then corpus by corpus, smallest first (the space freed by one
pays for the next): the pack is written whole, renamed, read back and compared on the GPU with the tensor it was made from (bit for
bit: the float32 values, or their float16 rounding), and only then are the corpus's files deleted. A corpus whose pack does not fit
on the disk (+ 256 MB) is left for a later pass. vocab.json and every other file stay beside the packs.

Usage (run.sh): python compact_logits.py /data /out [--runs a,b] [--check-only | --fp32] [--rel 1e-3] [--max-runs N]
Runs in order of their number of files, largest first; a run with no file left is skipped.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("out")
ap.add_argument("--runs", default="")
ap.add_argument("--check-only", action="store_true", help="score fp32 against fp16 and log, write and delete nothing")
ap.add_argument("--fp32", action="store_true",
                help="no fp16 check, every run packed in float32 (COMPACTION.md: fp16 moved scores by up to 8.8)")
ap.add_argument("--rel", type=float, default=1e-3)
ap.add_argument("--max-runs", type=int, default=0)
args = ap.parse_args()
sys.argv = sys.argv[:3]
from core_eval import can, england, french, units, utt  # noqa: E402  (the paper's readings)
from gpu_score import score, vocab_and_merger  # noqa: E402
from window_eval import ids as others  # noqa: E402

data, out = Path(args.data), Path(args.out)
root = out / "logits"
DEV = "cuda"
MARGIN = 256 * 2 ** 20
READINGS = {"saa": {s: units for s in french + england}, "l2a": {u: can[utt[u]["utt"]] for u in utt},
            "saa-others": {s: units for s in others}}


def read_corpus(run_dir, corpus):
    """Every file of a corpus: keys, frame offsets and the float32 logits on the GPU (bytes placed end to end, no arithmetic)."""
    files = sorted((run_dir / corpus).rglob("*.bin"))
    keys = [p.relative_to(run_dir / corpus).with_suffix("").as_posix() for p in files]
    # Each file's values go straight into one buffer sized from the files' lengths: host memory holds the corpus once.
    buf = bytearray(sum(p.stat().st_size - 8 for p in files))
    shapes, at = [], 0
    for p in files:
        r = p.read_bytes()
        shapes.append(tuple(int(v) for v in np.frombuffer(r[:8], dtype="<u4")))
        buf[at:at + len(r) - 8] = memoryview(r)[8:]
        at += len(r) - 8
    assert at == len(buf) and len({v for _, v in shapes}) <= 1, f"{run_dir.name}/{corpus}: unexpected files"
    V = shapes[0][1] if shapes else 0
    offsets = torch.tensor(np.concatenate([[0], np.cumsum([t for t, _ in shapes])]), dtype=torch.long)
    flat = torch.frombuffer(buf, dtype=torch.float32).reshape(-1, V).to(DEV) if V else torch.zeros(0, 0, device=DEV)
    return files, keys, offsets, flat


def unit_scores(merge, keys, offsets, flat, readings):
    """gpu_score's error score of every recording of `keys` that has a reading: one array of scores per recording."""
    have = [i for i, k in enumerate(keys) if k in readings]
    o = offsets.tolist()
    res = []
    for b in range(0, len(have), 48):
        idx = have[b:b + 48]
        lps = [merge(flat[o[i]:o[i + 1]].double().log_softmax(-1)) for i in idx]
        res += [s[:, 0] for s in score(lps, [readings[keys[i]] for i in idx], merge.names, block=48)[0]]
    return res


def fp16_effect(run, run_dir, corpora):
    """Largest absolute and relative change of a unit score from fp32 to fp16 logits, over the run's scored corpora."""
    _, _, merge = vocab_and_merger(data, out, run)
    worst_abs = worst_rel = 0.0
    n = 0
    for corpus in corpora:
        files, keys, offsets, flat = corpora[corpus]
        a = unit_scores(merge, keys, offsets, flat, READINGS[corpus])
        b = unit_scores(merge, keys, offsets, flat.half().float(), READINGS[corpus])
        for x, y in zip(a, b):
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.any():
                d = np.abs(x[ok] - y[ok])
                worst_abs = max(worst_abs, float(d.max()))
                worst_rel = max(worst_rel, float((d / np.maximum(np.abs(x[ok]), 1e-12)).max()))
                n += int(ok.sum())
    return worst_abs, worst_rel, n


def write_pack(run_dir, corpus, keys, offsets, flat, half):
    target, tmp = run_dir / f"{corpus}.pt", run_dir / f"{corpus}.pt.tmp"
    stored = flat.half() if half else flat
    if target.exists():  # files written beside an existing pack (by a writer that still writes them): merged into it
        d = torch.load(target, weights_only=True)
        o, new_o = d["offsets"].tolist(), offsets.tolist()
        rows = {k: d["logits"][o[i]:o[i + 1]].to(DEV) for i, k in enumerate(d["keys"])}
        rows.update({k: stored[new_o[i]:new_o[i + 1]].to(d["logits"].dtype) for i, k in enumerate(keys)})
        keys = sorted(rows)
        offsets = torch.tensor(np.concatenate([[0], np.cumsum([len(rows[k]) for k in keys])]), dtype=torch.long)
        stored = torch.cat([rows[k] for k in keys])
    torch.save({"keys": keys, "offsets": offsets, "logits": stored.cpu()}, tmp)
    back = torch.load(tmp, weights_only=True)
    assert back["keys"] == keys and torch.equal(back["offsets"], offsets), f"{target}: index differs"
    assert torch.equal(back["logits"].to(DEV), stored), f"{target}: values differ from what was written"
    tmp.replace(target)
    return tmp.stat().st_size if tmp.exists() else target.stat().st_size


log_file = root / "compaction.jsonl"
runs = [r for r in args.runs.split(",") if r] or sorted(d.name for d in root.iterdir() if d.is_dir())
counted = []
for r in runs:
    n = sum(1 for _ in (root / r).rglob("*.bin"))
    if n:
        counted.append((n, r))
counted.sort(key=lambda x: (-x[0], x[1]))
print(f"{len(counted)} runs with per-recording files", flush=True)
for done, (n_files, run) in enumerate(counted):
    if args.max_runs and done >= args.max_runs:
        break
    t0 = time.time()
    run_dir = root / run
    try:
        corpus_names = sorted(d.name for d in run_dir.iterdir() if d.is_dir() and any((d).rglob("*.bin")))
    except FileNotFoundError:  # a run folder deleted since the job started
        print(json.dumps({"run": run, "skipped": "folder gone"}), flush=True)
        continue
    scored = {} if args.fp32 else {c: read_corpus(run_dir, c) for c in corpus_names if c in READINGS}
    worst_abs = worst_rel = None; n_scores = 0; half = False; note = ""
    if scored:
        try:
            worst_abs, worst_rel, n_scores = fp16_effect(run, run_dir, scored)
            half = n_scores > 0 and worst_rel <= args.rel
        except Exception as e:  # a recognizer the paper's score does not read (another vocabulary): kept in float32
            note = f"not scored: {type(e).__name__}: {e}"[:200]
    row = {"run": run, "files": n_files, "scores_compared": n_scores, "fp16_max_abs_change": worst_abs,
           "fp16_max_rel_change": worst_rel, "dtype": "float16" if half else "float32", **({"note": note} if note else {})}
    if args.check_only:
        print(json.dumps(row), flush=True)
        continue
    before = after = 0
    left = []
    try:
        sizes = {c: sum(p.stat().st_size for p in (run_dir / c).rglob("*.bin")) for c in corpus_names}
    except FileNotFoundError:
        print(json.dumps({"run": run, "skipped": "folder gone"}), flush=True)
        continue
    for corpus in sorted(corpus_names, key=lambda c: sizes[c]):
        try:
            files, keys, offsets, flat = scored.pop(corpus) if corpus in scored else read_corpus(run_dir, corpus)
        except FileNotFoundError:  # deleted while being read: nothing of it was written or deleted here
            left.append(corpus)
            continue
        if not run_dir.is_dir():
            left.append(corpus)
            continue
        need = flat.numel() * (2 if half else 4)
        if shutil.disk_usage(run_dir).free < need + MARGIN:
            left.append(corpus)
            continue
        after += write_pack(run_dir, corpus, keys, offsets, flat, half)
        before += sizes[corpus]
        for p in files:
            p.unlink()
        for d in sorted([*(run_dir / corpus).rglob("*"), run_dir / corpus], key=lambda d: -len(d.parts)):
            if d.is_dir() and not any(d.iterdir()):  # folders left empty; anything else stays
                d.rmdir()
        del flat
        torch.cuda.empty_cache()
    row.update(bytes_before=before, bytes_after=after, corpora_left=left, seconds=round(time.time() - t0),
               free_gb=round(shutil.disk_usage(root).free / 2 ** 30, 2))
    with open(log_file, "a", encoding="utf8") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)
