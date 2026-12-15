"""Fine-tunes facebook/wav2vec2-xlsr-53-espeak-cv-ft (the application's recognizer, same vocabulary) on British native speech
with British labels, in bf16 mixed precision (fp32 weights). Quantization is a separate, later step: every comparison
here is between full-precision models. See METHODOLOGY.md for the design and the strategies.

Labels come from the application's app bench (research/pronunciation-bench/app-bench/asr_labels.ts). Splits are speaker-disjoint:
« asr » trains, « asr-val » selects the epoch (phone error rate, greedy CTC decoding), « head » is never heard here.

Strategies (combinable):
  --unfreeze all        every transformer block trains from the start (the CNN feature encoder always stays frozen)
  --unfreeze gradual    top-down gradual unfreezing (Howard & Ruder 2018): the output layer first, then one more block
                        from the top every --unfreeze-every steps
  --llrd D              layer-wise learning-rate decay: block l (0 = bottom, L-1 = top) trains at lr * D^(L-1-l)
  --l2sp A              L2-SP (Li et al. 2018): A/2 * ||theta - theta_0||^2 over trained weights, pulls toward the start

Usage (run.sh, Docker, --gpus all): python finetune.py /data /out --name NAME [options]
Writes <out>/asr/runs/NAME/: config.json, log.jsonl (one line per evaluation), ckpt-epochN/ and ckpt-best/
(Hugging Face format), model.onnx (fp32 export of ckpt-best).
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import Wav2Vec2ForCTC
from bounded_context import bound_context
import gpu_audio
from gpu_score import edit_distances
from layer_probe import limit_attention, load_ctc

BASE = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("out")
ap.add_argument("--name", required=True)
ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--unfreeze", choices=["all", "gradual", "head"], default="all",
                help="head: only the output layer and the encoder's final layer norm train (a linear probe)")
ap.add_argument("--unfreeze-every", type=int, default=150)
ap.add_argument("--llrd", type=float, default=1.0)
ap.add_argument("--l2sp", type=float, default=0.0)
ap.add_argument("--l2sp-head", type=float, default=0.0,
                help="L2-SP strength on the output layer and final layer norm (they carry the labels' convention we want "
                     "to move; 0 by default)")
ap.add_argument("--batch-seconds", type=float, default=200)
ap.add_argument("--eval-batch-seconds", type=float, default=60, help="validation runs in fp32: smaller batches keep it in VRAM")
ap.add_argument("--eval-every", type=int, default=100, help="steps between validations (also the divergence guard)")
ap.add_argument("--guard", type=float, default=1.5, help="stop when the validation PER exceeds this times the base model's")
ap.add_argument("--init", default="", help="start from runs/<run>/ckpt-best (LP-FT's second stage); L2-SP and the "
                "weight-drift analysis still refer to the base model")
ap.add_argument("--spike", type=float, default=50.0, help="log the parameters behind a gradient norm above this")
ap.add_argument("--freeze-bottom", action="store_true",
                help="also freeze what sits between the CNN and the first block (feature projection, positional "
                     "convolution, mask embedding): the source of the gradient spikes in full fine-tuning")
ap.add_argument("--crctc", type=float, default=0.0,
                help="CR-CTC (Yao et al. 2025): two passes with different time masks, CTC on both plus this weight times "
                     "the symmetric KL between their frame distributions, each against the other held fixed; needs "
                     "time masking (not --no-augment)")
ap.add_argument("--mask-time-prob", type=float, default=0.05)
ap.add_argument("--fp32", action="store_true", help="train in fp32 instead of bf16 autocast (control for the collapse)")
ap.add_argument("--fp16", action="store_true",
                help="train in fp16 autocast with a gradient scaler (10-bit mantissa, as fairseq) instead of bf16 (7 bits)")
ap.add_argument("--train-top", type=int, default=0,
                help="train only the top N transformer blocks (and the output layer); the others stay frozen (H4)")
ap.add_argument("--replay-fr", type=float, default=0.0,
                help="L1-preserving replay (S8): share of each epoch's audio taken from French native speech (fr_labels.py)")
ap.add_argument("--layer-weights", action="store_true",
                help="S11: the output layer reads a learned weighted sum of every hidden layer (layer_probe.py)")
ap.add_argument("--layer-init", choices=["last", "uniform"], default="last",
                help="S11 mixing weights at the start: one-hot on the last layer, or uniform (layer_probe.py)")
ap.add_argument("--mix-lr-scale", type=float, default=1.0,
                help="S11: learning rate of the mixing weights relative to --lr (Adam moves a weight by about lr per step)")
ap.add_argument("--replay-set", default="fr",
                help="replay corpus written by fr_labels.py: fr (French only) or ml (French and six other MLS languages)")
ap.add_argument("--extra-set", default="", help="§4.58: a second replay set (asr/<set>_labels.json, audio-<set>-train.npz, e.g. "
                "timithand), drawn for --extra-share of each epoch's audio on top of the British and --replay-set audio")
ap.add_argument("--extra-share", type=float, default=0.25, help="share of each epoch's audio taken from --extra-set")
ap.add_argument("--no-augment", action="store_true", help="no time masking and no LayerDrop (dropout kept)")
ap.add_argument("--steps", type=int, default=0, help="train this many steps, whatever the size of an epoch (scaling rounds)")
ap.add_argument("--native-set", default="", help="train and validate on this set of British natives (clean_sets.py)")
ap.add_argument("--labels-file", default="",
                help="test F: relabelled training natives, FILE:KIND under asr/ (variant_labels.json:rules or :heard)")
ap.add_argument("--chunk-ms", type=int, default=0,
                help="Test C: the encoder sees blocks of this many milliseconds only (bounded_context.py)")
ap.add_argument("--no-native", action="store_true",
                help="train on the replay set alone (round 11: human-perceived phones, no G2P-labelled natives); the "
                     "checkpoint and the divergence guard then follow the replay set's validation PER")
ap.add_argument("--encoder", default="", help="round L: start from this encoder of the hub instead of the base model, "
                "with a new output layer over the base model's vocabulary")
ap.add_argument("--pairs-set", default="", help="issue #2: pairs holding one recorded sound in two words (context_pairs.py), "
                "drawn instead of --replay-set for --replay-fr of the audio")
ap.add_argument("--pairs-weight", type=float, default=0.0,
                help="weight of the symmetric KL between the two outputs on the shared sound's frames (0: the pairs, no link)")
ap.add_argument("--attend", default="", help="§4.49: K-FIRST-LAST, in encoder layers FIRST to LAST (from 1) a frame "
                "attends only to frames at most K away, in training and validation (logits.py's @aK-FIRST-LAST)")
ap.add_argument("--distill", default="", help="§4.60: TEACHER,TEACHER, runs under asr/runs (RUN@aK-FIRST-LAST read with that "
                "attention limit): the loss is the per-frame KL from the log-linear pool of their posteriors (normalised geometric "
                "mean, equal weights, temperature 1) to the model's, over the batch's real frames; the labels are not in the loss")
ap.add_argument("--entropy-beta", type=float, default=0.0, help="§4.69: maximum-entropy CTC (Liu et al. 2018, as Phan et al. 2025): "
                "the loss is (1 - β) CTC - β H, H the entropy of the posterior over each utterance's feasible alignments, both summed "
                "over the batch and divided by its number of target phones; 0 leaves the loss, the batches and the random stream unchanged")
ap.add_argument("--head-from-base", action="store_true", help="§4.74: after loading --init, the output layer and the encoder's final "
                "layer norm are put back to the base model's (the run's encoder kept); the random generators' states are put back "
                "after the base is loaded, so that the batches and dropout masks are those of the same command without this option")
ap.add_argument("--stop-at-per", type=float, default=0.0, help="§4.76: at the first validation after training has started (every "
                "--eval-every steps and at each epoch's end) whose native validation PER is at or below this value, that model is "
                "saved as ckpt-best and the run stops; 0 leaves the run unchanged")
ap.add_argument("--no-export", action="store_true", help="keep the checkpoint only, no model.onnx")
ap.add_argument("--keep-epochs", action="store_true", help="keep every epoch's checkpoint (weight-drift trajectory)")
args = ap.parse_args()
if args.no_native and args.replay_fr <= 0:
    sys.exit("--no-native trains on the replay set: give --replay-fr > 0 and --replay-set")
if args.extra_set and (args.no_native or args.pairs_set or not 0 < args.extra_share < 1):
    sys.exit("--extra-set goes on top of British rows (not --no-native, not --pairs-set), with 0 < --extra-share < 1")
if args.attend and not args.no_export:
    sys.exit("--attend: model.onnx would be exported without the limit; give --no-export")
if args.distill and (args.crctc > 0 or args.pairs_set or args.fp16 or not args.fp32 or len(args.distill.split(",")) != 2):
    sys.exit("--distill: two teachers, fp32 training, not with --crctc or --pairs-set")
if args.entropy_beta and (args.crctc > 0 or args.pairs_set or args.distill or not 0 < args.entropy_beta < 1):
    sys.exit("--entropy-beta: 0 < β < 1, not with --crctc, --pairs-set or --distill")
if args.head_from_base and (not args.init or args.encoder or args.layer_weights):
    sys.exit("--head-from-base: needs --init, not with --encoder or --layer-weights")
if args.stop_at_per and (args.no_native or not 0 < args.stop_at_per < 1):
    sys.exit("--stop-at-per: 0 < PER < 1, on the British natives' validation (not --no-native)")
data, out = Path(args.data), Path(args.out)
run_dir = out / "asr" / "runs" / args.name
run_dir.mkdir(parents=True, exist_ok=True)
(run_dir / "config.json").write_text(json.dumps({**vars(args), "base": BASE}, indent=1))
torch.manual_seed(args.seed)
random.seed(args.seed)
np.random.seed(args.seed)
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
MAX_SECONDS = 12
labels = json.loads((out / "asr" / "labels.json").read_text(encoding="utf8"))
if args.labels_file:  # test F: the training natives relabelled (variant_labels.py); validation keeps its labels
    file, kind = args.labels_file.split(":")
    relabelled = json.loads((out / "asr" / file).read_text(encoding="utf8"))
    for lab in labels:
        if lab["split"] == "asr":
            lab["ids"] = relabelled[lab["corpus"] + "/" + lab["id"]][kind]


def log(**row):
    print(json.dumps(row), flush=True)
    with open(run_dir / "log.jsonl", "a", encoding="utf8") as f:
        f.write(json.dumps(row) + "\n")


def cached_audio(split):
    """Every utterance of a split, resampled and normalised once on the GPU (gpu_audio.py: the processor's do_normalize, as the
    app's engine.ts normalise), then read back from one file."""
    cache = out / "asr" / f"audio-{split}.npz"
    rows = [lab for lab in labels if lab["split"] == split]
    keys = [lab["corpus"] + "/" + lab["id"] for lab in rows]
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if list(z["keys"]) == keys:
            flat, offsets = z["audio"], z["offsets"]
            return rows, [flat[offsets[i]:offsets[i + 1]] for i in range(len(rows))]
    wavs = [gpu_audio.load(data / lab["wav"]).cpu().numpy() for lab in rows]
    offsets = np.cumsum([0] + [len(w) for w in wavs])
    np.savez(cache, keys=np.array(keys), audio=np.concatenate(wavs), offsets=offsets)
    return rows, wavs


items = {"asr": [], "asr-val": []}
t_load = time.time()
for split in items:
    if args.native_set and (split == "asr" or (out / "asr" / f"audio-{args.native_set}-val.npz").exists()):
        continue  # replaced by --native-set's below
    rows, wavs = cached_audio(split)
    for lab, wav in zip(rows, wavs):
        if len(wav) < 8000 or len(wav) > 16000 * MAX_SECONDS or not lab["ids"]:
            continue
        items[split].append((wav, np.array(lab["ids"], dtype="int64")))
pairs = []  # [(audio A, labels A, audio B, labels B, [(first frame in A, in B, frames)])]
if args.pairs_set:
    z = np.load(out / "asr" / f"pairs-{args.pairs_set}.npz", allow_pickle=False)
    flat, off, ids, ido = z["audio"], z["offsets"], z["ids"], z["ids_offsets"]
    shared = {}
    for n, a, b, m in z["spans"].tolist():
        shared.setdefault(n, []).append((a, b, m))
    side = lambda i: (flat[off[i]:off[i + 1]], ids[ido[i]:ido[i + 1]].astype("int64"))
    pairs = [(*side(2 * n), *side(2 * n + 1), s) for n, s in shared.items()]
    log(split="pairs", utterances=2 * len(pairs), hours=round(len(flat) / 57.6e6, 2))
elif args.replay_fr > 0:
    # French native speech (fr_labels.py): utterances up to 20 s (MLS segments are 10-20 s); its own validation subset
    # tracks how much French the recognizer keeps.
    # (--replay-set ml: the same with six other languages; the splits keep their fr-* names inside this script.)
    fr_labels = {l["id"]: l for l in json.loads((out / "asr" / f"{args.replay_set}_labels.json").read_text(encoding="utf8"))}
    for split in ("fr-train", "fr-val"):
        z = np.load(out / "asr" / f"audio-{args.replay_set}-{split[3:]}.npz", allow_pickle=False)
        flat, offsets = z["audio"], z["offsets"]
        items[split] = [(flat[offsets[i]:offsets[i + 1]], np.array(fr_labels[k]["ids"], dtype="int64"))
                        for i, k in enumerate(z["keys"]) if offsets[i + 1] - offsets[i] <= 16000 * 20]
        log(split=split, utterances=len(items[split]), hours=round(sum(len(w) for w, _ in items[split]) / 16000 / 3600, 2))
if args.native_set:  # scaling rounds (native_sets.py): another set of British natives in place of the first one
    by_id = {l["id"]: l for l in json.loads((out / "asr" / f"{args.native_set}_labels.json").read_text(encoding="utf8"))}
    z = np.load(out / "asr" / f"audio-{args.native_set}-train.npz", allow_pickle=False)
    flat, offsets = z["audio"], z["offsets"]
    items["asr"] = [(flat[offsets[i]:offsets[i + 1]], np.array(by_id[k]["ids"], dtype="int64")) for i, k in enumerate(z["keys"])]
    if (out / "asr" / f"audio-{args.native_set}-val.npz").exists():  # sentences nobody's training set holds
        z = np.load(out / "asr" / f"audio-{args.native_set}-val.npz", allow_pickle=False)
        flat, offsets = z["audio"], z["offsets"]
        items["asr-val"] = [(flat[offsets[i]:offsets[i + 1]], np.array(by_id[k]["ids"], dtype="int64")) for i, k in enumerate(z["keys"])]
if args.extra_set:  # its training split only: the checkpoint still follows the British natives' validation PER
    by_id = {l["id"]: l for l in json.loads((out / "asr" / f"{args.extra_set}_labels.json").read_text(encoding="utf8")) if l["split"] == "train"}
    z = np.load(out / "asr" / f"audio-{args.extra_set}-train.npz", allow_pickle=False)
    flat, offsets = z["audio"], z["offsets"]
    items["extra-train"] = [(flat[offsets[i]:offsets[i + 1]], np.array(by_id[k]["ids"], dtype="int64")) for i, k in enumerate(z["keys"])]
log(audio_seconds_to_load=round(time.time() - t_load))


class Ragged:
    """Sequences end to end in one flat tensor, on the GPU (or in pinned host memory when it would not fit), padded by index."""

    def __init__(self, seqs, dtype, on_gpu):
        self.len = np.array([len(s) for s in seqs], dtype="int64")
        self.off = np.concatenate([[0], np.cumsum(self.len)])
        self.flat = torch.empty(int(self.off[-1]), dtype=dtype, device=dev if on_gpu else "cpu", pin_memory=not on_gpu)
        start = 0
        for k in range(len(seqs)):  # copied in pieces of about 64 M values, one transfer each
            if k + 1 == len(seqs) or self.off[k + 1] - self.off[start] >= 1 << 26:
                self.flat[self.off[start]:self.off[k + 1]].copy_(torch.from_numpy(np.concatenate(seqs[start:k + 1])))
                start = k + 1
        self.off_gpu, self.len_gpu = torch.from_numpy(self.off[:-1]).to(dev), torch.from_numpy(self.len).to(dev)

    def pad(self, idx, fill):
        """Rows idx (numpy) padded with `fill` to the longest: B x L on the GPU, and the B x L mask of real values."""
        n = self.len[idx]
        pos = torch.arange(int(n.max()), device=dev)
        i = torch.from_numpy(idx).to(dev)
        keep = pos[None] < self.len_gpu[i][:, None]
        if self.flat.is_cuda:
            src = (self.off_gpu[i][:, None] + pos[None]).clamp_(max=max(len(self.flat) - 1, 0))
            return torch.where(keep, self.flat[src], fill), keep
        x = torch.full(keep.shape, fill, dtype=self.flat.dtype, device=dev)
        for j, (o, m) in enumerate(zip(self.off[idx], n)):
            x[j, :m].copy_(self.flat[o:o + m], non_blocking=True)
        return x, keep


class Clip:
    """A row's audio or labels in the store: its index there and its length (len() as the numpy array it replaces)."""
    __slots__ = ("u", "n")

    def __init__(self, u, n):
        self.u, self.n = u, n

    def __len__(self):
        return self.n


# Every row (and pair) of every split moved once into two stores, audio and labels; the rows keep their structure (so epoch_rows
# and the batching below are unchanged) with Clips in place of the arrays. On the GPU up to 6 GB of audio (cl11 with its replay
# set: 4.9 GB; a step of 100 s batches in fp32 then peaks at 16.4 GB allocated, against 11.5 GB without the store), else in pinned
# host memory (pinning 4.9 GB took 45 s, for the same steps per second).
t_store, wavs, labs = time.time(), [], []


def stored(w, ids):
    wavs.append(w); labs.append(ids)
    return Clip(len(wavs) - 1, len(w)), Clip(len(labs) - 1, len(ids))


for k in items:
    items[k] = [stored(w, ids) for w, ids in items[k]]
pairs = [(*stored(wa, ia), *stored(wb, ib), s) for wa, ia, wb, ib, s in pairs]
gb = 4 * sum(len(w) for w in wavs) / 2 ** 30
AUDIO, LABELS = Ragged(wavs, torch.float32, gb <= 6), Ragged(labs, torch.int64, gb <= 6)
del wavs, labs
log(audio_store="cuda" if gb <= 6 else "pinned", audio_gb=round(gb, 2), seconds=round(time.time() - t_store))


def epoch_rows():
    """The British training utterances, plus French ones drawn at random for --replay-fr of the epoch's audio."""
    if args.no_native:
        return list(items["fr-train"])
    rows = list(items["asr"])
    if args.replay_fr > 0:
        want = args.replay_fr / (1 - args.replay_fr) * sum(len(w) for w, _ in rows)
        pool, got = list(pairs or items["fr-train"]), 0
        random.shuffle(pool)
        for row in pool:
            if got >= want:
                break
            rows.append(row); got += len(row[0]) + (len(row[2]) if pairs else 0)
    if args.extra_set:
        # Drawn after the rows above, which stay as they were (and so does the random stream when the option is absent). A set
        # smaller than its share is passed through again, reshuffled, until the share is met.
        want, got = args.extra_share / (1 - args.extra_share) * sum(len(w) for w, _ in rows), 0
        while got < want and items["extra-train"]:
            pool = list(items["extra-train"])
            random.shuffle(pool)
            for row in pool:
                if got >= want:
                    break
                rows.append(row); got += len(row[0])
    return rows
for k, v in items.items():
    log(split=k, utterances=len(v), hours=round(sum(len(w) for w, _ in v) / 16000 / 3600, 2))


def groups_of(rows, shuffle, batch_seconds=None):
    """The batches of a pass over `rows`, as lists of row indices. In training, lengths are jittered by up to ±10 % before
    sorting, so that the buckets (and the short-utterance extremes) differ from one epoch to the next; validation keeps fixed
    buckets. A pair (--pairs-set) is two utterances that stay in one batch."""
    longer = [max(len(r[0]), len(r[2])) if len(r) == 5 else len(r[0]) for r in rows]
    jitter = {i: random.uniform(0.9, 1.1) if shuffle else 1.0 for i in range(len(rows))}
    order = sorted(range(len(rows)), key=lambda i: longer[i] * jitter[i])
    groups, cur, longest, size = [], [], 0, 0
    for i in order:
        n, wide = longer[i], 2 if len(rows[i]) == 5 else 1
        if cur and max(longest, n) * (size + wide) > (batch_seconds or args.batch_seconds) * 16000:
            groups.append(cur)
            cur, longest, size = [], 0, 0
        cur.append(i); size += wide
        longest = max(longest, n)
    if cur:
        groups.append(cur)
    if shuffle:
        random.shuffle(groups)
    return groups


def batches(rows, shuffle, batch_seconds=None):
    """Each batch gathered on the GPU from the stores by its utterances' indices: audio padded with zeros, its mask, labels padded
    with -100, and the shared sounds' frames of its pairs (row A, frame, row B, frame)."""
    for g in groups_of(rows, shuffle, batch_seconds):
        single, shared = [], []
        for i in g:
            if len(rows[i]) == 5:
                a, _, b, _, spans = rows[i]; j = len(single); single += [a.u, b.u]
                shared += [(j, p + k, j + 1, q + k) for p, q, m in spans for k in range(m)]
            else:
                single.append(rows[i][0].u)
        u = np.array(single, dtype="int64")
        x, keep = AUDIO.pad(u, 0.0)
        y, _ = LABELS.pad(u, -100)
        yield x, keep.long(), y, torch.tensor(shared, dtype=torch.long).reshape(-1, 4).to(dev)


def alignment_entropy(logits, frames, y, blank):
    """§4.69: per utterance, the entropy H(p(π | l, x)) of the posterior over the alignments π that CTC sums for the labels l, and
    log p(l | x), by Liu et al.'s forward recursion (NeurIPS 2018; github.com/liuhu-bigeye/enctc.crnn, ctc_ent_loss_log) on the
    GPU: beside log α_t(s), log of minus Σ p(π_1:t) log p(π_1:t) over the prefixes ending in state s, then
    H = log p(l|x) + (-Σ p(π) log p(π)) / p(l|x). logits B x T x V, frames [B], y B x U padded with negative values."""
    lp = logits.float().log_softmax(-1)
    B, T, _ = lp.shape
    lab = [r[r >= 0] for r in y]
    S = 2 * max(len(r) for r in lab) + 1
    NEG = -1e30  # finite, so that no gradient is NaN (Liu et al. use -1e8)
    ext = torch.full((B, S), blank, dtype=torch.long, device=lp.device)
    n_states = torch.tensor([2 * len(r) + 1 for r in lab], device=lp.device)
    for b, r in enumerate(lab):
        ext[b, 1:2 * len(r):2] = r
    real = torch.arange(S, device=lp.device)[None] < n_states[:, None]
    prev2 = torch.cat([torch.full((B, 2), -1, dtype=torch.long, device=lp.device), ext[:, :-2]], 1)
    skip_ok = (torch.arange(S, device=lp.device)[None] >= 2) & (ext != blank) & (ext != prev2)
    emit = torch.where(real[:, None], lp.gather(2, ext[:, None].expand(B, T, S)), torch.full((), NEG, device=lp.device))
    neglog = torch.log(-emit.clamp(max=0) + 1e-8)  # log(-log p), Liu et al.'s eps
    start = torch.arange(S, device=lp.device)[None] < 2
    a = torch.where(start, emit[:, 0], torch.full((), NEG, device=lp.device))
    h = torch.where(start, emit[:, 0] + neglog[:, 0], torch.full((), NEG, device=lp.device))
    pad1, pad2 = torch.full((B, 1), NEG, device=lp.device), torch.full((B, 2), NEG, device=lp.device)
    a_end, h_end = a, h

    def into(v):  # Σ over the states that lead to s: s itself, s - 1, and s - 2 where the skip is allowed
        return torch.logsumexp(torch.stack([v, torch.cat([pad1, v[:, :-1]], 1), torch.where(skip_ok, torch.cat([pad2, v[:, :-2]], 1), NEG)]), 0)

    for t in range(1, T):
        a_new = into(a) + emit[:, t]
        h = torch.logaddexp(into(h) + emit[:, t], neglog[:, t] + a_new)
        a = a_new
        last = (frames - 1 == t)[:, None]
        a_end, h_end = torch.where(last, a, a_end), torch.where(last, h, h_end)
    rows = torch.arange(B, device=lp.device)
    pick = lambda v: torch.logaddexp(v[rows, n_states - 1], v[rows, (n_states - 2).clamp(min=0)])
    log_p, log_neg_sum = pick(a_end), pick(h_end)
    return log_p + torch.exp(log_neg_sum - log_p), log_p


# SDPA attention: PyTorch picks a FlashAttention or memory-efficient kernel for bf16. A sample whose CTC loss is
# infinite (labels longer than the audio allows) is zeroed instead of poisoning the batch.
augment = {"mask_time_prob": 0.0, "layerdrop": 0.0} if args.no_augment else {"mask_time_prob": args.mask_time_prob, "layerdrop": 0.05}
if args.crctc > 0 and args.no_augment:
    sys.exit("CR-CTC needs time masking: drop --no-augment")
start_from = out / "asr" / "runs" / args.init / "ckpt-best" if args.init else BASE
# CTC loss summed over the batch and divided by its number of target phones (a token-level mean, as fairseq): the
# per-utterance mean would give each phone of a short utterance more weight than one of a long utterance.
if args.encoder and not args.init:
    from transformers import Wav2Vec2Config
    base = Wav2Vec2Config.from_pretrained(BASE)
    start_from = args.encoder
    augment.update(vocab_size=base.vocab_size, pad_token_id=base.pad_token_id, ignore_mismatched_sizes=True)
model = load_ctc(start_from, layer_weighted=True if args.layer_weights else None, layer_init=args.layer_init,
                 ctc_loss_reduction="sum",
                 ctc_zero_infinity=True, attn_implementation="sdpa", **augment)
model.freeze_feature_encoder()
if args.head_from_base:  # §4.74: the --init run's encoder with the base's output layer and final layer norm
    states = (random.getstate(), np.random.get_state(), torch.random.get_rng_state(), torch.cuda.get_rng_state_all())
    base_state = Wav2Vec2ForCTC.from_pretrained(BASE).state_dict()
    random.setstate(states[0]); np.random.set_state(states[1]); torch.random.set_rng_state(states[2]); torch.cuda.set_rng_state_all(states[3])
    own = model.state_dict()  # tensors sharing the model's storage
    put_back = [k for k in own if k.startswith(("lm_head.", "wav2vec2.encoder.layer_norm."))]
    with torch.no_grad():
        for k in put_back:
            assert own[k].shape == base_state[k].shape, f"{k}: {own[k].shape} against the base's {base_state[k].shape}"
            own[k].copy_(base_state[k])
    assert all(torch.equal(own[k], base_state[k]) for k in put_back)
    log(head_from_base=put_back)
    del base_state
if args.chunk_ms:
    bound_context(model, args.chunk_ms // 20)
fired = None
if args.attend:  # combined with the batch's padding mask (layer_probe.limit_attention)
    k, first, last = map(int, args.attend.split("-"))
    fired, hooked = limit_attention(model.wav2vec2.encoder, k, first, last), last - first + 1
    model.config.attend = args.attend  # saved with every checkpoint; logits.py warns when it is read without @a
elif hasattr(model.config, "attend"):  # an --init checkpoint's limit, not applied in this run
    del model.config.attend
if args.train_top:
    for n, p in model.named_parameters():
        if ".encoder.layers." in n and int(n.split(".encoder.layers.")[1].split(".")[0]) < len(model.wav2vec2.encoder.layers) - args.train_top:
            p.requires_grad = False
        elif any(k in n for k in ("feature_projection", "pos_conv_embed", "masked_spec_embed")):
            p.requires_grad = False
if args.freeze_bottom:
    for n, p in model.named_parameters():
        if any(k in n for k in ("feature_projection", "pos_conv_embed", "masked_spec_embed")):
            p.requires_grad = False
model.to(dev)
teachers = []
if args.distill:
    # Loading a checkpoint draws from the random generators (weights the checkpoint does not hold are initialised): their states
    # are put back afterwards, so that the batches and the dropout masks are those of the same command without --distill.
    states = (random.getstate(), np.random.get_state(), torch.random.get_rng_state(), torch.cuda.get_rng_state_all())
    for spec in args.distill.split(","):
        name, _, window = spec.partition("@a")
        teacher = load_ctc(out / "asr" / "runs" / name / "ckpt-best", attn_implementation="sdpa").to(dev).eval().requires_grad_(False)
        if window:  # read with the limit it was trained with, as logits.py reads it
            limit_attention(teacher.wav2vec2.encoder, *map(int, window.split("-")))
        teachers.append(teacher)
    random.setstate(states[0]); np.random.set_state(states[1]); torch.random.set_rng_state(states[2]); torch.cuda.set_rng_state_all(states[3])
    assert all(t.config.vocab_size == model.config.vocab_size for t in teachers), "teachers and student share one vocabulary"


@torch.no_grad()
def pooled(x, mask):
    """The teachers' log-linear pool on a batch: log_softmax of the mean of their log posteriors, in fp32 (outside autocast)."""
    with torch.autocast("cuda", enabled=False):
        each = torch.stack([t(x, attention_mask=mask).logits.float().log_softmax(-1) for t in teachers])
        pool = each.mean(0).log_softmax(-1)
        pooled.gaps = [kl_to_pool(pool, e, mask)[0] for e in each]  # KL(pool || each teacher), summed over real frames
        return pool


def kl_to_pool(target, logits, mask):
    """Summed KL(pool || model) over the batch's real frames, and their number."""
    frames = model._get_feat_extract_output_lengths(mask.sum(-1))
    valid = (torch.arange(logits.shape[1], device=dev)[None] < frames[:, None]).float()
    lp = logits.float().log_softmax(-1)
    return ((target.exp() * (target - lp)).sum(-1) * valid).sum(), valid.sum()


blank = model.config.pad_token_id
blocks = model.wav2vec2.encoder.layers
L = len(blocks)


def block_of(name):
    """Transformer block index of a parameter, L for the output layer, -1 for what sits below the blocks."""
    # The encoder's final layer norm (stable-layer-norm variant) sits after the last block: it opens with the output.
    if name.startswith("lm_head") or name.startswith("wav2vec2.encoder.layer_norm"):
        return L
    if ".encoder.layers." in name:
        return int(name.split(".encoder.layers.")[1].split(".")[0])
    return -1


named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
base_params = dict(Wav2Vec2ForCTC.from_pretrained(BASE).named_parameters()) if (args.l2sp > 0 or args.l2sp_head > 0) and args.init else {}
start = {n: (base_params[n] if base_params else p).detach().clone().to(dev) for n, p in named} if args.l2sp > 0 or args.l2sp_head > 0 else {}
groups = {}
for n, p in named:
    b = block_of(n)
    scale = args.llrd ** (L - 1 - b) if 0 <= b < L else (1.0 if b == L else args.llrd ** L)
    if n == "lm_head_mix":
        scale = args.mix_lr_scale
    groups.setdefault(scale, []).append(p)
opt = torch.optim.AdamW([{"params": ps, "lr": args.lr * s, "base_scale": s} for s, ps in groups.items()],
                        lr=args.lr, weight_decay=0.0 if args.l2sp > 0 or args.l2sp_head > 0 else 0.01)


def set_trainable(step):
    """Gradual unfreezing: the output layer, then one more block from the top every --unfreeze-every steps."""
    if args.unfreeze == "all":
        return
    if args.unfreeze == "head":
        for n, p in named:
            p.requires_grad = block_of(n) == L
        return
    open_from = L - step // args.unfreeze_every  # blocks >= open_from train
    for n, p in named:
        b = block_of(n)
        p.requires_grad = b == L or (0 <= b < L and b >= open_from) or (b == -1 and open_from <= 0)


@torch.no_grad()
def evaluate(rows=None):
    """Validation for epoch selection (British asr-val unless other rows are given): token-level CTC loss and phone error rate, each utterance decoded on its own
    frames only (never on the padding of its batch). In bf16 like training (an fp32 pass next to the bf16 training
    blocks overflowed the 24 GB); the reported numbers come from logits.py's fp32 outputs."""
    model.eval()
    errors = total = 0
    loss_sum = tokens = 0
    # Peakiness (Zeyer et al. 2021): mean entropy of the frame posteriors and share of frames whose argmax is blank.
    ent_sum = blank_frames = all_frames = 0.0
    kl_sum = kl_frames = 0.0
    hyps, refs = [], []  # greedy decodings and references, their edit distances on the GPU at the end
    if fired is not None:
        fired.clear()
    for n, (x, mask, y, _) in enumerate(batches(items["asr-val"] if rows is None else rows, False, args.eval_batch_seconds), 1):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(x, attention_mask=mask, labels=y)
        if teachers:  # the distance to the pool on the validation natives, logged (the checkpoint still follows the PER)
            kl, nf = kl_to_pool(pooled(x, mask), o.logits, mask)
            kl_sum += float(kl); kl_frames += float(nf)
        loss_sum += o.loss.item()
        tokens += int((y >= 0).sum())
        frames = model._get_feat_extract_output_lengths(mask.sum(-1))
        valid = torch.arange(o.logits.shape[1], device=dev)[None] < frames[:, None]
        lp = o.logits.float().log_softmax(-1)
        ent_sum += float((-(lp.exp() * lp).sum(-1) * valid).sum())
        blank_frames += float(((lp.argmax(-1) == blank) & valid).sum())
        all_frames += float(valid.sum())
        frames = frames.cpu().numpy()
        pred = o.logits.float().argmax(-1).cpu().numpy()
        for p, t, f in zip(pred, y.cpu().numpy(), frames):
            p = p[: int(f)]
            seq = [int(k) for k, prev in zip(p, np.r_[-1, p[:-1]]) if k != prev and k != blank]
            ref = [int(k) for k in t if k >= 0]
            hyps.append(seq); refs.append(ref)
            total += len(ref)
    errors = int(edit_distances(hyps, refs).sum()) if refs else 0
    # Without LayerDrop in evaluation, each limited layer's hook fires once per batch.
    assert fired is None or len(fired) == hooked * n, f"attention window hooks fired {len(fired)} times in {n} batches"
    model.train()
    torch.cuda.empty_cache()
    evaluate.peakiness = {"frame_entropy": round(ent_sum / all_frames, 4), "blank_share": round(blank_frames / all_frames, 4)}
    if teachers:
        evaluate.peakiness["val_kl_to_pool"] = round(kl_sum / kl_frames, 5)
    return loss_sum / tokens, errors / total


steps_per_epoch = len(groups_of(epoch_rows(), False))
if args.steps:
    args.epochs = math.ceil(args.steps / steps_per_epoch)
total_steps = args.steps or steps_per_epoch * args.epochs
warmup = max(1, total_steps // 10)


# Linear warm-up to the peak, then linear decay to zero. With gradual unfreezing the peak is held until every block is
# open, so that the lower blocks do not open only once the learning rate is nearly gone.
decay_from = max(warmup, (L + 1) * args.unfreeze_every) if args.unfreeze == "gradual" else warmup
if decay_from >= total_steps:
    sys.exit(f"gradual unfreezing needs more than {decay_from} steps; this run has {total_steps}")


def lr_factor(s):
    if s < warmup:
        return (s + 1) / warmup
    if s < decay_from:
        return 1.0
    return max(0.0, (total_steps - s) / (total_steps - decay_from))


loss0, per0 = evaluate()
peak0 = dict(evaluate.peakiness)
log(epoch=0, val_loss=round(loss0, 4), val_per=round(per0, 5), **peak0,
    **({"fr_val_per": round(evaluate(items["fr-val"])[1], 5)} if "fr-val" in items else {}))
# The selection criterion: the British natives' validation PER, or with --no-native the replay set's.
crit0 = evaluate(items["fr-val"])[1] if args.no_native else per0
best = crit0
step = 0
model.train()
# fp16 needs loss scaling; for fp32 and bf16 the scaler is a no-op.
scaler = torch.cuda.amp.GradScaler(enabled=args.fp16)
stopped = False
for epoch in range(1, args.epochs + 1):
    t0 = time.time()
    running, count = torch.zeros((), device=dev), 0
    teacher_gap, teacher_frames = torch.zeros(len(teachers), device=dev), torch.zeros((), device=dev)
    gap_sum, gap_frames = torch.zeros((), device=dev), 0
    entropy_sum, entropy_phones = torch.zeros((), device=dev), torch.zeros((), device=dev)
    grad_sum, grad_max = torch.zeros((), device=dev), torch.zeros((), device=dev)
    for x, mask, y, shared in batches(epoch_rows(), True):
        set_trainable(step)
        for g in opt.param_groups:
            g["lr"] = args.lr * g["base_scale"] * lr_factor(step)
        with torch.autocast("cuda", dtype=torch.float16 if args.fp16 else torch.bfloat16, enabled=not args.fp32):
            if args.crctc > 0:
                o1 = model(x, attention_mask=mask, labels=y)
                o2 = model(x, attention_mask=mask, labels=y)
                frames = model._get_feat_extract_output_lengths(mask.sum(-1))
                valid = (torch.arange(o1.logits.shape[1], device=dev)[None] < frames[:, None]).float()
                lp1 = o1.logits.float().log_softmax(-1)
                lp2 = o2.logits.float().log_softmax(-1)
                kl = lambda target, pred: (target.exp() * (target - pred)).sum(-1)  # KL(target || pred) per frame
                consistency = ((kl(lp2.detach(), lp1) + kl(lp1.detach(), lp2)) * valid).sum() / 2
                loss = ((o1.loss + o2.loss) / 2 + args.crctc * consistency) / (y >= 0).sum()
            elif teachers:  # §4.60: the pool's posteriors in place of the labels, a mean over real frames
                o = model(x, attention_mask=mask)
                kl, nf = kl_to_pool(pooled(x, mask), o.logits, mask)
                loss = kl / nf
                teacher_gap += torch.stack(pooled.gaps); teacher_frames += nf
            else:
                o = model(x, attention_mask=mask, labels=y)
                loss = o.loss
                if len(shared):  # one sound, two words: the two answers on its frames, each against the other held fixed
                    ra, fa, rb, fb = shared[(shared[:, 1] < o.logits.shape[1]) & (shared[:, 3] < o.logits.shape[1])].T
                    a, b = (o.logits[r, f].float().log_softmax(-1) for r, f in ((ra, fa), (rb, fb)))
                    kl = lambda target, pred: (target.exp() * (target - pred)).sum()
                    gap = (kl(b.detach(), a) + kl(a.detach(), b)) / 2
                    loss = loss + args.pairs_weight * gap
                    gap_sum += gap.detach(); gap_frames += len(ra)
                if args.entropy_beta > 0:  # §4.69: (1 - β) CTC - β H, both over the batch's target phones
                    fr = model._get_feat_extract_output_lengths(mask.sum(-1))
                    need = (y >= 0).sum(1) + ((y[:, 1:] == y[:, :-1]) & (y[:, 1:] >= 0)).sum(1)  # a repeated label needs a blank between
                    ok = torch.nonzero(fr >= need).flatten()  # labels longer than the audio allows: left out, as the CTC term (zero_infinity)
                    H = alignment_entropy(o.logits[ok], fr[ok], y[ok], model.config.pad_token_id)[0] if len(ok) else o.logits.new_zeros(0)
                    loss = (1 - args.entropy_beta) * loss - args.entropy_beta * H.sum()
                    entropy_sum += H.detach().sum(); entropy_phones += (y >= 0).sum()
                loss = loss / (y >= 0).sum()
        if args.l2sp > 0 or args.l2sp_head > 0:
            loss = loss + sum((args.l2sp_head if block_of(n) == L else args.l2sp) / 2 * ((p - start[n]) ** 2).sum()
                              for n, p in named if p.requires_grad and (args.l2sp_head if block_of(n) == L else args.l2sp) > 0)
        if not torch.isfinite(loss):
            opt.zero_grad()
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_([p for _, p in named if p.grad is not None], 1.0)
        if norm.item() > args.spike:
            # Which parameters carry a gradient spike (norms before clipping, rescaled back).
            with_grad = [(n, p) for n, p in named if p.grad is not None]
            norms = torch.stack([p.grad.norm() for _, p in with_grad]) * norm  # one sync for all of them
            values, idx = norms.topk(5)
            log(step=step, grad_spike=round(norm.item(), 2),
                top=[[with_grad[i][0], round(v, 2)] for v, i in zip(values.tolist(), idx.tolist())])
        grad_max = torch.maximum(grad_max, norm.detach())
        grad_sum += norm.detach()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        running += loss.detach()
        count += 1
        step += 1
        if args.steps and step >= args.steps:
            break
        if step % args.eval_every == 0:
            vloss, per = evaluate()
            log(step=step, total=total_steps, train_loss=round(running.item() / count, 4), val_loss=round(vloss, 4),
                val_per=round(per, 5), grad_norm_mean=round(grad_sum.item() / count, 3), grad_norm_max=round(grad_max.item(), 3),
                lr=float(f"{args.lr * lr_factor(step):.3g}"), **({"pair_kl_per_frame": round(gap_sum.item() / max(1, gap_frames), 4)} if pairs else {}),
                **({"val_kl_to_pool": evaluate.peakiness["val_kl_to_pool"],
                    "train_kl_pool_to_teachers": [round(v, 5) for v in (teacher_gap / teacher_frames.clamp(min=1)).tolist()]} if teachers else {}),
                **({"train_alignment_entropy_per_phone": round((entropy_sum / entropy_phones.clamp(min=1)).item(), 4)} if args.entropy_beta > 0 else {}))
            entropy_sum, entropy_phones = torch.zeros((), device=dev), torch.zeros((), device=dev)
            teacher_gap, teacher_frames = torch.zeros(len(teachers), device=dev), torch.zeros((), device=dev)
            gap_sum, gap_frames = torch.zeros((), device=dev), 0
            running, count = torch.zeros((), device=dev), 0
            grad_sum, grad_max = torch.zeros((), device=dev), torch.zeros((), device=dev)
            if args.stop_at_per and per <= args.stop_at_per:  # §4.76: this model is the run's checkpoint
                best = per
                model.save_pretrained(run_dir / "ckpt-best")
                log(stopped_at_step=step, val_per=round(per, 5), stop_at_per=args.stop_at_per)
                stopped = True
                break
            crit = evaluate(items["fr-val"])[1] if args.no_native else per
            if crit > args.guard * crit0:
                log(stopped=f"validation PER {crit:.3f} above {args.guard} x the base model's {crit0:.3f}")
                stopped = True
                break
    if stopped:
        break
    vloss, per = evaluate()
    peak = dict(evaluate.peakiness)
    fr = {"fr_val_per": round(evaluate(items["fr-val"])[1], 5)} if "fr-val" in items else {}
    log(epoch=epoch, val_loss=round(vloss, 4), val_per=round(per, 5), seconds=round(time.time() - t0), **peak, **fr)
    crit = fr["fr_val_per"] if args.no_native else per
    if args.stop_at_per and per <= args.stop_at_per:  # §4.76: this model is the run's checkpoint
        best = per
        model.save_pretrained(run_dir / "ckpt-best")
        log(stopped_at_epoch=epoch, step=step, val_per=round(per, 5), stop_at_per=args.stop_at_per)
        break
    if crit > args.guard * crit0:
        log(stopped=f"validation PER {crit:.3f} above {args.guard} x the base model's {crit0:.3f}")
        break
    if args.keep_epochs:
        model.save_pretrained(run_dir / f"ckpt-epoch{epoch}")
    if crit < best:
        best = crit
        model.save_pretrained(run_dir / "ckpt-best")

log(best_val_per=round(best, 5), base_val_per=round(crit0, 5), **({"criterion": "replay val"} if args.no_native else {}))
if not (run_dir / "ckpt-best").exists():
    log(note="no epoch beat the base model: nothing exported")
    sys.exit(0)
if args.no_export:
    sys.exit(0)


class Logits(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_values):
        return self.m(input_values).logits


final = load_ctc(run_dir / "ckpt-best").eval()
torch.onnx.export(Logits(final), (torch.randn(1, 16000 * 3),), str(run_dir / "model.onnx"), input_names=["input_values"],
                  output_names=["logits"], dynamic_axes={"input_values": {1: "samples"}, "logits": {1: "frames"}},
                  opset_version=17)
log(exported="model.onnx")
