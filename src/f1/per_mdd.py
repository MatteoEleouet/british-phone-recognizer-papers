# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED (measure.sh, 2026-12-14): normalisation, HuBERT, neighbours, votes on CUDA; per-mdd.json not bit-identical (0.12 % of phones at 8 files per batch, 0.04 % at 1).
"""PER-MDD (Tu et al., arXiv:2511.20107) as its paper describes it, for METHODOLOGY.md §4.34: each 20 ms frame of a learner
takes the commonest label among its 10 nearest neighbours in a pool of phone embeddings (500 annotated training files, the
middle frame of each phone), none when no neighbour reaches a cosine of 0.7; repeats merged. Also with the neighbours taken
from other sentences only, and with the whole training part.

On the GPU, BATCH files at a time (similar lengths together): the waveforms normalised, HuBERT's frames (padded batch with its
attention mask; each file keeps its own number of frames), the similarities to the pool, the neighbours and the vote for every
frame of the batch at once. The vote is collections.Counter's: among the neighbours that reach the limit, the label given most
often; a tie goes to the label met first in the order of decreasing similarity (Counter.most_common's).

Usage (run.sh): python per_mdd.py /data /out [files per batch, default 8]   Writes <out>/l2a/per-mdd.json {variant: {file: phones}}.
"""
import io
import json
import random
import sys
from pathlib import Path

try:
    from gpu_bootstrap import blocking_sync
    blocking_sync()  # the CPU sleeps while it waits for the GPU
except ImportError:
    pass
import pyarrow.parquet as pq
import soundfile as sf
import torch
from transformers import HubertForCTC

data, out = Path(sys.argv[1]), Path(sys.argv[2]); K, LIMIT = 10, 0.7
BATCH = int(sys.argv[3]) if len(sys.argv) > 3 else 8  # files per batch
model = HubertForCTC.from_pretrained("facebook/hubert-large-ls960-ft").hubert.to("cuda").eval()
sentence = lambda r: r["transcript"].lower().strip(" .")


@torch.no_grad()
def frames(rows):
    """Each file's HuBERT frames, L2-normalised (frames x 1024), from one padded batch: the waveform to zero mean and unit
    variance (torch's variance, as before), the padding masked, the frames past each file's own length dropped."""
    xs = []
    for r in rows:
        x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32"); assert sr == 16000
        x = torch.from_numpy(x).cuda(); x = x if x.ndim == 1 else x.mean(1); xs.append((x - x.mean()) / (x.var() + 1e-7).sqrt())
    lengths = torch.tensor([len(x) for x in xs], device="cuda")
    batch = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True)
    mask = (torch.arange(batch.shape[1], device="cuda")[None] < lengths[:, None]).long()
    h = torch.nn.functional.normalize(model(batch, attention_mask=mask).last_hidden_state.float(), dim=-1)
    n = model._get_feat_extract_output_lengths(lengths).tolist()
    return [h[i, :n[i]] for i in range(len(xs))]


def batches(rows):
    """Indices of rows in batches of BATCH, by length of the recording."""
    by = sorted(range(len(rows)), key=lambda i: len(rows[i]["audio"]["bytes"]))
    return [by[s:s + BATCH] for s in range(0, len(by), BATCH)]


@torch.no_grad()
def vote(values, labels):
    """Counter(labels of the neighbours whose similarity reaches LIMIT).most_common(1) for every frame (rows, neighbours in
    decreasing similarity): the label index, -1 when no neighbour reaches the limit."""
    ok = values.double() >= LIMIT
    count = ((labels[:, :, None] == labels[:, None, :]) & ok[:, None, :]).sum(2)  # how often each neighbour's label is given
    key = torch.where(ok, count * (K + 1) + (K - torch.arange(K, device=labels.device)), -1)  # most votes, then met first
    return torch.where(ok.any(1), labels.gather(1, key.argmax(1)[:, None])[:, 0], -1)


columns = ["speaker_id", "utterance_id", "transcript", "audio", "phonemes"]
train, test = (pq.read_table(data / "l2arctic-manual" / f"{s}.parquet", columns=columns).to_pylist() for s in ("train", "test"))
order = list(range(len(train))); random.Random(0).shuffle(order); texts = {t: i for i, t in enumerate(sorted({sentence(r) for r in train}))}
middle = {}
for b in batches([train[i] for i in order]):
    for n, h in zip(b, frames([train[order[n]] for n in b])):
        middle[n] = h[torch.tensor([min(len(h) - 1, int((p["start"] + p["end"]) / 2 / 0.02)) for p in train[order[n]]["phonemes"]], device="cuda")].half()
pool, labels, source, file_no = [], [], [], []
for n, i in enumerate(order):
    r = train[i]; pool.append(middle.pop(n))
    labels += [p["phoneme"] for p in r["phonemes"]]; source += [texts[sentence(r)]] * len(r["phonemes"]); file_no += [n] * len(r["phonemes"])
names = sorted(set(labels)); pool = torch.cat(pool); lab = torch.tensor([names.index(x) for x in labels]).cuda(); source = torch.tensor(source).cuda(); file_no = torch.tensor(file_no).cuda()
print(len(labels), "phones in the whole pool,", int((file_no < 500).sum()), "in 500 files,", len(names), "labels", flush=True)
VARIANTS = {"as the paper": (500, False), "other sentences only": (500, True), "whole training part": (10 ** 9, False), "whole training part, other sentences only": (10 ** 9, True)}
said_by = {}
with torch.no_grad():
    for b in batches(test):
        hs = frames([test[i] for i in b]); counts = torch.tensor([len(h) for h in hs], device="cuda")
        sim = torch.cat(hs).half() @ pool.T
        row_file = torch.repeat_interleave(torch.arange(len(b), device="cuda"), counts)
        own = torch.tensor([texts.get(sentence(test[i]), -1) for i in b], device="cuda")[row_file]
        first = torch.ones(len(row_file), dtype=torch.bool, device="cuda"); first[1:] = row_file[1:] != row_file[:-1]
        for v, (files, others) in VARIANTS.items():
            drop = (file_no >= files)[None, :] | ((source[None, :] == own[:, None]) & others)
            top = sim.masked_fill(drop, -2.0).topk(K, 1)
            said = vote(top.values, lab[top.indices])
            prev = torch.where(first, -1, torch.cat([said.new_full((1,), -1), said[:-1]]))
            keep = (said >= 0) & (said != prev)  # repeats merged (a frame with no label between two breaks them)
            got = [[] for _ in b]
            for f, p in zip(row_file[keep].tolist(), said[keep].tolist()):
                got[f].append(names[p])
            for i, g in zip(b, got):
                said_by.setdefault(i, {})[v] = g
res = {v: {f"{r['speaker_id']}_{r['utterance_id']}": said_by[i][v] for i, r in enumerate(test)} for v in VARIANTS}
(out / "l2a" / "per-mdd.json").write_text(json.dumps(res), encoding="utf8"); print({v: sum(map(len, x.values())) for v, x in res.items()}, "phones said;", sum(len(r["phonemes"]) for r in test), "heard by the annotators")
