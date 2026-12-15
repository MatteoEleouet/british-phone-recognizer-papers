"""Recognizer outputs (logits.py's raw logits) packed: one file per run and corpus, read in one call and moved to the GPU in one
copy, instead of one small file per recording (thousands of opens per readout, each one also scanned by the antivirus).

<out>/logits/<run>/<corpus>.pt holds {"keys": [key, ...], "offsets": int64 (N + 1) frame offsets, "logits": float32 frames x V},
key the recording's path under <out>/logits/<run>/<corpus>/ without « .bin » (e.g. « ABA_arctic_a0003-0 », or
« live-Freya/p01 » under ref). The corpus is the first folder under the run: saa, l2a, saa-others, live, ref, ... Written by
logits.py (add_to_pack), and by compact_logits.py for the runs written before (their files deleted once packed, COMPACTION.md).
A recording missing from its pack (or a run without packs) is read from its per-recording file (uint32 T, uint32 V, float32
T x V), the format the other writers (onnx_logits.py, external_logits.py, ...) still write.

    from logits_store import logits_gpu, raw_logits, has_logits
    lg = logits_gpu(out / "logits" / run / "l2a" / f"{uid}.bin")   # T x V float32 on the GPU (a view of the pack)
    lg = raw_logits(path)                                            # the same as a numpy array: gpu_score.raw_logits's drop-in

Packs live on the GPU, the least recently used dropped beyond LOGITS_GPU_GB (default 4) GB.
"""
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

DEV = "cuda"
BUDGET = float(os.environ.get("LOGITS_GPU_GB", "4")) * 2 ** 30
_packs = OrderedDict()  # (pack path, mtime) -> Pack


class Pack:
    def __init__(self, path):
        d = torch.load(path, weights_only=True)  # one read of the whole file
        self.flat = d["logits"].to(DEV)          # one copy to the GPU
        self.offsets = d["offsets"].tolist()
        self.index = {k: i for i, k in enumerate(d["keys"])}
        self.bytes = self.flat.numel() * self.flat.element_size()

    def get(self, key):
        i = self.index.get(key)  # a float16 pack (compact_logits.py) is read as float32, the type every reader expects
        return None if i is None else self.flat[self.offsets[i]:self.offsets[i + 1]].float()


def split(path):
    """A per-recording path -> (pack path, key), or None when it is not under <out>/logits/<run>/<corpus>/."""
    path = Path(path)
    for run_dir in path.parents:
        if run_dir.parent.name == "logits":
            rel = path.relative_to(run_dir).with_suffix("")
            if len(rel.parts) < 2:
                return None
            return run_dir / f"{rel.parts[0]}.pt", Path(*rel.parts[1:]).as_posix()
    return None


def pack_of(pack_path):
    """The pack at that path (loaded once while it is unchanged), or None."""
    try:
        mtime = pack_path.stat().st_mtime_ns
    except OSError:
        return None
    key = (str(pack_path), mtime)
    if key in _packs:
        _packs.move_to_end(key)
        return _packs[key]
    for k in [k for k in _packs if k[0] == str(pack_path)]:  # an older version of a pack rewritten since
        del _packs[k]
    p = _packs[key] = Pack(pack_path)
    while len(_packs) > 1 and sum(q.bytes for q in _packs.values()) > BUDGET:
        _packs.popitem(last=False)
    return p


def _from_pack(path):
    where = split(path)
    if where is None:
        return None
    p = pack_of(where[0])
    return None if p is None else p.get(where[1])


def has_logits(path):
    """Whether a recording has outputs, packed or in its own file."""
    return _from_pack(path) is not None or Path(path).exists()


def read_file(path):
    """A per-recording logits.py file (uint32 T, uint32 V, float32 T x V) as a float32 array."""
    raw = Path(path).read_bytes()
    T, V = np.frombuffer(raw[:8], dtype="<u4")
    return np.frombuffer(raw[8:], dtype="<f4").reshape(T, V)


def logits_gpu(path):
    """A recording's raw logits, T x V float32 on the GPU: a view of its pack, else read from its own file."""
    lg = _from_pack(path)
    return lg if lg is not None else torch.from_numpy(read_file(path).copy()).to(DEV)


def raw_logits(path):
    """gpu_score.raw_logits's drop-in: the same float32 array, from the pack when there is one."""
    lg = _from_pack(path)
    return read_file(path) if lg is None else lg.cpu().numpy()


def split_key(run_dir, path):
    """A recording's per-recording path under run_dir -> (corpus, key in its pack)."""
    rel = Path(path).relative_to(run_dir).with_suffix("")
    return rel.parts[0], Path(*rel.parts[1:]).as_posix()


_keys = {}


def packed_keys(run_dir, corpus):
    """The keys of a corpus's pack (empty without one), read once while the pack is unchanged."""
    p = Path(run_dir) / f"{corpus}.pt"
    try:
        k = (str(p), p.stat().st_mtime_ns)
    except OSError:
        return set()
    if k not in _keys:
        _keys[k] = set(torch.load(p, weights_only=True, mmap=True)["keys"])
    return _keys[k]


def keys_of(run_dir, corpus):
    """A corpus's recordings, sorted: the keys of its pack plus those still in their own file."""
    folder = Path(run_dir) / corpus
    files = {p.relative_to(folder).with_suffix("").as_posix() for p in folder.rglob("*.bin")} if folder.is_dir() else set()
    return sorted(packed_keys(run_dir, corpus) | files)


def add_to_pack(run_dir, corpus, new):
    """Adds {key: T x V float32 CPU tensor} to a corpus's pack (created if needed, in the pack's own type, keys sorted): the
    pack is written whole, then renamed over the former one, so that a reader never sees half of it."""
    target = Path(run_dir) / f"{corpus}.pt"
    rows = {}
    if target.exists():
        d = torch.load(target, weights_only=True)
        o = d["offsets"].tolist()
        rows = {k: d["logits"][o[i]:o[i + 1]] for i, k in enumerate(d["keys"])}
    dtype = next(iter(rows.values())).dtype if rows else torch.float32
    rows.update({k: v.to(dtype) for k, v in new.items()})
    keys = sorted(rows)
    offsets = torch.tensor(np.concatenate([[0], np.cumsum([len(rows[k]) for k in keys])]), dtype=torch.long)
    tmp = target.with_suffix(".pt.tmp")
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"keys": keys, "offsets": offsets, "logits": torch.cat([rows[k] for k in keys])}, tmp)
    tmp.replace(target)
