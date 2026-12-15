"""Check of finetune.py's --distill option (METHODOLOGY.md §4.60), without training: the option must leave a run that does not
use it unchanged, and a run that uses it must see the batches of the same command without it.

finetune.py is run three times, each in its own interpreter, with every model replaced by a stand-in (one weight; its forward
draws from the torch generator in training mode as dropout would; loading a checkpoint draws from it too, as loading a
Hugging Face checkpoint can), with the real data, the real batching and the real optimiser and schedule, over every step of
k-synth-cl11-s0's command (2 720 steps, 4 epochs, the validations included):
  before:      the previous finetune.py (git HEAD before §4.60, saved by the caller as <before>), the command;
  after:       the new finetune.py, the same command;
  distilling:  the new finetune.py, the same command with --distill k-synth-a3m-cl11-s0@a3-9-16,k-synth-cl11-s0.
At every call of the student a record: mode, a fingerprint of the audio, padding mask and labels it was given, and of the states
of the four random generators (Python, NumPy, torch CPU, torch CUDA). before and after must agree on every record; distilling
must agree with before on the audio, the mask and the generators of every call (its training calls carry no labels, and its
validations also run the teachers, which draw nothing in evaluation mode).

Usage (run.sh): python distill_check.py /data /out <before.py>   (runs go to a temporary folder; nothing is written under /out)
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

COMMAND = ["--name", "check", "--fp32", "--batch-seconds", "100", "--no-augment", "--no-export", "--lr", "5e-6", "--steps", "2720",
           "--seed", "0", "--init", "k-head-cl11-s0", "--native-set", "cl11", "--replay-fr", "0.5", "--replay-set", "synth-cl11"]
DISTILL = ["--distill", "k-synth-a3m-cl11-s0@a3-9-16,k-synth-cl11-s0"]

RUNNER = r'''
import hashlib, json, random, sys, types
import numpy as np, torch
records = open(sys.argv[1], "w", buffering=1)  # one line at a time: nothing lost at exit
def h(b): return hashlib.sha1(b).hexdigest()[:16]
def generators():
    return [h(repr(random.getstate()).encode()), h(np.random.get_state()[1].tobytes()), h(torch.random.get_rng_state().numpy().tobytes()),
            h(b"".join(s.numpy().tobytes() for s in torch.cuda.get_rng_state_all()))]
def fp(t): return None if t is None else h(t.detach().cpu().numpy().tobytes())
class Out:
    def __init__(self, loss, logits): self.loss, self.logits = loss, logits
class Stand(torch.nn.Module):
    def __init__(self, student):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(1))
        self.student = student
        self.config = types.SimpleNamespace(pad_token_id=0, vocab_size=392)
        self.wav2vec2 = types.SimpleNamespace(encoder=types.SimpleNamespace(layers=torch.nn.ModuleList([torch.nn.Identity() for _ in range(24)])))
        torch.rand(4)  # loading draws from the generator
    def freeze_feature_encoder(self): pass
    def save_pretrained(self, *a, **k): pass
    def _get_feat_extract_output_lengths(self, n): return n // 320
    def forward(self, x, attention_mask=None, labels=None):
        if self.student:
            records.write(json.dumps(["train" if self.training else "eval", fp(x), fp(attention_mask), fp(labels), generators()]) + "\n")
        if self.training:
            torch.rand(8, device=x.device)  # dropout's draws
        T = x.shape[1] // 320
        logits = torch.zeros(x.shape[0], T, 392, device=x.device) + self.w * 0
        logits[..., 0] += 5.0
        loss = (self.w * x.float().abs().mean()).sum() * 10
        return Out(loss if labels is not None else None, logits)
calls = {"n": 0}
def load_ctc(source, *a, **k):
    calls["n"] += 1
    return Stand(student=calls["n"] == 1)
fake = types.ModuleType("layer_probe")
fake.load_ctc = load_ctc
fake.limit_attention = lambda encoder, k, first, last: []
sys.modules["layer_probe"] = fake
torch.onnx.export = lambda *a, **k: None
source, argv = sys.argv[2], sys.argv[3:]
sys.argv = [source] + argv
code = compile(open(source, encoding="utf8").read(), source, "exec")
try:
    exec(code, {"__name__": "__main__", "__file__": source})
except SystemExit:  # finetune.py ends with sys.exit when there is nothing to export
    pass
records.write(json.dumps(["end", None, None, None, generators()]) + "\n")
records.close()
'''


def run(tmp, source, extra):
    path = Path(tmp) / f"{len(os.listdir(tmp))}.jsonl"
    runner = Path(tmp) / "runner.py"
    runner.write_text(RUNNER, encoding="utf8")
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONPATH="/src:/src/src:/src/src/core")
    subprocess.run([sys.executable, str(runner), str(path), source, sys.argv[1], str(Path(tmp) / "out")] + COMMAND + extra,
                   check=True, env=env, cwd="/src", stdout=subprocess.DEVNULL)
    return [json.loads(l) for l in path.read_text(encoding="utf8").splitlines()]


def main():
    out, before = Path(sys.argv[2]), sys.argv[3]
    with tempfile.TemporaryDirectory() as tmp:
        o = Path(tmp) / "out" / "asr"; (o / "runs").mkdir(parents=True)
        for p in (out / "asr").iterdir():
            if p.name != "runs":
                (o / p.name).symlink_to(p)
        a = run(tmp, before, [])
        b = run(tmp, "/src/src/finetune.py", [])
        c = run(tmp, "/src/src/finetune.py", DISTILL)
    same = lambda r, s: [r[0], r[1], r[2], r[4]] == [s[0], s[1], s[2], s[4]]
    report = {"calls of the student": {"before": len(a), "after": len(b), "distilling": len(c)},
              "training calls": sum(r[0] == "train" for r in a),
              "before = after, every record (audio, mask, labels, generators)": a == b,
              "before = distilling, every call (audio, mask, generators)": len(a) == len(c) and all(same(r, s) for r, s in zip(a, c)),
              "first difference before/distilling": next((i for i, (r, s) in enumerate(zip(a, c)) if not same(r, s)), None),
              "distilling: training calls without labels": all(r[3] is None for r in c if r[0] == "train"),
              "calls by mode": {k: {m: sum(r[0] == m for r in x) for m in ("train", "eval", "end")} for k, x in (("before", a), ("distilling", c))}}
    print(json.dumps(report, indent=1), flush=True)
    assert report["before = after, every record (audio, mask, labels, generators)"] and report["before = distilling, every call (audio, mask, generators)"]


if __name__ == "__main__":
    main()
