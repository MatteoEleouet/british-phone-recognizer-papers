# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED: the recursion, torch's CTC and the enumerated alignments on CUDA (2026-12-14: log p within 2e-6, entropy within 1.3e-5).
"""Checks finetune.py's alignment_entropy (METHODOLOGY.md §4.69) before its run: on small random batches, log p(l|x) against
torch's CTC loss, and the entropy over alignments against an enumeration of every alignment (all T-frame paths of the extended
label sequence), and the gradient is finite. The function is read from finetune.py's source (finetune.py trains when imported).

Usage (run.sh): python check_entropy_ctc.py /data /out
"""
import ast
import itertools
from pathlib import Path

import torch

src = (Path(__file__).resolve().parent.parent / "finetune.py").read_text(encoding="utf8")
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "alignment_entropy")
scope = {"torch": torch}
exec(compile(ast.Module(body=[fn], type_ignores=[]), "finetune.py", "exec"), scope)
alignment_entropy = scope["alignment_entropy"]
dev = "cuda"
torch.manual_seed(0)


def collapse(path, blank):
    out, prev = [], None
    for s in path:
        if s != prev and s != blank:
            out.append(s)
        prev = s
    return out


worst = {"log p": 0.0, "entropy": 0.0}
for trial in range(6):
    B, T, V, blank = 3, 6, 4, 0
    logits = (torch.randn(B, T, V, device=dev) * 2).requires_grad_(True)
    frames = torch.tensor([6, 5, 4], device=dev)
    y = torch.full((B, 3), -100, dtype=torch.long, device=dev)
    lens = [3, 2, 1] if trial % 2 == 0 else [2, 2, 2]
    for b, n in enumerate(lens):
        y[b, :n] = torch.randint(1, V, (n,), device=dev)
    if trial == 1:
        y[0, :2] = 2  # a repeated label: the skip is forbidden
    H, log_p = alignment_entropy(logits, frames, y, blank)
    lp = logits.log_softmax(-1)
    ctc = torch.nn.functional.ctc_loss(lp.transpose(0, 1), torch.cat([y[b, :n] for b, n in enumerate(lens)]), frames, torch.tensor(lens, device=dev),
                                       blank=blank, reduction="none")
    for b, n in enumerate(lens):
        target = y[b, :n].tolist(); t_b = int(frames[b])
        paths = torch.tensor([p for p in itertools.product(range(V), repeat=t_b) if collapse(p, blank) == target], device=dev)
        lpp = lp[b, torch.arange(t_b, device=dev)[None], paths].sum(1).double()  # every alignment's log probability at once
        total = torch.logsumexp(lpp, 0)
        q = (lpp - total).exp()
        ent = -(q * (lpp - total)).sum()
        worst["log p"] = max(worst["log p"], abs(float(log_p[b]) + float(ctc[b])), abs(float(log_p[b]) - float(total)))
        worst["entropy"] = max(worst["entropy"], abs(float(H[b]) - float(ent)))
    (H.sum() - log_p.sum()).backward()
    assert torch.isfinite(logits.grad).all(), "non-finite gradient"
print("largest differences:", worst, flush=True)
assert worst["log p"] < 1e-3 and worst["entropy"] < 1e-3, worst
print("alignment_entropy agrees with CTC and with the enumeration", flush=True)
