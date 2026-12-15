# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED
"""Does a recognizer write a sound it cannot hear? (METHODOLOGY.md §4.50). In the Speech Accent Archive's natives reading
the paragraph, one sound in six is replaced by digital silence; a silenced sound is « written » when the recognizer gives
the expected phone a posterior above LIMIT in some frame of its span. Places come from the base's alignment of the
untouched recording (gpu_score.frame_tokens on the GPU: saa_common.viterbi's recursion), the same for every recognizer.
Inference, alignment and the counts all run on the GPU.

Usage (run.sh): python silence_probe.py /data /out <name> [hub id of a CTC wav2vec 2.0 | @a<k>-<first>-<last> after the name]
Writes <out>/saa/silence/<name>.json: per speaker, the numbers of sounds silenced, written when silenced, written when heard,
and written both times (a recognizer that writes the expected phone more often on untouched speech has more to keep).
"""
import json
import sys
from pathlib import Path

import soundfile as sf
import torch

from gpu_score import frame_tokens, log_post, raw_logits
from layer_probe import limit_attention, load_ctc
from saa_common import paragraph_reading, recognizer_vocab, spell, vocab_of

data, out, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
BASE, FRAME, EVERY, LIMIT = "facebook/wav2vec2-xlsr-53-espeak-cv-ft", 320, 6, 0.5
run, _, window = name.partition("@a")
dev = "cuda"


def recognizer():
    if len(sys.argv) > 4:
        from transformers import AutoModelForCTC
        return AutoModelForCTC.from_pretrained(sys.argv[4])
    return load_ctc(BASE if run == "base" else str(out / "asr" / "runs" / run / "ckpt-best"))


def aligned_units(people, units, vocab, blank):
    """Per speaker, each unit's « first » and « last » frame under the base's forced alignment of the untouched recording (every
    speaker in one batched call). As the former code read saa_common.viterbi's lists (each token's frames listed from the last to
    the first), a unit's « first » frame is the last frame of its first aligned token and its « last » frame the first frame of
    its last aligned token; kept as it was, so that the published counts stay those of this rule."""
    assert blank == 0, "frame_tokens takes the blank in column 0"
    tokens, owner = [], []
    for k, unit in enumerate(units):
        spelled = spell(unit, vocab)
        tokens += spelled
        owner += [k] * len(spelled)
    lps = [log_post(raw_logits(out / "logits" / "base" / corpus / f"{speaker}.bin")) for corpus, speaker in people]
    result = []
    for aligned in frame_tokens(lps, [tokens] * len(people)):
        on = aligned >= 0
        tok, frame = aligned[on], torch.nonzero(on)[:, 0]
        top = torch.full((len(tokens),), -1, dtype=torch.long, device=dev).scatter_reduce_(0, tok, frame, "amax").tolist()
        bottom = torch.full((len(tokens),), len(aligned), dtype=torch.long, device=dev).scatter_reduce_(0, tok, frame, "amin").tolist()
        first, last = {}, {}
        for k, t in zip(owner, range(len(tokens))):
            if top[t] >= 0:
                first.setdefault(k, top[t])
                last[k] = bottom[t]
        result.append((first, last))
    return result


def spans(first, last, n_units, frames):
    """For each unit, the frames from the middle of the gap before its first spike to the middle of the gap after its last one."""
    result = []
    for k in range(n_units):
        if k not in first:
            result.append(None)
            continue
        before = max((last[j] for j in last if j < k), default=first[k] - 2)
        after = min((first[j] for j in first if j > k), default=last[k] + 2)
        result.append((max(0, (before + first[k] + 1) // 2), min(frames, (last[k] + after) // 2 + 1)))
    return result


def audio(corpus, speaker):
    x = torch.as_tensor(sf.read(out / corpus / "wav" / f"{speaker}.wav", dtype="float32")[0], device=dev)
    x = x if x.ndim == 1 else x.mean(1)
    return (x - x.mean()) / torch.sqrt(x.var(unbiased=False) + 1e-7)


units = paragraph_reading(data)[0]
base_vocab, base_blank = vocab_of(data, "base")
vocab, _ = recognizer_vocab(data, out, run)
expected = [spell(unit, vocab) for unit in units]
uk = json.loads((out / "saa" / "speakers.json").read_text(encoding="utf8"))
abroad = json.loads((out / "saa-natives" / "speakers.json").read_text(encoding="utf8"))
people = [("saa", s) for s in sorted(uk) if "uk" in uk[s]["groups"]] + [("saa-natives", s) for s in sorted(abroad) if abroad[s]["country"] == "usa"]
model = recognizer().to(dev).eval()
if window:
    limit_attention(model.wav2vec2.encoder, *map(int, window.split("-")))


@torch.no_grad()
def posteriors(x):
    return model(x[None]).logits[0].float().softmax(-1)


report = {}
for n, ((corpus, speaker), (first, last)) in enumerate(zip(people, aligned_units(people, units, base_vocab, base_blank))):
    x = audio(corpus, speaker)
    heard = posteriors(x)
    place = spans(first, last, len(units), len(heard))
    chosen = [k for k in range(n % EVERY, len(units), EVERY) if place[k] is not None]
    silenced = x.clone()
    for k in chosen:
        silenced[place[k][0] * FRAME:place[k][1] * FRAME] = 0.0
    quiet = posteriors(silenced)
    # Each chosen sound's expected tokens (vocabulary x sounds) and span (frames x sounds), for all chosen sounds at once.
    expect = torch.zeros((heard.shape[1], len(chosen)), dtype=torch.bool, device=dev)
    expect[[v for k in chosen for v in expected[k]], [c for c, k in enumerate(chosen) for _ in expected[k]]] = True
    t = torch.arange(len(heard), device=dev)[:, None]
    inside = (t >= torch.tensor([place[k][0] for k in chosen], device=dev)) & (t < torch.tensor([place[k][1] for k in chosen], device=dev))

    def written(p):
        """Whether the expected phone's posterior passes LIMIT in some frame of each chosen sound's span (one per sound)."""
        return torch.where(expect[None] & inside[:, None], p[:, :, None], -torch.inf).amax((0, 1)) > LIMIT
    w_quiet, w_heard = written(quiet), written(heard)
    report[speaker] = {"group": "uk" if corpus == "saa" else "usa", "silenced": len(chosen),
                       "written when silenced": int(w_quiet.sum()), "written when heard": int(w_heard.sum()),
                       "written both times": int((w_quiet & w_heard).sum())}
target = out / "saa" / "silence" / f"{name}.json"
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(report), encoding="utf8")
total = lambda key: sum(r[key] for r in report.values())
print(name, "silenced", total("silenced"), "| written when silenced", round(total("written when silenced") / total("silenced"), 4),
      "| written when heard", round(total("written when heard") / total("silenced"), 4),
      "| kept under silence, of those written when heard", round(total("written both times") / total("written when heard"), 4), flush=True)
