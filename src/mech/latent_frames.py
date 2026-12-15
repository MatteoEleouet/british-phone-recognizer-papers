# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# GPU-VERIFIED
"""Where each speaker's sounds lie inside an encoder (METHODOLOGY.md §4.40): the hidden states of every layer at the
centre of each sound of the Speech Accent Archive's paragraph, for every transcribed speaker (natives of the United
Kingdom and of other countries, French learners, the 972 learners of other first languages).

Everyone reads the same text, so a difference between two groups at one sound is not a difference of words. The centre
of a sound comes from the base recognizer's outputs for every encoder, as a position in samples; each encoder is read at
its frame nearest to it, so all encoders are read at the same instants. Each layer is reduced to DIM principal
components of the speaker-centred frames; the speaker's mean frame is kept in the same space, so an analysis can remove
it or not. The encoder runs twice, once for the components and once to project on them, so that no encoder's frames
need to be held anywhere (Whisper large's would take 22 GB in half precision). The CTC alignment that places the sounds
(gpu_score.frame_tokens, saa_common.viterbi's recursion), the encoders and the components all run on the GPU.

Usage (run.sh): python latent_frames.py /data /out <name> [hub id]
    name: base, a run of asr/runs, any name with a hub id of a CTC wav2vec 2.0 model (e.g. timit-xlsr vitouphy/...),
    or one of WHISPER
Writes <out>/latent/<name>.npz: frames (speakers x units x layers x DIM, float16, NaN where a sound cannot be placed),
means (speakers x layers x DIM), kept (layers: share of the variance in the DIM components), speakers, corpora.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from gpu_score import frame_tokens, log_post, raw_logits
from saa_common import paragraph_reading, spell, vocab_of

BASE = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
WHISPER = {"whisper-small": "openai/whisper-small", "whisper-large-v3": "openai/whisper-large-v3"}
DIM, EDGE, FRAME, RATE = 128, 240, 320, 16000
WINDOW, SHIFT = 30 * RATE, 15 * RATE  # Whisper's input, and the shift of its second windowing
dev = "cuda"


def spike_frames(lps, tokens):
    """Each token's spike under the forced alignment, for many recordings at once (gpu_score.frame_tokens, batched): among the
    token's frames, the one where its own log posterior is highest (a tie goes to the later frame, as the former code read
    saa_common.viterbi's lists, last frame first); None without frames. lps: T x V log posteriors (CUDA, float64, blank in
    column 0), one per recording; the same tokens for all."""
    ids = torch.tensor(tokens, device=dev)
    result = []
    for logp, aligned in zip(lps, frame_tokens(lps, [tokens] * len(lps))):
        on = aligned >= 0
        tok, frame = aligned[on], torch.nonzero(on)[:, 0]
        value = logp[frame, ids[tok]]
        best = torch.full((len(tokens),), -torch.inf, dtype=value.dtype, device=dev).scatter_reduce_(0, tok, value, "amax")
        top = value == best[tok]
        spike = torch.full((len(tokens),), -1, dtype=torch.long, device=dev).scatter_reduce_(0, tok[top], frame[top], "amax")
        result.append([None if s < 0 else s for s in spike.tolist()])
    return result


def centres(spike_frame, samples):
    """The frame at the middle of each token, from the base recognizer's CTC spikes (spike_frames); None where it cannot be
    placed. Same rule as feature_map.py."""
    spikes = [None if f is None else f * FRAME + 200 for f in spike_frame]
    frames, last = [], None
    for spike in spikes:
        if spike is None:
            frames.append(None)
            continue
        start, end = (last + EDGE if last is not None else spike - 1600), spike + EDGE
        last = spike
        frames.append(max(0, round(((max(start, 0) + min(end, samples)) // 2 - 200) / FRAME)))
    return frames


def unit_frames(out, people, units, vocab, blank, block=48):
    """For each speaker, one frame of the base's 20 ms grid per unit of the paragraph (frame f centred at sample f * 320 +
    200): the centre of its first token. The alignments run block speakers at a time."""
    assert blank == 0, "frame_tokens takes the blank in column 0"
    tokens, owner = [], []
    for k, unit in enumerate(units):
        spelled = spell(unit, vocab)
        tokens += spelled
        owner += [k] * len(spelled)
    result = []
    for start in range(0, len(people), block):
        part = people[start:start + block]
        lps = [log_post(raw_logits(out / "logits" / "base" / corpus / f"{speaker}.bin")) for corpus, speaker in part]
        for (corpus, speaker), spike_frame in zip(part, spike_frames(lps, tokens)):
            first = {}
            for k, frame in zip(owner, centres(spike_frame, sf.info(str(out / corpus / "wav" / f"{speaker}.wav")).frames)):
                first.setdefault(k, frame)
            result.append([first.get(k) for k in range(len(units))])
        del lps
    return result


def audio(out, corpus, speaker):
    """The recording as stored (16 kHz, mono); each encoder scales it its own way."""
    x, rate = sf.read(out / corpus / "wav" / f"{speaker}.wav", dtype="float32")
    assert rate == RATE
    return x if x.ndim == 1 else x.mean(axis=1)


def nearest(frame_centres, at):
    """Index of the frame centred nearest each position (samples); the first one on a tie."""
    centre, at = torch.as_tensor(np.asarray(frame_centres), device=dev), torch.as_tensor(np.asarray(at), device=dev)
    return (centre[None, :] - at[:, None]).abs().argmin(1).tolist()


class Wav2Vec2:
    """A CTC wav2vec 2.0 encoder on the whole recording, normalised as in its training: frame f centred at sample
    f * 320 + 200."""
    def __init__(self, model):
        self.model = model.to(dev).eval()

    def views(self, x):
        x = torch.as_tensor(x, device=dev)
        x = (x - x.mean()) / torch.sqrt(x.var(unbiased=False) + 1e-7)
        return [torch.stack(self.model(x[None], output_hidden_states=True).hidden_states)[:, 0].float()]

    def places(self, views, samples, at):
        return [[(0, j)] for j in nearest(np.arange(views[0].shape[1]) * FRAME + 200, at)]

    def spans(self, views, samples):
        return [(0, np.arange(views[0].shape[1]))]


class Whisper:
    """Whisper's encoder: 30 s windows of log-mel (the last one padded), 1 500 frames each. Mel frame m is centred at
    sample 160 m of its window (STFT of 400 samples, hop 160, centred); conv1 (kernel 3, stride 1, padding 1) keeps that
    grid and conv2 (kernel 3, stride 2, padding 1) centres its frame j on mel frame 2 j: frame j is centred at sample
    320 j of its window. The feature extractor gets the raw waveform (it sets its own scale). Two windowings: consecutive
    windows from the start, and the same shifted by 15 s (a first window of 15 s); each sound is read in the one where
    it lies farther from a seam, a cut inside the recording."""
    def __init__(self, hub):
        from transformers import WhisperFeatureExtractor, WhisperModel
        self.features = WhisperFeatureExtractor.from_pretrained(hub)
        self.model = WhisperModel.from_pretrained(hub).encoder.to(dev).eval()

    @staticmethod
    def windowings(samples):
        """Each windowing's windows (start, end) in samples, in the order of views."""
        starts = [list(range(0, samples, WINDOW)), [0] + list(range(SHIFT, samples, WINDOW))]
        return [list(zip(s, s[1:] + [samples])) for s in starts]

    def views(self, x):
        windows = [x[a:b] for windowing in self.windowings(len(x)) for a, b in windowing]
        features = self.features(windows, sampling_rate=RATE, return_tensors="pt").input_features.to(dev)
        hidden = torch.stack(self.model(features, output_hidden_states=True).hidden_states).float()  # layers x windows x frames x size
        return list(hidden.transpose(0, 1))

    def places(self, views, samples, at):
        windowings = self.windowings(samples)
        seams = np.array([[min((abs(s - a) for a, _ in windowing[1:]), default=math.inf) for s in at] for windowing in windowings])
        first = np.cumsum([0] + [len(w) for w in windowings])  # index of each windowing's first view
        chosen = []
        for s, w in zip(at, seams.argmax(0)):
            i = max(k for k, (a, _) in enumerate(windowings[w]) if a <= s)
            a, b = windowings[w][i]
            chosen.append([(first[w] + i, int(np.clip(round((s - a) / FRAME), 0, math.ceil((b - a) / FRAME) - 1)))])
        return chosen

    def spans(self, views, samples):
        return [(i, np.arange(math.ceil((b - a) / FRAME))) for i, (a, b) in enumerate(self.windowings(samples)[0])]


def encoder(out, name, hub=None):
    if name in WHISPER:
        return Whisper(WHISPER[name])
    from layer_probe import load_ctc
    if hub:
        from transformers import AutoModelForCTC
        return Wav2Vec2(AutoModelForCTC.from_pretrained(hub).wav2vec2)
    return Wav2Vec2(load_ctc(BASE if name == "base" else str(out / "asr" / "runs" / name / "ckpt-best")).wav2vec2)


def read(enc, x, at):
    """States at positions at (samples): layers x positions x size, and the speaker's mean state (layers x size)."""
    views = enc.views(x)
    first = np.cumsum([0] + [v.shape[1] for v in views])  # each view's first frame once the views are put end to end
    places = enc.places(views, len(x), at)
    width = max(len(place) for place in places)
    index = torch.tensor([[first[v] + j for v, j in place] + [0] * (width - len(place)) for place in places], device=dev)
    weight = torch.tensor([[1 / len(place)] * len(place) + [0] * (width - len(place)) for place in places], device=dev)
    frames = torch.cat(views, 1)  # layers x frames x size
    picked = (frames[:, index] * weight[None, :, :, None]).sum(2) if width > 1 else frames[:, index[:, 0]]
    return picked, torch.cat([views[v][:, f] for v, f in enc.spans(views, len(x))], 1).mean(1)


def main(data, out, name, hub):
    units = paragraph_reading(data)[0]
    vocab, blank = vocab_of(data, "base")
    people = [(corpus, s) for corpus in ("saa", "saa-others", "saa-natives") for s in sorted(json.loads((out / corpus / "speakers.json").read_text(encoding="utf8")))]
    with torch.no_grad():
        places = unit_frames(out, people, units, vocab, blank)
    enc = encoder(out, name, hub)

    def speakers(what):
        """Each speaker's row, its placed units, their states and the speaker's mean state."""
        with torch.no_grad():
            for n, (corpus, speaker) in enumerate(people):
                x = audio(out, corpus, speaker)
                at = places[n]
                placed = [k for k, f in enumerate(at) if f is not None]
                yield (n, placed, *read(enc, x, np.array([at[k] for k in placed]) * FRAME + 200))
                if n % 100 == 0:
                    print(name, what, n, "of", len(people), flush=True)

    # First pass: the covariance of the speaker-centred states at the placed units, from running sums in double precision.
    scatter = total = None
    count, means = 0, []
    for n, placed, picked, mean in speakers("components"):
        centred = (picked - mean[:, None]).double()
        if scatter is None:
            scatter, total = torch.zeros(centred.shape[0], centred.shape[2], centred.shape[2], dtype=torch.float64, device=dev), 0
        scatter += centred.transpose(1, 2) @ centred
        total = total + centred.sum(1)
        count += len(placed)
        means.append(mean)
    values, vectors = torch.linalg.eigh((scatter - total[:, :, None] * total[:, None, :] / count) / (count - 1))
    axes = vectors[:, :, -DIM:].flip(2).float()  # layers x size x DIM
    kept = (values[:, -DIM:].sum(1) / values.sum(1)).cpu().numpy().astype(np.float32)
    for layer, share in enumerate(kept):
        print(name, "layer", layer, "variance kept", round(float(share), 3), flush=True)

    # Second pass: the states projected on the components.
    reduced = np.full((len(people), len(units), len(kept), DIM), np.nan, dtype=np.float16)
    for n, placed, picked, _ in speakers("projections"):
        reduced[n, placed] = (picked @ axes).transpose(0, 1).half().cpu().numpy()
    reduced_means = torch.einsum("pls,lsd->pld", torch.stack(means), axes).cpu().numpy()

    target = out / "latent" / f"{name}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, frames=reduced, means=reduced_means, kept=kept, speakers=np.array([s for _, s in people]), corpora=np.array([c for c, _ in people]))
    print(name, "latent frames written:", reduced.shape, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
