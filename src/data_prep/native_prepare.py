# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""More British natives for the scaling rounds (METHODOLOGY.md §4.21): VCTK 0.92's English-accented speakers (first
microphone) and OpenSLR 83's midlands and northern speakers, as 16 kHz audio with the base model's fp32 outputs, which
the application's asr_labels.ts turns into labels exactly as for the first natives (the app's British reading, its variants
chosen on the base model's outputs; utterances with a word the lexicon lacks are dropped).

VCTK's first sentences are the Speech Accent Archive's paragraph (« Please call Stella … »): every utterance whose
words all come in order from that paragraph is left out, whatever its number, so that no test sentence is trained on.

Corpora: vctk-south (Southern England, Surrey, London, SE, SW, Essex, Oxford, Suffolk: the accents nearest the app's
target), vctk-north (the other regions of England), slr83-midlands, slr83-northern.
Usage (run_free.sh): python native_prepare.py /data /out
Writes <out>/native-fp32/<corpus>.json ([{id, text, seconds}]), .../<corpus>/<id>.bin and <out>/more-natives/<corpus>/<id>.wav.
"""
import csv
import io
import json
import math
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from layer_probe import load_ctc
from saa_common import PARAGRAPH

data, out = Path(sys.argv[1]), Path(sys.argv[2])
SOUTH = ("Southern England", "Surrey", "London", "SE England", "SW England", "Essex", "Oxford", "Suffolk")
words = lambda t: re.sub(r"[^a-z' ]", " ", t.lower().replace("’", "'")).split()
PARA = " ".join(words(PARAGRAPH))
model = load_ctc("facebook/wav2vec2-xlsr-53-espeak-cv-ft").to("cuda").eval()


def utterances():
    """(corpus, id, text, bytes of the audio file)."""
    z = zipfile.ZipFile(data / "vctk" / "VCTK-Corpus-0.92.zip")
    names = set(z.namelist())
    for line in (data / "vctk" / "speaker-info.txt").read_text(encoding="utf8").splitlines()[1:]:
        f = line.split()
        if len(f) < 4 or f[3] != "English":
            continue
        sid, region = f[0], " ".join(f[4:])
        corpus = "vctk-south" if any(region.startswith(r) for r in SOUTH) else "vctk-north"
        for p in sorted((data / "vctk" / "txt" / sid).glob("*.txt")):
            n = f"wav48_silence_trimmed/{sid}/{p.stem}_mic1.flac"
            if n in names:
                yield corpus, p.stem, p.read_text(encoding="utf8").strip(), (lambda n=n: z.read(n))
    for corpus, folders in (("slr83-midlands", ("midlands_english_female", "midlands_english_male")),
                            ("slr83-northern", ("northern_english_female", "northern_english_male"))):
        for folder in folders:
            root = data / "openslr83-more" / folder
            for row in csv.reader((root / "line_index.csv").read_text(encoding="utf8").splitlines()):
                yield corpus, row[1].strip(), row[2].strip(), (lambda r=root, i=row[1].strip(): (r / f"{i}.wav").read_bytes())


index, left_out = {}, 0
for corpus, uid, text, read in utterances():
    w = " ".join(words(text))
    if not w or w in PARA:
        left_out += 1
        continue
    x, sr = sf.read(io.BytesIO(read()), dtype="float32")
    x = x if x.ndim == 1 else x.mean(axis=1)
    if sr != 16000:
        g = math.gcd(sr, 16000); x = resample_poly(x, 16000 // g, sr // g).astype("float32")
    if not 8000 <= len(x) <= 16000 * 12:  # finetune.py's bounds
        continue
    wav = out / "more-natives" / corpus / f"{uid}.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(wav, x, 16000, subtype="PCM_16")
    x = ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype("float32")
    with torch.no_grad():
        lg = model(torch.from_numpy(x[None]).to("cuda")).logits[0].float().cpu().numpy()
    b = out / "native-fp32" / corpus / f"{uid}.bin"
    b.parent.mkdir(parents=True, exist_ok=True)
    b.write_bytes(np.array(lg.shape, dtype="<u4").tobytes() + lg.astype("<f4").tobytes())
    index.setdefault(corpus, []).append({"id": uid, "text": text, "seconds": len(x) / 16000})
for corpus, rows in index.items():
    (out / "native-fp32" / f"{corpus}.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")
    print(corpus, len(rows), "utterances", round(sum(r["seconds"] for r in rows) / 3600, 2), "h,", len({r["id"].rsplit("_", 1)[0] for r in rows}), "speakers", flush=True)
print("left out (Speech Accent Archive paragraph):", left_out, flush=True)
