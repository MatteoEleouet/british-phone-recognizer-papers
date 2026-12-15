# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""The Speech Accent Archive's natives of English born outside the United Kingdom (METHODOLOGY.md §4.40): audio at 16 kHz
under <out>/saa-natives/wav, country, birthplace and transcription in <out>/saa-natives/speakers.json. The natives of the
United Kingdom are already in <out>/saa (saa_prepare.py). They are reference groups for the latent analysis, never a test.

Usage (run_cpu.sh): python saa_natives.py /data /out
"""
import io
import json
import math
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

data, out = Path(sys.argv[1]) / "speechaccentarchive-pr", Path(sys.argv[2]) / "saa-natives"
meta = pd.read_parquet(data / "speakers_metadata.parquet")
meta = meta.set_index(meta["filename"].str.replace(r"\.mp3$", "", regex=True))
(out / "wav").mkdir(parents=True, exist_ok=True)
speakers = {}
for part in sorted((data / "data").glob("*.parquet")):
    for r in pq.read_table(part).to_pylist():
        if r["id"] not in meta.index:
            continue
        m = meta.loc[r["id"]]
        country = str(m["country"]).lower()
        if str(m["native_language"]).lower() != "english" or country in ("uk", "nan"):
            continue
        wav, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        wav = wav.mean(axis=1) if wav.ndim > 1 else wav
        if sr != 16000:
            k = math.gcd(sr, 16000)
            wav = resample_poly(wav, 16000 // k, sr // k).astype("float32")
        if not 12 <= len(wav) / 16000 <= 60:  # a cut or an unusually long file, as for the learners (saa_others.py)
            continue
        sf.write(out / "wav" / f"{r['id']}.wav", wav, 16000, subtype="PCM_16")
        speakers[r["id"]] = {"country": country, "birthplace": str(m["birthplace"]), "transcript": r["transcript"], "seconds": round(len(wav) / 16000, 2)}
(out / "speakers.json").write_text(json.dumps(speakers, ensure_ascii=False, indent=1), encoding="utf8")
print(len(speakers), "natives:", Counter(s["country"] for s in speakers.values()).most_common(12))
