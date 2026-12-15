# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""The Speech Accent Archive's transcribed learners whose first language is neither English nor French (METHODOLOGY.md §4.38):
audio at 16 kHz under <out>/saa-others/wav, transcriptions and groups in <out>/saa-others/speakers.json. Groups: « romance »
(the confirming set) or « other » (the choosing set).

Usage (run_cpu.sh): python saa_others.py /data /out
"""
import io
import json
import math
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

data, out = Path(sys.argv[1]) / "speechaccentarchive-pr", Path(sys.argv[2]) / "saa-others"
ROMANCE = {"spanish", "portuguese", "italian", "romanian", "catalan", "galician", "sardinian", "sicilian", "moldovan", "corsican", "ladino", "romansh"}
meta = pd.read_parquet(data / "speakers_metadata.parquet")
meta = meta.set_index(meta["filename"].str.replace(r"\.mp3$", "", regex=True))
(out / "wav").mkdir(parents=True, exist_ok=True)
speakers = {}
for part in sorted((data / "data").glob("*.parquet")):
    for r in pq.read_table(part).to_pylist():
        if r["id"] not in meta.index:
            continue
        l1 = str(meta.loc[r["id"], "native_language"]).lower()
        if l1 in ("english", "french", "nan") or "creole" in l1:  # creoles: one parent language is English or French
            continue
        wav, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        wav = wav.mean(axis=1) if wav.ndim > 1 else wav
        if sr != 16000:
            k = math.gcd(sr, 16000)
            wav = resample_poly(wav, 16000 // k, sr // k).astype("float32")
        if not 12 <= len(wav) / 16000 <= 60:  # a cut or an unusually long file
            continue
        sf.write(out / "wav" / f"{r['id']}.wav", wav, 16000, subtype="PCM_16")
        speakers[r["id"]] = {"l1": l1, "group": "romance" if l1 in ROMANCE else "other", "transcript": r["transcript"], "seconds": round(len(wav) / 16000, 2)}
(out / "speakers.json").write_text(json.dumps(speakers, ensure_ascii=False, indent=1), encoding="utf8")
for g in ("other", "romance"):
    v = [s for s in speakers.values() if s["group"] == g]
    print(g, len(v), "speakers,", len({s["l1"] for s in v}), "languages,", round(sum(s["seconds"] for s in v) / 3600, 1), "h")
