# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Speech Accent Archive (CMU ChangeLing Lab edition, changelinglab/speechaccentarchive-pr, CC BY-NC-SA 2.0) for the
evaluation of METHODOLOGY.md §6.1, §6.2b and §6.3: extracts the audio of the speakers this study uses as 16 kHz WAV
files and their human IPA transcriptions, with the speaker groups.

Groups: england (English L1, born in England), uk (English L1, born in the UK), france (French L1, born in France),
french (French L1, any country). Writes <out>/saa/wav/<id>.wav and <out>/saa/speakers.json.
Usage (run.sh): python saa_prepare.py /data /out
"""
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

data, out = Path(sys.argv[1]), Path(sys.argv[2])
root = data / "speechaccentarchive-pr"
meta = pd.read_parquet(root / "speakers_metadata.parquet")
meta["id"] = meta["filename"].str.replace(r"\.mp3$", "", regex=True)
meta = meta.set_index("id")
NOT_ENGLAND = ("northern ireland", "scotland", "wales")


def groups(row):
    lang, country, place = row["native_language"], str(row["country"]).lower(), str(row["birthplace"]).lower()
    g = []
    if lang == "english" and country == "uk":
        g.append("uk")
        if not any(k in place for k in NOT_ENGLAND):
            g.append("england")
    if lang == "french":
        g.append("french")
        if country == "france":
            g.append("france")
    return g


target = out / "saa" / "wav"
target.mkdir(parents=True, exist_ok=True)
speakers = {}
for part in sorted((root / "data").glob("*.parquet")):
    table = pq.read_table(part).to_pandas()
    for _, r in table.iterrows():
        if r["id"] not in meta.index:
            continue
        m = meta.loc[r["id"]]
        g = groups(m)
        if not g:
            continue
        audio = r["audio"]
        wav, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 16000:
            k = math.gcd(sr, 16000)
            wav = resample_poly(wav, 16000 // k, sr // k).astype("float32")
        sf.write(target / f"{r['id']}.wav", wav, 16000, subtype="PCM_16")
        speakers[r["id"]] = {"groups": g, "transcript": r["transcript"], "seconds": round(len(wav) / 16000, 2),
                             "country": m["country"], "birthplace": m["birthplace"], "sex": m["sex"]}
(out / "saa" / "speakers.json").write_text(json.dumps(speakers, ensure_ascii=False, indent=1), encoding="utf8")
for g in ("england", "uk", "france", "french"):
    print(g, sum(g in s["groups"] for s in speakers.values()), flush=True)
