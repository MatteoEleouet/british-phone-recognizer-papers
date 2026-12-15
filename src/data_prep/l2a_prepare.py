# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""L2-ARCTIC perceived phones (changelinglab/l2arcticperceived-pr, CC BY-NC 4.0; 24 learners, 6 L1s, 4 each) for the
posterior-based detection of METHODOLOGY.md §6.3 beyond French: extracts as 16 kHz WAV the utterances that at least
MIN_SPEAKERS learners read, with the human perceived transcription, the
ARCTIC prompt (data/l2arcticperceived-pr/arctic_prompts.json, CMU ARCTIC prompt list), its canonical British reading
by espeak-ng en-gb (the training labels' convention, for the recognizers) and its canonical American reading by
espeak-ng en-us (the annotators' reference, for the human error labels).

Writes <out>/l2a/wav/<id>.wav and <out>/l2a/utterances.json. Usage (run.sh): python l2a_prepare.py /data /out
"""
import io
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf

data, out = Path(sys.argv[1]), Path(sys.argv[2])
root = data / "l2arcticperceived-pr"
MIN_SPEAKERS = 8
L1 = {"arabic": "ABA SKA YBAA ZHAA", "mandarin": "BWC LXC NCC TXHC", "hindi": "ASI RRBI SVBI TNI",
      "korean": "HJK HKK YDCK YKWK", "spanish": "EBVS ERMS MBMPS NJS", "vietnamese": "HQTV PNV THV TLV"}
L1_OF = {spk: l1 for l1, s in L1.items() for spk in s.split()}
prompts = json.loads((root / "arctic_prompts.json").read_text(encoding="utf8"))

d = pd.read_parquet(root / "data" / "test-00000-of-00001.parquet")
d["speaker"] = d["id"].str.split("_").str[0]
d["utt"] = d["id"].str.split("_", n=1).str[1].str.rsplit("-", n=1).str[0]
counts = d.groupby("utt")["speaker"].nunique()
keep = set(counts[counts >= MIN_SPEAKERS].index) & set(prompts)
d = d[d["utt"].isin(keep)]


def reading(text, voice):
    """espeak-ng reading, one unit per phone, stress and syllable marks removed."""
    ipa = subprocess.run(["espeak-ng", "-v", voice, "-q", "--ipa", "--sep= ", text],
                         capture_output=True, text=True, check=True).stdout
    return [u for u in ipa.replace("ˈ", "").replace("ˌ", "").replace("-", "").split() if u]


canonical = {utt: reading(prompts[utt], "en-gb") for utt in sorted(keep)}
american = {utt: reading(prompts[utt], "en-us") for utt in sorted(keep)}
target = out / "l2a" / "wav"
target.mkdir(parents=True, exist_ok=True)
utterances = {}
for _, r in d.iterrows():
    wav, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
    assert sr == 16000, sr
    sf.write(target / f"{r['id']}.wav", wav if wav.ndim == 1 else wav.mean(axis=1), 16000, subtype="PCM_16")
    utterances[r["id"]] = {"speaker": r["speaker"], "l1": L1_OF[r["speaker"]], "utt": r["utt"],
                           "transcript": r["transcript"], "seconds": round(len(wav) / 16000, 2)}
(out / "l2a" / "utterances.json").write_text(json.dumps({"utterances": utterances, "prompts": {u: prompts[u] for u in keep},
                                                         "canonical": canonical, "american": american}, ensure_ascii=False, indent=1),
                                             encoding="utf8")
print("utterances", len(utterances), "prompts", len(keep), "speakers", d["speaker"].nunique(), flush=True)
