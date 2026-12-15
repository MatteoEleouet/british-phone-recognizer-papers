"""Writes the REF file that mdd_score.py reads, {recording: [[canonical or null, perceived or null], ...]}, from the L2-ARCTIC
annotation. Python standard library only.

Usage:  python make_ref.py L2ARCTIC_DIR SPEAKER [SPEAKER ...] > ref.json
        python make_ref.py --parquet test.parquet > ref.json        (needs pyarrow)

  L2ARCTIC_DIR  the corpus as distributed: one folder per speaker, each with an annotation/ folder of TextGrid files (long text
                format). The "phones" tier gives, per interval, a correct phone ("AH0"), a substitution ("CPL,PPL,s"), a deletion
                ("CPL,sil,d") or an addition by the learner ("sil,PPL,a"), as the corpus documentation describes.
  --parquet     the annotated copy the paper used (columns speaker_id, utterance_id, manual_events), read with the same folding
                as the paper's scripts (f1_protocol.events).

Folding, as in the paper: stress marks and other non-letters removed; a perceived phone the annotators did not name ("err") becomes
ERR, which never matches an output phone; silences are left out. Recordings are named <speaker>_<utterance>. The TextGrid route
follows the corpus documentation and was not run against the copy the paper used; the parquet route is the paper's own folding.
"""
import json
import re
import sys
from pathlib import Path

SILENT = {"", "sil", "sp", "spn"}


def fold(p):
    return None if p is None else re.sub("[^A-Z]", "", p) or "ERR"


def phone_labels(textgrid):
    """The labels of the "phones" tier of a long-format TextGrid, in order."""
    labels, tier = [], None
    for line in textgrid.splitlines():
        line = line.strip()
        if line.startswith("name ="):
            tier = line.split("=", 1)[1].strip().strip('"').lower()
        elif line.startswith("text =") and tier == "phones":
            labels.append(line.split("=", 1)[1].strip().strip('"').strip())
    return labels


def events_from_labels(labels):
    ev = []
    for lab in labels:
        if lab.lower() in SILENT:
            continue
        parts = [x.strip() for x in lab.split(",")]
        if len(parts) == 3:
            c, p, kind = parts
            kind = kind.lower()
            if kind == "s":
                ev.append((fold(c), fold(p)))
            elif kind == "d":
                ev.append((fold(c), None))
            elif kind == "a":
                ev.append((None, fold(p)))
            else:
                raise ValueError(f"unknown error type in {lab!r}")
        else:
            ev.append((fold(lab), fold(lab)))
    return ev


def from_corpus(root, speakers):
    ref = {}
    for sp in speakers:
        for f in sorted((Path(root) / sp / "annotation").glob("*.TextGrid")):
            ref[f"{sp}_{f.stem}"] = events_from_labels(phone_labels(f.read_text(encoding="utf8", errors="replace")))
    return ref


def from_parquet(path):
    import pyarrow.parquet as pq
    ref = {}
    for r in pq.read_table(path, columns=["speaker_id", "utterance_id", "manual_events"]).to_pylist():
        ref[f"{r['speaker_id']}_{r['utterance_id']}"] = [
            (fold(e["canonical_phoneme"]), fold(e["perceived_phoneme"]) if e["error_type"] != "substitution" or e["perceived_phoneme"] else "ERR")
            for e in r["manual_events"] if e["canonical_phoneme"] or e["perceived_phoneme"]]
    return ref


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--parquet":
        ref = from_parquet(sys.argv[2])
    elif len(sys.argv) >= 3:
        ref = from_corpus(sys.argv[1], sys.argv[2:])
    else:
        sys.exit(__doc__)
    json.dump(ref, sys.stdout)
