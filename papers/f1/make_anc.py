"""Writes paper_f1/anc/, the ancillary files of the arXiv submission: the scoring scripts, the result files and our own
hypotheses, with a README. Nothing third-party goes in (no L2-ARCTIC data, not the released hypotheses). Scans every file for
private or internal names, as make_arxiv.py scans the paper.

Usage (build.sh): python make_anc.py <paper>   with the repository mounted as the paper's parent
"""
import os
import re
import shutil
import sys
from pathlib import Path

paper = Path(sys.argv[1]); repo = paper.parents[1]; out = paper / "anc"
shutil.rmtree(out, ignore_errors=True); out.mkdir()
# The published copy of each script leaves out the lab's own markers: the queue's header lines, references to the lab record
# (METHODOLOGY.md) and the queue commands in the usage lines. The code itself is copied unchanged.
CLEAN = [(r"(?m)^# (DO IT ON THE GPU|GPU-VERIFIED)[^\n]*\n", ""), (r"Step 1 of METHODOLOGY\.md §[0-9.]+, extended after review: the", "The"),
         (r", for METHODOLOGY\.md §[0-9.]+:", ":"), (r"\s*\(METHODOLOGY\.md §[0-9.]+[^)]*\)", ""), (r"The referee's two controls of paper 2", "Two controls"),
         (r"(?:OUT_DIR=\S+ )?\./gpuq\.sh submit [^\n]*? -- (?:papers/f1|paper_f1)/(\w+\.py)", r"python \1 DATA OUT"), (r"\./run\.sh (?:papers/f1|paper_f1)/(\w+\.py)", r"python \1 DATA OUT"),
         (r"Usage \(run\.sh\):", "Usage:"), (r"\(amendment of 20\d\d-\d\d-\d\d \d\d:\d\d: ", "("),
         (r" \(checked 20\d\d-\d\d-\d\d, before any F1 was read\)", ""),
         # the reader of stored CTC outputs is not shipped: it is needed only to recompute the outputs from logits
         (r"(?m)^from logits_store import logits_gpu\n",
          "try:  # the reader of stored CTC outputs, needed only to recompute the outputs from logits (not included)\n"
          "    from logits_store import logits_gpu\nexcept ImportError:\n    logits_gpu = None\n")]


def publish(src, dst):
    text = src.read_text(encoding="utf8")
    for a, b in CLEAN:
        text = re.sub(a, b, text)
    left = re.findall(r"METHODOLOGY|GPU-VERIFIED|gpuq|run\.sh|AGENTS\.md|measure\.sh|20\d\d-\d\d-\d\d" + (r"|^from logits_store" if src.name == "f1_public.py" else ""), text, re.M)
    assert not left, (src.name, left)
    dst.write_text(text, encoding="utf8", newline="\n")


for f in ("f1_protocol.py", "f1_public.py", "per_mdd.py", "l2a_test_logits.py"):
    publish(repo / "src" / "f1" / f, out / f)
for f in ("f1_revision.py", "f1_speakers.py", "mdd_score.py", "make_ref.py", "f1_controls.py", "f1_gpu.py", "f1_key.py", "f1_anatomy.py", "ipa39.py"):
    publish(paper / f, out / f)
for f in ("f1-public.json", "f1-protocol.json", "f1-hypotheses.json", "f1-revision.json", "f1-speakers.json", "f1-controls.json", "f1-key.json", "f1-anatomy.json"):
    shutil.copy(paper / "results" / f, out / f)
(out / "README.txt").write_text("""Ancillary files of "Longer Outputs Score Higher: What the Usual F1 on L2-ARCTIC Rewards"

Scoring a system (one command)
  python mdd_score.py REF HYP        (Python standard library only; no other file of this folder is needed)
  python mdd_score.py --selftest     (checks the counts of the paper's worked example under the six rules)
      REF  the annotated events, JSON {recording: [[canonical|null, perceived|null], ...]}, phones folded to the 39; written by
           make_ref.py (standard library) from the corpus's TextGrid annotation, or from the annotated parquet copy the
           paper used:  python make_ref.py L2ARCTIC_DIR NJS TLV TNI TXHC YKWK ZHAA > ref.json
      HYP  JSON {recording: [phone, ...]}, 39-phone ARPAbet, recordings named <speaker>_<utterance>
  Prints a signature (scorer version, alignment, tie rule, phone set, reference size and hash), then the primary figure the
  paper recommends (Matthews correlation over canonical places, with the insertion rate beside it, and the usual F1 for
  continuity), then the F1, precision and recall under the six rules of the paper, the F1 of the empty output under each rule
  (the floor), the diagnosis error rate, the phone error rate and the counts over canonical places (from which any expected
  cost can be computed). Report the signature with the numbers. Example: the "base recognizer" entry of f1-hypotheses.json,
  saved as its own JSON file, gives the base recognizer's row of the paper's main results table.

Mapping a recognizer's IPA symbols to the 39 phones
  ipa39.py        The tables and the helper the paper used (standard library only): base39() for the base recognizer's tokens,
                  to39() for the other public recognizers' tokens, vocabulary_table() for a whole CTC vocabulary.

Scripts (Python 3.12; numpy, pyarrow; torch, transformers and soundfile for decoding)
  f1_protocol.py  The scorer: alignment (Needleman-Wunsch, match +1, mismatch and gap -1, ties resolved by pairing), the usual,
                  strict and places-only counts (judge), the output built from other learners' errors (text_only). Its main
                  block decodes the base recognizer on a GPU through helper modules not included; f1_public.py repeats that
                  decoding with transformers alone. The paper reads only its limits for text_only (f1-protocol.json).
  f1_public.py    Every main table: the check against the released file's two printed F1s, every output under the five rules,
                  intervals and paired differences over 1000 joint resamplings of speakers and sentences, padding, other
                  alignments. Writes f1-public.json and f1-hypotheses.json. Its main block needs two helper modules not
                  included (a reader of stored CTC outputs, and saa_common, whose broad() is reproduced in ipa39.py); importing
                  it, as the scripts below do, needs neither.
                  Usage: python f1_public.py DATA OUT   (reads OUT/saa/f1-protocol.json and OUT/l2a/per-mdd.json)
  per_mdd.py      The retrieval system (PER-MDD) re-implemented from its paper (GPU). Writes OUT/l2a/per-mdd.json.
  l2a_test_logits.py  Raw CTC outputs of four public recognizers for the 900 test recordings (GPU), in the format f1_public.py
                  reads (uint32 T, uint32 V, float32 T x V). f1_public.py decodes them greedily and maps their symbols to the
                  39 phones (ipa39.py); the mapped phones are in f1-hypotheses.json, so every score can be recomputed from them.
                  It writes through a helper module not included (logits_store); the scoring scripts do not need it.
  f1_revision.py  Added phones at places the learner deleted, and further paired differences on the same resamplings as
                  f1_public.py (rebuilt from its seed and checked). Writes f1-revision.json.
                  Usage: python f1_revision.py DATA PAPER   (reads PAPER/results/f1-public.json and f1-hypotheses.json)
  f1_speakers.py  The key paired differences for each of the six test speakers. Writes f1-speakers.json.
                  Usage: python f1_speakers.py DATA PAPER
  f1_controls.py  The annotation degraded by known amounts (substitutions, insertions, deletions), the sixth rule (strict with
                  diagnosis) and MCC over canonical places for every output, with intervals; on a GPU, through f1_gpu.py (the
                  scorer on CUDA, checked against f1-public.json first). Writes f1-controls.json.
                  Usage: python f1_controls.py DATA OUT   (reads PAPER/results next to the script)
  f1_key.py       The key paired differences with 10 000 joint resamplings (the first 1000 are f1_public.py's, checked), their
                  Bonferroni intervals, the insertion rate and two normalized expected costs over canonical places; on a GPU.
                  Writes f1-key.json.  Usage: python f1_key.py DATA OUT   (reads PAPER/results next to the script)
  f1_anatomy.py   The outcome the usual rule gives each kind of annotated event (and why), the padding walk, the padding
                  sweep with MCC and the insertion rate, and every score per test speaker; on a GPU. Writes f1-anatomy.json.
                  Usage: python f1_anatomy.py DATA OUT   (reads PAPER/results next to the script)

Data expected under DATA (not included)
  l2arctic-manual/{train,validation,test}.parquet   L2-ARCTIC 5.0, annotated recordings, usual split (12/6/6 learners), from
                  the 16 kHz copy on Hugging Face, dataset chikingsley/l2-arctic-manual-v5.0-16k (columns speaker_id,
                  utterance_id, transcript, native_language, audio, phonemes, manual_events with canonical_phoneme,
                  perceived_phoneme, error_type). It keeps the corpus's canonical phones, heard phones and split; against the
                  copy that IF-MDD's scorer read, the heard phones of 4 test recordings and the canonical phones of 1 differ
                  (f1-public.json, mapping). L2-ARCTIC is distributed under CC BY-NC 4.0.
  external-mdd/l2_arctic_OTTC/mpd.txt                https://huggingface.co/Haopeng/l2_arctic_OTTC, commit bd8c377a. Not
                  redistributed: only its URL and the names of the recordings whose reference differs are in f1-public.json.
  external-mdd/wav2vec2-xlsr-53-espeak-cv-ft/       facebook/wav2vec2-xlsr-53-espeak-cv-ft.

Result files
  f1-public.json      every number of the paper except those below.
  f1-revision.json    written by f1_revision.py.
  f1-speakers.json    written by f1_speakers.py.
  f1-controls.json    written by f1_controls.py.
  f1-key.json         written by f1_key.py.
  f1-anatomy.json     written by f1_anatomy.py.
  f1-protocol.json    the limits of the output built from other learners' errors.
  f1-hypotheses.json  our own outputs for the 900 test recordings: the base recognizer (39 phones), with its second choice
                      added, its padded versions (each draw's seed in the key), the re-implemented retrieval system, and the
                      four other public recognizers as decoded and mapped (their padded versions use the base's seeds). The
                      outputs built from the corpus's annotations are rebuilt by f1_public.py.

Licences of what is redistributed
  The code (every .py file here, the scorer included) is released under the Apache License 2.0.
  The result files and f1-hypotheses.json are released under CC BY-NC 4.0, the licence of L2-ARCTIC, whose test audio they are
  computed from. The hypotheses are outputs of these public models, each under its own licence: facebook/wav2vec2-xlsr-53-espeak-
  cv-ft (Apache-2.0); facebook/hubert-large-ls960-ft, for the retrieval system (Apache-2.0); vitouphy/wav2vec2-xls-r-300m-timit-
  phoneme (Apache-2.0); jimregan/wav2vec2-xls-r-300m-phoneme-timit (Apache-2.0); huper29/huper_recognizer (MIT);
  KoelLabs/xlsr-english-01 (AGPL-3.0). No L2-ARCTIC audio or annotation and none of the released hypotheses (mpd.txt) is included.
""", encoding="utf8", newline="\n")
text = "".join(p.read_text(encoding="utf8", errors="replace") for p in out.iterdir())
names = re.findall(r"(?i:claude|gemini|anthropic|k-neutral)|\b[klrfcd]\d?-(?:neutral|synth|wide|plain|head|lpft)[\w-]*|[A-Z]:[\\/]|/home/|Users[\\/]|AppData|Donn", text)
# Names that may not be written in the repository (the synthetic voices' provider, first names) come from PRIVATE_NAMES (build.sh).
if os.environ.get("PRIVATE_NAMES", "").strip():
    names += re.findall(f"(?i:{os.environ['PRIVATE_NAMES'].strip()})", text)
print("anc/:", sorted(p.name for p in out.iterdir()), "| private or internal names:", sorted(set(names)) or "none")
