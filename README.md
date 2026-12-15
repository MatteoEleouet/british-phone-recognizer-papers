# Code, result files and lab record of two papers on phone recognition and mispronunciation detection

This repository holds what reproduces two papers by Mattéo Eleouet: their LaTeX sources and PDFs, the result files every
number, table and figure is generated from, the code that wrote those result files, and the lab record in which each
protocol and its predictions were written before the measurement (failed predictions included). It is an export of a
private working repository, without its history.

## The two papers

| Folder | Title |
|---|---|
| `papers/main/` | *Do Dictionary Labels Teach a Phone Recognizer to Hear the Expected Phone? Native-Like Normalisation and Mispronunciation Detection* |
| `papers/f1/` | *Longer Outputs Score Higher: What the Usual F1 on L2-ARCTIC Rewards* |

Each folder has the built PDF (`main.pdf`), the sources (`main.tex`, `appendix.tex`), the generators (`make_tables.py`,
`make_figures.py`, `make_bib.py`, `make_arxiv.py`), the result files they read (`results/`), what they write
(`generated/`, `figures/`), the folder submitted to arXiv (`arxiv/`) and `NUMBERS.md`, which says for every value of the
paper which result file and key it comes from. `papers/f1/anc/` holds the arXiv ancillary files of the second paper
(a stand-alone scorer, `mdd_score.py`, with its own `README.txt`).

## Published model and dataset

- Model: https://huggingface.co/MRobino/wav2vec2-xlsr-53-espeak-british-contradictions
- Dataset: https://huggingface.co/datasets/MRobino/SynthAnglish (synthetic speech with requested pronunciation errors)

## Rebuilding a paper from its result files (Docker, no GPU, minutes)

```
cd papers/main && ./build.sh
cd papers/f1   && ./build.sh
```

`build.sh` needs Docker and bash. It runs the generators in a small image it builds itself (`python:3.12-slim` with
matplotlib), compiles the paper in `texlive/texlive:latest-medium`, rebuilds `arxiv/` and checks that it prints the same
text as `main.pdf` (with `minidocks/poppler`). It computes no number: every value is read from `results/`. The paper
folder must stay two levels below the repository root (the scripts mount the root; `papers/f1/make_anc.py` copies
`src/f1/` into `anc/`). `fetch_refs.sh` rewrites the bibliography from doi.org and arxiv.org; it is run by hand when a
reference is added, not by `build.sh`. The builds also scan their output for internal names; an extra pattern can be
given in the environment variable `PRIVATE_NAMES`.

In `papers/main/results/`: `p1/` holds the result files of the fine-tuning and second-opinion experiments (written by
the scripts of `papers/v1/` and `src/`), `mech/` those of the analyses of the encoder (`src/mech/`, `src/eval/`),
`saa/` later files of METHODOLOGY.md §4.72-4.79, `analyses.json` and `readings.json` are written by
`papers/main/analyses_eval.py` and `papers/main/readings_eval.py`. `NUMBERS.md` names the script behind each file.

## Recomputing the numbers (GPU, CUDA)

All computation (training, model outputs, scoring, bootstraps, AUCs, alignments) runs on an NVIDIA GPU with PyTorch on
CUDA; the papers' runs used one 24 GB card. Nothing numeric is meant to run on the CPU: bootstraps and stratified AUCs go
through `src/core/gpu_bootstrap.py`.

**Image.** `Dockerfile` builds the image `british-phone-recognizer` on top of a base image named `pron-hf-base`, which is
not included: PyTorch 2.5.1 with CUDA 12.4, Transformers 4.46.3 and ONNX Runtime GPU. Build or tag such an image as
`pron-hf-base`, then `docker build -t british-phone-recognizer .`. `docker/external/Dockerfile` (other public phone
recognizers: ZIPA, XEUS, POWSM) and `docker/tts/Dockerfile` (Matcha-TTS) extend it.

**Running a script.** `gpuq.sh` is a small GPU queue: it runs a script in the image with `--gpus all`, the repository
mounted read-only as `/src`, the data folder `BENCH_DATA` read-only as `/data` and `BENCH_DATA/precomputed` as `/out`,
and stops a job that computes on the CPU while the GPU idles. `./run.sh <script.py> [args]` submits a job and waits
for it. The queue runs only scripts that carry a line starting with `# GPU-VERIFIED` (`finetune.py`, `logits.py` and
`onnx_logits.py` excepted); `GPU_VERIFY=1 ./run.sh <script>` runs an unmarked script once under a stricter watchdog.
`run_cpu.sh` refuses to run unless `ALLOW_CPU=1` is set, for the few steps with no array work (copying files,
reshaping JSON). `scripts/run_external.sh` and `scripts/run_free.sh` are older runners still named in some scripts.
Each script's docstring says what it reads, what it writes and how it is called.

**Order, in outline.** Corpus preparation (`src/data_prep/`), training (`src/finetune.py`), model outputs
(`src/logits.py`, `src/onnx_logits.py`, `src/tools/external_logits.py`), then the scorers: `src/core/core_eval.py` and
`src/eval/` for the detection results, `papers/v1/` for the second-opinion study (`score_cached.sh`,
`second_opinion.sh`, `extra.sh` and the other `.sh` files there say in which order), `src/mech/` for the analyses of the
encoder, `src/f1/` and `papers/f1/f1_*.py` for the second paper. The training recipes of the runs (configuration and
log of each run) are in `papers/main/results/p1/training_logs.json` and in the lab record.

**Data.** No corpus, audio, annotation, model output or checkpoint is redistributed. Obtain each corpus yourself:

| Corpus | Used for | Where | Licence |
|---|---|---|---|
| Speech Accent Archive | test learners and natives | https://accent.gmu.edu/ ; the scripts read the Hugging Face edition `changelinglab/speechaccentarchive-pr` | CC BY-NC-SA 2.0 |
| L2-ARCTIC | test and choice of partners; everything in the second paper | https://psi.engr.tamu.edu/l2-arctic-corpus/ ; the scripts read `changelinglab/l2arcticperceived-pr` and, for the second paper, `chikingsley/l2-arctic-manual-v5.0-16k` | CC BY-NC 4.0 |
| OpenSLR 83 (UK and Ireland English dialects) | native British training and validation | https://www.openslr.org/83/ | CC BY-SA 4.0 |
| VCTK 0.92 | native British training | https://datashare.ed.ac.uk/handle/10283/3443 | CC BY 4.0 |
| speechocean762 | development set | https://www.openslr.org/101/ | CC BY 4.0 |
| LibriSpeech | American control | https://www.openslr.org/12 | CC BY 4.0 |
| Multilingual LibriSpeech | replay of other languages | https://www.openslr.org/94/ | CC BY 4.0 |
| TIMIT (Garofolo et al., 1993) | label-only control | see the papers' bibliographies | – |

The public models used (identifiers and revisions) are listed in the papers' appendices and downloaded from the
Hugging Face hub by the scripts. The second paper reads the hypotheses released with Haopeng/l2_arctic_OTTC
(`mpd.txt`, commit `bd8c377a`), which are not included.

**Not included, so not reproducible from this repository alone:** the base Docker image (above); the British dictionary
labels of the native training sets, written by code of the author's application that is not part of this release;
recognizers and label files derived from TIMIT; the model outputs and the per-unit score cache the scorers read
(`papers/v1/data/scores/`); the queue scripts that launched the runs (their configurations are in
`training_logs.json`). `src/data_prep/clean_sets.py` also reads the texts of a set that is not distributed.

## The lab record

`METHODOLOGY.md` holds the questions, protocols, predictions and stopping rules, each dated and written before its
measurement; later changes are dated and listed as deviations. `RESULTS.md` holds every result, the failed predictions
included. Both are published as they stand, with the name of the author's application replaced by « the application ».
They also report work outside the two papers (decisions for that application, a private live test set of two speakers,
of which only aggregate numbers are given) and name internal runs (`k-…`, `l-…`, `x-…`), queue jobs (`q0…`) and scripts
that are not part of this release.

## Map of the folders

| Path | Content |
|---|---|
| `papers/main/` | First paper above: sources, generators, `results/`, `generated/`, `figures/`, `arxiv/`, `NUMBERS.md`, `main.pdf`, and two GPU scripts of its own (`analyses_eval.py`, `readings_eval.py`) |
| `papers/f1/` | Second paper: the same, its GPU scripts (`f1_*.py`), the scorer `mdd_score.py`, `ipa39.py`, and `anc/` |
| `papers/v1/` | Scripts of the fine-tuning and second-opinion study whose result files `papers/main/results/p1/` copies (paper sources not included) |
| `src/finetune.py`, `src/logits.py`, `src/onnx_logits.py` | Training and model outputs |
| `src/core/` | Shared modules: scoring, alignments, GPU bootstrap, stored outputs, corpus helpers |
| `src/data_prep/` | Corpus preparation and labels |
| `src/eval/` | Detection scorers and controls |
| `src/mech/` | Analyses of the encoder (distances between groups, probes, attention, Fisher information, silence) |
| `src/acoustics/` | Acoustic measures (voice onset time, aspiration) and the speech-synthesis counterfactual |
| `src/f1/` | Scorer and outputs of the second paper |
| `src/tools/` | Exports, distilled heads, checks |
| `docker/` | Images for the external recognizers and for Matcha-TTS |
| `scripts/` | Older runners |
| `Dockerfile`, `gpuq.sh`, `run.sh`, `run_cpu.sh` | Image and GPU queue |
| `METHODOLOGY.md`, `RESULTS.md` | Lab record |

## Licences

The code (every `.py` and `.sh` file and the Dockerfiles) is released under the Apache License 2.0 (`LICENSE`).
Result files computed from a corpus keep that corpus's terms (see `NOTICE`). See `NOTICE` for third-party data and
models.
