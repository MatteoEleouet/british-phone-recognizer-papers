#!/usr/bin/env bash
# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# The merged paper: values, tables, figures, bibliography, then main.pdf, all in Docker on one core; then the arXiv folder,
# compiled alone, and the checks for private names. No number is computed here: results/ holds the result files (see NUMBERS.md).
# Before building: results/analyses.json comes from the GPU queue,
#   RESULTS_DIR=<this folder>/results CACHE_DIR=<repo>/papers/v1/data/scores ./gpuq.sh submit --mem 4 -- papers/main/analyses_eval.py /results /cache
# The files of METHODOLOGY.md §4.72-4.79 and patching.json (§4.75) are copied here from the bench's precomputed/saa/ when they exist
# (BENCH_DATA, as for the GPU queue); a file not there yet leaves its values \pending.
# references-*.bib are copies of paper/ and paper_mech/'s files, written from the registries by their fetch_refs.sh (fetch_refs.sh here).
# Usage: ./build.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"
export MSYS_NO_PATHCONV=1
# Names that must never appear but must not be written in the repository either (the synthetic voices' provider, first names):
# an extended regular expression in PRIVATE_NAMES, or in ~/.bpr-private-names (one line, outside the repository).
if [ -z "${PRIVATE_NAMES:-}" ] && [ -f "$HOME/.bpr-private-names" ]; then PRIVATE_NAMES="$(head -1 "$HOME/.bpr-private-names")"; fi
export PRIVATE_NAMES="${PRIVATE_NAMES:-}"
[ -n "$PRIVATE_NAMES" ] || echo "build.sh: warning: PRIVATE_NAMES is not set; the provider's name is not checked" >&2
if [ -n "${BENCH_DATA:-}" ]; then
  saa="$BENCH_DATA/precomputed/saa"
  mkdir -p "$here/results/saa"
  for f in patching random-mask-2 window-heldout reheaded stopped timit-finetune timit-third-seed eval-british-bench assimilation lexical; do
    [ -f "$saa/$f.json" ] && cp "$saa/$f.json" "$here/results/saa/$f.json" || true
  done
fi
docker image inspect bpr-paper-plot >/dev/null 2>&1 || printf 'FROM python:3.12-slim\nRUN pip install --no-cache-dir matplotlib==3.10.*\n' | docker build -q -t bpr-paper-plot -
py() { docker run --rm --cpus 1 -e PRIVATE_NAMES -v "$here/../..:/repo:ro" -v "$here:/repo/papers/main" bpr-paper-plot python "/repo/papers/main/$1" /repo/papers/main; }
py make_tables.py; py make_figures.py; py make_bib.py
docker run --rm --cpus 1 -v "$here:/paper" -w /paper texlive/texlive:latest-medium latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=.latex main.tex > "$here/.latex.log" 2>&1 || { tail -40 "$here/.latex.log"; exit 1; }
cp "$here/.latex/main.pdf" "$here/main.pdf"
grep -E "Warning|Overfull|Output written" "$here/.latex/main.log" | sort | uniq -c || true
# arxiv/: the source to upload. It must compile alone, without BibTeX, and print the same text.
py make_arxiv.py
docker run --rm --cpus 1 -v "$here/arxiv:/arxiv:ro" texlive/texlive:latest-medium sh -c 'cp -r /arxiv /tmp/a; cd /tmp/a; for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error main.tex > out || { tail -30 out >&2; exit 1; }; done; cat main.pdf' > "$here/.latex/arxiv.pdf"
text() { docker run --rm --cpus 1 --entrypoint sh -v "$here/.latex:/w:ro" minidocks/poppler -c "pdftotext -raw /w/$1 - | tr -s '[:space:]' '\n' | sort"; }  # sorted words: a float may fall one column away
diff <(text main.pdf) <(text arxiv.pdf) > "$here/.latex/diff" && echo "arxiv/ compiles alone and prints the same text" || { echo "arxiv/ prints another text:"; head -20 "$here/.latex/diff"; }
# Nothing private in the PDF either.
docker run --rm --cpus 1 -e PRIVATE_NAMES --entrypoint sh -v "$here/.latex:/w:ro" minidocks/poppler -c "pdftotext /w/main.pdf - | grep -n -i -E \"claude|gemini|anthropic|chatgpt|live take|k-neutral|a3m|cl11|users/|c:\\\\\\\\\${PRIVATE_NAMES:+|\$PRIVATE_NAMES}\" || echo 'PDF: no private name found'"
docker run --rm --cpus 1 --entrypoint sh -v "$here/.latex:/w:ro" minidocks/poppler -c "pdfinfo /w/main.pdf | grep Pages"
rm -rf "$here/.latex" "$here/.latex.log"
