#!/usr/bin/env bash
# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# Values, tables, figure, bibliography, then main.pdf, all in Docker, on the CPU; then the arXiv folder, compiled alone.
# references.bib is written by fetch_refs.sh (network), run by hand when a reference is added.
# Usage: ./build.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))"
export MSYS_NO_PATHCONV=1
docker image inspect bpr-paper-plot >/dev/null 2>&1 || printf 'FROM python:3.12-slim\nRUN pip install --no-cache-dir matplotlib==3.10.*\n' | docker build -q -t bpr-paper-plot -
# Names that may not be written in the repository (the synthetic voices' provider, first names): an extended regular expression
# in PRIVATE_NAMES, or in ~/.bpr-private-names (one line, outside the repository). Without it they are not checked.
if [ -z "${PRIVATE_NAMES:-}" ] && [ -f "$HOME/.bpr-private-names" ]; then PRIVATE_NAMES="$(head -1 "$HOME/.bpr-private-names")"; fi
export PRIVATE_NAMES="${PRIVATE_NAMES:-}"
[ -n "$PRIVATE_NAMES" ] || echo "build.sh: warning: PRIVATE_NAMES is not set; private names are not checked" >&2
py() { docker run --rm --cpus 1 -e PRIVATE_NAMES -v "$here/../..:/repo:ro" -v "$here:/repo/papers/f1" bpr-paper-plot python "/repo/papers/f1/$1" /repo/papers/f1; }
py make_tables.py; py make_figures.py; py make_bib.py; py make_anc.py
docker run --rm --cpus 1 -v "$here:/paper" -w /paper texlive/texlive:latest-medium latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=.latex main.tex > "$here/.latex.log" 2>&1 || { tail -40 "$here/.latex.log"; exit 1; }
cp "$here/.latex/main.pdf" "$here/main.pdf"
grep -E "Warning|Overfull|Underfull|Output written" "$here/.latex/main.log" | sort | uniq -c || true
# arxiv/: the source to upload. It must compile alone, without BibTeX, and print the same text.
py make_arxiv.py
docker run --rm --cpus 1 -v "$here/arxiv:/arxiv:ro" texlive/texlive:latest-medium sh -c 'cp -r /arxiv /tmp/a; cd /tmp/a; for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error main.tex > out || { tail -30 out >&2; exit 1; }; done; cat main.pdf' > "$here/.latex/arxiv.pdf"
text() { docker run --rm --entrypoint sh -v "$here/.latex:/w:ro" minidocks/poppler -c "pdftotext -raw /w/$1 - | tr -s '[:space:]' '\n' | sort"; }  # sorted words: a float may fall one column away
diff <(text main.pdf) <(text arxiv.pdf) > "$here/.latex/diff" && echo "arxiv/ compiles alone and prints the same text" || { echo "arxiv/ prints another text:"; head -20 "$here/.latex/diff"; }
# Nothing private in the PDF either.
docker run --rm -e PRIVATE_NAMES --entrypoint sh -v "$here/.latex:/w:ro" minidocks/poppler -c "pdftotext /w/main.pdf - | grep -n -i -E \"claude|gemini|k-neutral|users/|c:\\\\\\\\\${PRIVATE_NAMES:+|\$PRIVATE_NAMES}\" || echo 'PDF: no private name found'"
docker run --rm --entrypoint sh -v "$here/.latex:/w:ro" minidocks/poppler -c "pdfinfo /w/main.pdf | grep Pages"
rm -rf "$here/.latex" "$here/.latex.log"
