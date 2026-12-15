#!/usr/bin/env bash
# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# Writes references.bib from the registries (doi.org content negotiation, arxiv.org/bibtex); nothing is typed by hand.
# Run once, by hand, when a reference is added; make_bib.py then picks the entries main.tex cites.
# Usage: ./fetch_refs.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
DOIS="10.1109/ICASSP.2019.8682654 10.1109/TASLP.2024.3434497 10.21437/Interspeech.2018-1110 10.21437/Interspeech.2022-60 10.1109/TASLP.2021.3122291 10.1109/ISCSLP.2010.5684845 10.1109/TASLP.2016.2621675 10.1016/S0167-6393(99)00044-8 10.18653/v1/2023.findings-emnlp.557 10.18653/v1/W18-6319 10.1109/ICASSP.2004.1326009 10.1214/07-AOAS122 10.1162/rest.90.3.414 10.1109/ICASSP40776.2020.9052975 10.21437/Interspeech.2020-1616 10.1109/icassp55912.2026.11462649 10.21437/interspeech.2026-711 10.18653/v1/P17-1074 10.21437/Interspeech.2023-2584 10.35111/17gk-bn40 10.1109/icassp43922.2022.9746604 10.1162/coli_a_00322 10.1016/0149-7189(79)90048-X"
ARXIV="2104.08428 2610.20830 2610.23079 2602.01634 2209.05355 2307.16324 1912.05511 1803.04585"
ACL="N12-1067 C16-1328"  # ACL Anthology BibTeX files (no DOI)
{
  echo "% Generated on $(date -u +%Y-%m-%d) by fetch_refs.sh from doi.org and arxiv.org/bibtex; not typed by hand."
  for d in $DOIS; do echo; curl -sfL -H "Accept: application/x-bibtex" "https://doi.org/$d"; echo; done
  for a in $ARXIV; do echo; curl -sfL "https://arxiv.org/bibtex/$a"; echo; done
  for a in $ACL; do echo; curl -sfL "https://aclanthology.org/$a.bib"; echo; done
} > "$here/references.bib"
grep -c "^ *@" "$here/references.bib"
