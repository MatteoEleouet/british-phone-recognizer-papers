#!/usr/bin/env bash
# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
# Writes references.bib from the registries (doi.org content negotiation, arxiv.org/bibtex, the ACL Anthology); nothing is typed by hand.
# Copied from paper_mech/fetch_refs.sh: writes references-mech.bib (the mechanism study's references); references-p1*.bib are
# copies of paper/references*.bib, generated from the same registries. Run by hand when a reference is added; make_bib.py picks
# the entries main.tex cites.
# Usage: ./fetch_refs.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
DOIS="10.21437/Interspeech.2022-60 10.21437/Interspeech.2021-329 10.21437/Interspeech.2018-1110 10.1163/9789401206884_014 10.1016/S0167-6393(99)00044-8
10.1016/j.specom.2025.103249 10.1109/icassp49660.2025.10889577 10.21437/interspeech.2025-1378 10.1109/ASRU51503.2021.9688093 10.1109/ICASSP49357.2023.10096149 10.1162/tacl_a_00359
10.1016/j.neuroimage.2015.12.012 10.1073/pnas.1611835114 10.1109/ICASSP.2018.8462497 10.6028/nist.ir.4930 10.1109/icassp.2015.7178964 10.1109/TASLPRO.2026.3654852
10.4000/tipa.321 10.21437/slate.2023-6 10.21437/Interspeech.2022-209 10.7488/ds/2645
10.1109/CVPR52688.2022.00780 10.21437/Interspeech.2021-1344 10.21437/Interspeech.2021-777 10.1109/ICASSP.2019.8682654 10.1198/000313006X152649 10.21437/interspeech.2026-3271 10.21437/interspeech.2021-236 10.23919/eusipco55093.2022.9909589
10.1016/j.wocn.2022.101137 10.1109/icassp40776.2020.9053896 10.1109/icassp49357.2023.10096405 10.21437/interspeech.2020-2953 10.21437/interspeech.2024-2490 10.1162/coli_a_00526 10.21437/interspeech.2023-2254 10.21437/interspeech.2024-1045 10.1109/slt48900.2021.9383521
10.1145/1143844.1143891 10.21437/Interspeech.2022-143 10.1016/j.specom.2014.12.008"
ARXIV="2612.05214 2503.04814 2608.30853 2505.22487 2210.11466 2601.14046 2603.12642 2104.08428 2010.10759 2012.05481 2202.10054 2105.14849 2508.15316 2602.05027 2610.20830 2006.03265"
ACL="2020.lrec-1.804 2020.acl-main.345 2023.acl-long.687 N19-1357 2021.acl-long.522 2023.emnlp-main.513 2020.emnlp-main.574 2023.eacl-main.245 D19-1275"
NEURIPS="2020/file/92d1e1eb1cd6f9fba3227870bb6d7f07 2017/file/b069b3415151fa7217e870017374de7c 2020/file/92650b2e92217715fe312e6fa7b90d82 2021/file/4f5c422f4d49a5a807eda27434231040"  # proceedings.neurips.cc BibTeX files
PMLR="v80/li18a v97/kornblith19a"  # proceedings.mlr.press pages, whose BibTeX is in the page
JMLR="v23/20-069"  # jmlr.org BibTeX files
{
  echo "% Generated on $(date -u +%Y-%m-%d) by fetch_refs.sh from doi.org, arxiv.org/bibtex and aclanthology.org; not typed by hand."
  for d in $DOIS; do echo; curl -sfL -H "Accept: application/x-bibtex" "https://doi.org/$d"; echo; done
  for a in $ARXIV; do echo; curl -sfL "https://arxiv.org/bibtex/$a"; echo; sleep 1; done
  for a in $ACL; do echo; curl -sfL "https://aclanthology.org/$a.bib"; echo; done
  for a in $NEURIPS; do echo; curl -sfL "https://proceedings.neurips.cc/paper_files/paper/$a-Bibtex.bib"; echo; done
  for a in $JMLR; do echo; curl -sfL "https://jmlr.org/papers/$a.bib"; echo; done
  for a in $PMLR; do echo; curl -sfL "https://proceedings.mlr.press/$a.html" | sed -n '/id="bibtex">/,/<\/code>/p' | sed -e 's/.*id="bibtex">//' -e 's/<\/code>.*//'; echo; done
} > "$here/references-mech.bib"
grep -c "^ *@" "$here/references-mech.bib"
# Theory block (cross-language speech perception, lexical effects), added for the merged paper: references-theory.bib.
THEORY="10.1075/lllt.17.07bes 10.3758/BF03212211 10.1098/rstb.2007.2154 10.1126/science.167.3917.392 10.1037/0096-1523.6.1.110"
{
  echo "% Generated on $(date -u +%Y-%m-%d) by fetch_refs.sh (theory block) from doi.org; not typed by hand."
  for d in $THEORY; do echo; curl -sfL -H "Accept: application/x-bibtex" "https://doi.org/$d"; echo; done
} > "$here/references-theory.bib"
grep -c "^ *@" "$here/references-theory.bib"
