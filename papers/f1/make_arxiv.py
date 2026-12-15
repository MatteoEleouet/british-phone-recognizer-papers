"""Writes paper_f1/arxiv/, the folder to upload: main.tex with every generated value and table inlined and comments removed,
main.bbl and the figure used. Nothing else goes in it. Prints the pending values and any private or internal name found.

Usage (build.sh): python make_arxiv.py <paper>   after main.tex was compiled in <paper>/.latex
"""
import os
import re
import shutil
import sys
from pathlib import Path

paper = Path(sys.argv[1]); out = paper / "arxiv"
shutil.rmtree(out, ignore_errors=True); (out / "figures").mkdir(parents=True)


def uncommented(tex):
    tex = re.sub(r"(?m)^[ \t]*%.*\n", "", tex)  # a line that is only a comment
    return re.sub(r"(?<!\\)%.*\n[ \t]*", "", tex)  # the end of a line: TeX drops its newline too


def inlined(tex):
    return re.sub(r"\\input\{([^}]*)\}", lambda m: inlined(uncommented((paper / (m[1] + ".tex")).read_text(encoding="utf8"))).rstrip("\n"), tex)


values = (paper / "generated" / "values.tex").read_text(encoding="utf8")
VALUES = {m[1]: m[2] for m in re.finditer(r"(?m)^\\expandafter\\def\\csname val@(.*?)\\endcsname\{(.*)\}$", values)}
tex = inlined(uncommented((paper / "main.tex").read_text(encoding="utf8")).replace("\\input{generated/values}\n", ""))
macro = lambda name: re.search(r"(?m)^\\newcommand\{\\" + name + r"\}(\[1\])?\{(.*)\}\n", tex)
tex = tex.replace(macro("val")[0], "")
tex = re.sub(r"\\val\{([^}]*)\}", lambda m: VALUES.get(m[1], r"\pending{" + m[1] + "}"), tex)
pending = tex.count(r"\pending{") - (1 if macro("codeurl") else 0)  # values left unresolved (the code URL's own definition aside)
if not tex.count(r"\pending{"):  # nothing uses the macro any more
    tex = tex.replace(macro("pending")[0], "").replace("graphicx,xcolor,", "graphicx,")
tex = re.sub(r"\n{3,}", "\n\n", tex)
assert not re.search(r"\\(val|input)\{|(?<!\\)%", tex), "something was left unresolved"
(out / "main.tex").write_text("\\pdfoutput=1\n" + tex, encoding="utf8", newline="\n")
shutil.copy(paper / ".latex" / "main.bbl", out / "main.bbl")
for f in sorted(set(re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]*)\}", tex))):
    shutil.copy(paper / f"{f}.pdf", out / f"{f}.pdf")
text = tex + (out / "main.bbl").read_text(encoding="utf8")
names = re.findall(r"(?i:claude|gemini|anthropic|matteo\b|k-neutral|bpr-)|\b[klrfcd]\d?-(?:neutral|synth|wide|plain|head|lpft)[\w-]*|[A-Z]:[\\/]|/home/|Users[\\/]|\w+\.json|f1_protocol|f1_public|per_mdd|precomputed|AppData|Donn", text)
# Names that may not be written in the repository (the synthetic voices' provider, first names) come from PRIVATE_NAMES (build.sh).
if os.environ.get("PRIVATE_NAMES", "").strip():
    names += re.findall(f"(?i:{os.environ['PRIVATE_NAMES'].strip()})", text)
print("arxiv/:", sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()), "| pending values:", pending, "| code URL:", "pending" if macro("codeurl") and "pending" in macro("codeurl")[0] else "set", "| private or internal names:", names or "none")
