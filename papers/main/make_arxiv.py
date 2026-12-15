# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Writes paper_main/arxiv/, the folder to upload: main.tex with every generated value and table inlined, our conditionals
resolved and comments removed, main.bbl, the figures used and t3.cmap. Nothing else goes in it. A value whose result file is not
there yet stays \\pending{key} (the macro is kept only then). Prints the pending values and any private or internal name found.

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
FLAGS = {m[1]: m[2] == "true" for m in re.finditer(r"(?m)^\\newif\\if(\w+)\\\1(true|false)$", values)}
tex = inlined(uncommented((paper / "main.tex").read_text(encoding="utf8")).replace("\\input{generated/values}\n", ""))
macro = lambda name: re.search(r"(?m)^\\newcommand\{\\" + name + r"\}(\[1\])?\{(.*)\}\n", tex)
tex = tex.replace(macro("val")[0], "").replace(macro("pt")[0], "").replace(re.search(r"(?m)^\\def\\ptgrab.*\n", tex)[0], "")
tex = re.sub(r"\\pt\{([^}]*)\}", lambda m: VALUES[m[1]].split(" [")[0] if m[1] in VALUES else r"\pending{" + m[1] + "}", tex)
tex = re.sub(r"\\val\{([^}]*)\}", lambda m: VALUES.get(m[1], r"\pending{" + m[1] + "}"), tex)


def resolved(tokens, stop=False):
    """Text of a token list, our conditionals replaced by the branch taken."""
    text, other, branch = [], [], None
    while tokens:
        t = tokens.pop(0)
        if m := re.match(r"\\if(\w+)", t):
            yes, no = resolved(tokens, True); part = yes if FLAGS[m[1]] else no
            (text if branch is None else other).append(part)
        elif stop and t.startswith(r"\else"):
            branch = True
        elif stop and t.startswith(r"\fi"):
            break
        else:
            (text if branch is None else other).append(t)
    return ("".join(text), "".join(other)) if stop else "".join(text)


body = tex.index(r"\begin{document}")
if FLAGS:
    pattern = r"(\\(?:if(?:" + "|".join(FLAGS) + r")|else|fi)(?![A-Za-z])(?:\{\}|[ \t]*\n?[ \t]*))"
    tex = tex[:body] + resolved([t for t in re.split(pattern, tex[body:]) if t])
tex = re.sub(r"\n{3,}", "\n\n", tex)
pending = sorted(set(re.findall(r"\\pending\{([^}]+)\}", tex)))
if not pending and r"\pending" not in tex[tex.index(r"\begin{document}"):]:
    tex = tex.replace(macro("pending")[0], "").replace("graphicx,xcolor,", "graphicx,")
assert not re.search(r"\\(val|input|pt)\{|(?<!\\)%", tex.replace(r"\if\relax", "")), "something was left unresolved"
(out / "main.tex").write_text("\\pdfoutput=1\n" + tex, encoding="utf8", newline="\n")
shutil.copy(paper / ".latex" / "main.bbl", out / "main.bbl"); shutil.copy(paper / "t3.cmap", out / "t3.cmap")
for f in sorted(set(re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]*)\}", tex))):
    shutil.copy(paper / f"{f}.pdf", out / f"{f}.pdf")
text = tex + (out / "main.bbl").read_text(encoding="utf8")
# Private or internal: AI products, the owner's application, first names, run names, file and folder names. Names that may not be
# written in the repository (the synthetic voices' provider among them) come from PRIVATE_NAMES (set by build.sh).
names = re.findall(r"(?i:claude|gemini|anthropic|openai\b|chatgpt|gpt-\d|matteo\b|k-neutral|bpr-|live take|takes of|a3m|cl11|@a\d)"
                   r"|\b[klrfcdmx]\d?-(?:neutral|synth|wide|plain|head|lpft|mute|koel|xlsr|full|llrd|asr|ssl|mix)[\w-]*|timit-xlsr|[A-Z]:[\\/]|/home/|Users[\\/]|\w+\.json|\w+\.py\b|precomputed|AppData|Donn", text)
private = os.environ.get("PRIVATE_NAMES", "").strip()
if private:
    names += re.findall(f"(?i:{private})", text)
else:
    print("make_arxiv.py: warning: PRIVATE_NAMES is not set; the provider's name is not checked", file=sys.stderr)
synth = len(re.findall(r"(?<!/)(?<!\\pending\{)SynthAnglish", tex))  # named in its one paragraph only (its address not counted)
assert synth <= 1, f"the synthetic set is named {synth} times; one paragraph only"
assert not names, f"private or internal names in arxiv/: {names}"
print("arxiv/:", sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()), "| pending values:", pending or "none", "| private or internal names: none")
