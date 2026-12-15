# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Values and tables of the second opinion and of the 972 new learners (results/second_opinion.json, written by
second_opinion.py); called by make_tables.py, which holds the formatting and the register of values.

Keys: so.<test>.<a>-<b> a difference in AUC with its interval; so.<test>.<a> an AUC; b+x the mean score of the base and x.
"""
T = {"new": "others, reliable", "newcon": "others, contrasts", "rom": "Romance, reliable", "fr": "French, reliable", "frcon": "French, contrasts", "l2": "L2-ARCTIC, all", "dev": "L2-ARCTIC, development",
     "held": "L2-ARCTIC, held out", "heldnew": "L2-ARCTIC, held out, new sentences"}
S = {"": "with blank", ".noblank": "without blank", ".free": "segmentation-free", ".rank": "ranks averaged"}
A = {"base": "base", "neutral": "neutral", "synth": "synth", "timit": "timit", "timit2": "timit2", "huper": "huper", "head": "head", "headn": "head, natives", "xlsr": "xlsr dictionary", "xlsrus": "xlsr american dictionary", "asr": "asr", "gbphone": "gbphone", "zipa": "zipa", "xeus": "xeus", "powsm": "powsm"}
A |= {f"b+{k}": f"base + {v}" for k, v in A.items() if k != "base"} | {"two": "two dictionary"}


def build(put_, load, G, f):
    nan = lambda v: any(x != x for x in v)
    put = lambda key, text, source, seeds="": None if text is None else put_(key, text, source, seeds)
    iv, auc, pct, points, num = f["iv"], f["auc"], f["pct"], f["points"], f["num"]
    X = load("second_opinion.json"); back = {v: k for k, v in A.items()}
    pair = lambda name: "-".join(back[x] for x in name.split(" - "))
    for t, name in T.items():
        n = X["tests"][name]
        for k in ("speakers", "sounds", "errors"):
            put(f"so.{t}.{k}", num(n[k]), f"second_opinion.json, tests / {name} / {k}")
        for s, score in S.items():
            for a, v in X["AUC"][name][score].items():
                put(f"so.{t}.{back[a]}{s}", None if nan(v) else auc(v[0]), f"second_opinion.json, AUC / {name} / {score} / {a}")
            for a, v in X["minus"][name][score].items():
                put(f"so.{t}.{pair(a)}{s}", None if nan(v) else iv(v), f"second_opinion.json, minus / {name} / {score} / {a}")
    if "xlsr dictionary" not in X["AUC"][T["new"]][S[""]]:  # the control is still training
        for k in ("new", "l2"):
            for p in ("b+xlsr-base", "b+timit-b+xlsr", "xlsr-base"):
                put(f"so.{k}.{p}", r"\pending{control}", "awaits x-xlsr-cl3-s0")
    put("so.languages", str(X["tests"]["others, reliable"]["languages"]), "second_opinion.json, tests / others, reliable / languages")
    for t, name in T.items():
        for a, v in X["caught"].get(name, {}).items():
            put(f"so.{t}.caught.{back[a]}", pct(v[0]), f"second_opinion.json, caught / {name} / {a}")
        for a, v in X["caught, minus"].get(name, {}).items():
            put(f"so.{t}.caught.{pair(a)}", points(v), f"second_opinion.json, caught, minus / {name} / {a}")
    for t, name in (("new", "others, reliable"), ("newcon", "others, contrasts"), ("fr", "French, reliable"), ("frcon", "French, contrasts")):
        for a, v in X["written"][name].items():
            for k, x in v.items():
                put(f"so.{t}.{k}.{back[a]}", pct(x["value"][0]), f"second_opinion.json, written / {name} / {a} / {k}")
                for b in ("base", "neutral"):
                    if back[a] != b:
                        put(f"so.{t}.{k}.{back[a]}-{b}", points(x[f"minus {b}"]), f"second_opinion.json, written / {name} / {a} / {k} / minus {b}")
    # Every unit of the paragraph, the excluded ones included (all_units_eval.py).
    units = load("all_units.json")
    for t, test in (("new", "new learners"), ("fr", "French learners")):
        for u in ("all", "excluded"):
            for key, name in (("neutral-base", "dictionary - base"), ("synth-neutral", "contradictions - dictionary"), ("b+timit-base", "base + timit - base")):
                put(f"units.{t}.{u}.{key}", iv(units[test][u][name]), f"all_units.json, {test} / {u} / {name}")
    put("units.excluded", str(units["units"]["excluded"]), "all_units.json, units / excluded")
    D = lambda t, a, b="base", s="with blank": X["minus"][T[t]][s].get(f"{A[a]} - {A[b]}")
    cell = lambda v: "--" if v is None else (r"\textbf{" + iv(v) + "}" if v[1] > 0 else iv(v))
    table = lambda name, cols, head, rows: (G / f"{name}.tex").write_text(f"\\begin{{tabular}}{{@{{}}{cols}@{{}}}}\n\\toprule\n{head} \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf8")

    # What fine-tuning does.
    V = lambda k: rf"\val{{{k}}}"
    rows = [rf"Base, not adapted & {V('base.per')} & {V('so.new.expected.base')} & {V('so.l2.base')} & {V('so.new.base')} & {V('so.fr.base')} \\", r"\midrule",
            rf"Fine-tuned, dictionary labels & {V('neutral.per')} & {V('so.new.expected.neutral')} & {cell(D('l2', 'neutral'))} & {cell(D('new', 'neutral'))} & {cell(D('fr', 'neutral'))} \\",
            rf"Fine-tuned, with contradictions & {V('synth.per')} & {V('so.new.expected.synth')} & {cell(D('l2', 'synth'))} & {cell(D('new', 'synth'))} & {cell(D('fr', 'synth'))} \\", r"\midrule",
            rf"Contradictions $-$ dictionary labels & & & {cell(D('l2', 'synth', 'neutral'))} & {cell(D('new', 'synth', 'neutral'))} & {cell(D('fr', 'synth', 'neutral'))} \\"]
    table("tab-adapt", "lrrlll", " & Native & Dict.\\ phone & \\multicolumn{3}{c}{Phone-stratified AUC: the base\'s, then change from the base} \\\\\n\\cmidrule(l){4-6}\n & PER (\\%) & at errors (\\%) & L2-ARCTIC & New Archive learners & French learners", rows)

    # Which second opinion.
    def line(label, labels, a, t2="held"):
        return rf"{label} & {labels} & {cell(D(t2, a))} & {cell(D("new", a))} & {cell(D(t2, "b+" + a))} & {cell(D('new', 'b+' + a))} \\"
    rows = [line("Base, fine-tuned (Section~\\ref{sec:adapt})", "dictionary", "neutral"), line(r"\quad with contradictions", r"dictionary + French-typical c.", "synth"), line("English encoder, ASR-trained", r"dictionary + any-sound c.", "asr"),
            line("XLS-R 300M (control, British speech)", "dictionary", "xlsr"), line("XLS-R 300M (control, American speech)", "dictionary", "xlsrus"), r"\midrule",
            line("XLS-R 300M, TIMIT", "hand", "timit"), line("XLS-R 300M, TIMIT, other author", "hand", "timit2"), line("HuPER, WavLM large", "hand, then corrected", "huper")]
    # The label-only control (METHODOLOGY.md §4.57, timit-labels.json): the same TIMIT audio, encoder and recipe, one run per labelling.
    HO = load("referee.json")["held out (6), seed 0"]; TL = load("timit-labels.json")["minus"]; tl = lambda t, a: cell(HO[f"{a} - base"] if t == "held" else TL[t]["paper's score"][f"{a} - base"])
    rows += [r"\midrule"] + [rf"XLS-R 300M, TIMIT audio, our run & {labels} & {tl("held", a)} & {tl("972 learners", a)} & {tl("held", "base + " + a)} & {tl('972 learners', 'base + ' + a)} \\"
                             for a, labels in (("dictionary", "dictionary"), ("hand", "hand"))]
    table("tab-opinions", "llllll", " & Labels of its & \\multicolumn{2}{c}{Alone $-$ base} & \\multicolumn{2}{c}{Averaged with the base $-$ base} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(l){5-6}\nSecond recognizer & native speech & L2-ARCTIC, held out & New learners & L2-ARCTIC, held out & New learners", rows)

    # The three scores, every test, and MaxLogit (maxlogit.json, METHODOLOGY.md §4.67; pairs: scores averaged, as Eq. 2).
    try:
        ML = load("maxlogit.json")
    except FileNotFoundError:
        ML = None
    MLN = {"neutral": "dictionary", "synth": "contradictions", "base": "base", "b+neutral": "base + dictionary", "b+xlsr": "base + british control",
           "b+timit": "base + timit", "b+xlsrus": "base + american control", "b+head": "base + head"}
    MLT = {"l2": "L2-ARCTIC (24)", "heldnew": "L2-ARCTIC, held out, new sentences", "new": "new learners", "fr": "French learners"}
    ml = lambda t, name: "--" if ML is None else cell(ML["minus"][MLT.get(t, t)]["scores averaged"].get(name))
    rows = []
    for a, b, label in (("neutral", "base", "Dictionary labels $-$ base"), ("synth", "neutral", "Contradictions $-$ dictionary"), ("synth", "base", "Contradictions $-$ base"), ("b+neutral", "base", "Base + dictionary $-$ base"),
                        ("b+xlsr", "base", "Base + British control $-$ base"), ("b+timit", "base", "Base + TIMIT $-$ base"), ("b+timit", "b+xlsr", "Base + TIMIT $-$ base + British control"), ("b+xlsrus", "base", "Base + American control $-$ base"), ("b+timit", "b+xlsrus", "Base + TIMIT $-$ base + American control"), ("b+head", "base", "Base + head $-$ base")):
        for i, (t, name) in enumerate((("heldnew" if "head" in a else "l2", r"L2-ARCTIC$^a$" if "head" in a else "L2-ARCTIC"), ("new", "New learners"), ("fr", "French learners"))):
            rows.append(rf"{'' if i else label} & {name} & " + " & ".join(cell(D(t, a, b, s)) for s in list(S.values())[:3]) + f" & {ml(t, f'{MLN[a]} - {MLN[b]}')}" + r" \\")
        rows.append(r"\addlinespace[2pt]")
    # The label-only control (timit-labels.json, both seeds): not read with the segmentation-free score, nor on the French learners.
    TLJ = load("timit-labels.json")
    for seed, (label, block) in enumerate((("TIMIT audio: hand $-$ dictionary pair", TLJ), (r"\quad second seed", TLJ.get("seed 1")))):
        if block:
            for i, (t, name, mt) in enumerate((("L2-ARCTIC (24)", "L2-ARCTIC", "l2"), ("972 learners", "New learners", "new"))):
                rows.append(rf"{'' if i else label} & {name} & " + " & ".join(cell(block["minus"][t][s]["base + hand - base + dictionary"]) for s in ("paper's score", "without blank"))
                            + f" & -- & {ml(mt, f'base + timit hand s{seed} - base + timit dictionary s{seed}')}" + r" \\")
    rows.append(r"\addlinespace[2pt]")
    table("app-three", "llllll", "Change in AUC & Learners & Blank a competitor & Blank left out & Segmentation-free & MaxLogit", rows[:-1])

    # Other public recognizers tried as partners.
    rows = [rf"{n} & {c} & " + " & ".join(cell(D(t, a)) for a in (k, "b+" + k) for t in ("l2", "fr")) + r" \\" for k, n, c in (
        ("gbphone", "GBPhone", r"\citep{gbphone2025}"), ("zipa", "ZIPA-large", r"\citep{zipa2025}"), ("xeus", "PhoneticXEUS", r"\citep{xeus2026}"), ("powsm", "POWSM-CTC", r"\citep{powsm2025}"))]
    table("app-partners", "llllll", " & & \\multicolumn{2}{c}{Alone $-$ base} & \\multicolumn{2}{c}{Averaged with the base $-$ base} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(l){5-6}\nRecognizer & & L2-ARCTIC & French learners & L2-ARCTIC & French learners", rows)
    return X
