# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Tables and values that come from extra_eval.py, connected.py, scoring_checks.py and the training logs; called by
make_tables.py, which holds the formatting and the register of values. SOURCES says what each table is read from.
"""
import math

ARMS = (("neutral", "Neutral splices"), ("synth", "French-typical"), ("wide", "Any-sound"))
SETS = (("reliable", "Archive"), ("contrasts", "Archive contrasts"), ("L2-ARCTIC", "L2-ARCTIC"))
SOURCES = {}
IPA = {"θ": r"\textipa{T}", "ð": r"\textipa{D}", "ɹ": r"\textipa{\*r}", "ŋ": r"\textipa{N}", "ʃ": r"\textipa{S}", "ʒ": r"\textipa{Z}", "ɡ": r"\textipa{g}", "ɪ": r"\textipa{I}", "ɜ": r"\textipa{3}", "ə": r"\textipa{@}",
       "ɛ": r"\textipa{E}", "ʌ": r"\textipa{2}", "ɔ": r"\textipa{O}", "ʊ": r"\textipa{U}", "ɒ": r"\textipa{6}", "ɑ": r"\textipa{A}", "ɐ": r"\textipa{5}", "æ": r"\textipa{\ae}", "ʁ": r"\textipa{K}", "β": r"\textipa{B}",
       "ʔ": r"\textipa{P}", "ː": r"\textipa{:}", "ɫ": r"\textipa{\textltilde}", "ɚ": r"\textipa{\textrhookschwa}", "ʰ": r"\textsuperscript{h}", "ʲ": r"\textsuperscript{j}", "ˤ": r"\textsuperscript{\textipa{Q}}",
       "ã": r"\textipa{\~a}", "ĩ": r"\textipa{\~i}", "ũ": r"\textipa{\~u}", "ä": r"\textipa{\"a}", "ɨ": r"\textipa{1}", "ʉ": r"\textipa{0}", "ɾ": r"\textipa{R}", "ø": r"\o{}", "œ": r"\oe{}", "y": "y"}
MARKS = {"\u0303": r"\~", "\u032a": r"\|[", "\u0329": r"\s", "\u031d": r"\|'", "\u030a": r"\r", "\u0308": r'\"'}


def ipa(text):
    """Phonetic symbols as tipa commands (combining marks wrap the symbol before them)."""
    out = []
    for c in text:
        if c in MARKS and out:
            out[-1] = r"\textipa{" + MARKS[c] + "{" + out[-1] + "}}"
        else:
            out.append(IPA.get(c, c))
    return "".join(out)


def build(put, load, G, f, SEEDS):
    """f: the formatting functions of make_tables.py (auc, iv, pct, signed, points, num)."""
    auc, iv, pct, signed, num = f["auc"], f["iv"], f["pct"], f["signed"], f["num"]
    X, K, S, T, L = load("extra.json"), load("connected.json"), load("scoring_checks.json"), load("test_counts.json"), load("training_logs.json")
    C = load("core.json")["comparisons"]
    sf = load("saa-sf.json") if (G.parent / "results" / "p1" / "saa-sf.json").exists() else None
    wait = r"\pending{scores to come}"

    def table(name, spec, head, rows, source, long=False):
        body = "\\toprule\n" + head + " \\\\\n\\midrule\n" + ("\\endhead\n\\bottomrule\n\\endfoot\n" if long else "") + "\n".join(rows) + ("\n" if long else "\n\\bottomrule\n")
        env = "longtable" if long else "tabular"
        (G / f"{name}.tex").write_text(f"\\begin{{{env}}}{{@{{}}{spec}@{{}}}}\n{body}\\end{{{env}}}\n", encoding="utf8")
        SOURCES[name] = source

    # ---- The same comparisons under three scores -------------------------------------------------------------------------------
    B = S["blank, differences"]
    both = {r for r in S["blank"]}
    three = all(f"{k} x3 - base" in B for k, _ in ARMS)  # else seed 0 alone, whose outputs came first
    SEED0 = {"neutral x3": "k-neutral-cl11-s0", "synth x3": "k-synth-cl11-s0", "wide x3": "k-wide-cl11-s0"}
    ROWS = [("Neutral splices $-$ base", "neutral x3", "base", "neutral 10.87 h - base", ("k-neutral-cl11-s0", "base"), "P1"),
            ("French-typical $-$ neutral", "synth x3", "neutral x3", "synth 10.87 h - neutral 10.87 h", ("k-synth-cl11-s0", "k-neutral-cl11-s0"), "P2"),
            ("Any-sound $-$ neutral", "wide x3", "neutral x3", "wide 10.87 h - neutral 10.87 h", ("k-wide-cl11-s0", "k-neutral-cl11-s0"), "P3"),
            ("Any-sound $-$ French-typical", "wide x3", "synth x3", "wide 10.87 h - synth 10.87 h", None, "P3b"),
            ("French-typical $-$ base", "synth x3", "base", "synth 10.87 h - base", ("k-synth-cl11-s0", "base"), "SB"),
            ("Any-sound $-$ base", "wide x3", "base", "wide 10.87 h - base", ("k-wide-cl11-s0", "base"), "WB"),
            ("ASR encoder $-$ base (seed 0)", "l-asr-s0", "base", None, ("l-asr-s0", "base"), "AB"),
            ("No splice $-$ base (seed 0)", "k-plain-cl11-s0", "base", None, ("k-plain-cl11-s0", "base"), "CB"),
            ("Neutral $-$ no splice (seed 0)", "k-neutral-cl11-s0", "k-plain-cl11-s0", None, ("k-neutral-cl11-s0", "k-plain-cl11-s0"), "NC"),
            ("Output layer only $-$ base (seed 0)", "k-head-cl11-s0", "base", None, ("k-head-cl11-s0", "base"), "HB")]
    if "asr x3 - base" in B:
        ROWS = [("ASR encoder $-$ base", "asr x3", "base", "ASR encoder, wide 25 % - base", ("l-asr-s0", "base"), "AB") if r[-1] == "AB" else r for r in ROWS]
    ROWS.append(("Neutral $-$ output layer only (seed 0)", "k-neutral-cl11-s0", "k-head-cl11-s0", None, ("k-neutral-cl11-s0", "k-head-cl11-s0"), "NH"))
    CORPUS = {"L2-ARCTIC": ("AUC L2-ARCTIC", "L2-ARCTIC", "L2-ARCTIC"), "reliable": ("AUC reliable", "reliable", "Archive, reliable"), "contrasts": ("AUC contrasts", "contrasts", "Archive, contrasts")}
    one = X["one_seed"]["differences"]
    ONE = {"l-asr-s0": "asr", "k-plain-cl11-s0": "plain", "k-neutral-cl11-s0": "neutral", "k-head-cl11-s0": "head", "base": "base"}
    OUT = {}
    for corpus, (c_core, c_blank, c_sf) in CORPUS.items():
        rows = []
        for label, a, b, core_name, pair, tag in ROWS:
            first = C[core_name][c_core] if core_name else B.get(f"{a} - {b}", {}).get("with blank", {}).get(c_blank) or one.get(f"{ONE.get(a)} - {ONE.get(b)}", {}).get(c_blank)
            second = B.get(f"{a} - {b}", {}).get("without blank", {}).get(c_blank)
            alone = not second and (second := B.get(f"{SEED0.get(a, a)} - {SEED0.get(b, b)}", {}).get("without blank", {}).get(c_blank)) is not None
            third = None
            if sf and pair:
                x, y = pair
                third = sf["minus base"].get(x, {}).get("GOP-SF-SD", {}).get(c_sf) if y == "base" else sf["comparisons"].get(f"{x} - {y}", {}).get("GOP-SF-SD", {}).get(c_sf)
                if "x3" in a:  # the arms over their three seeds, drawn as in core_eval.py
                    arm = lambda n: {"neutral x3": "k-neutral-cl11", "synth x3": "k-synth-cl11", "wide x3": "k-wide-cl11", "asr x3": "l-asr"}.get(n, n)
                    third = sf.get("arms", {}).get(f"{arm(a)} (3) - base" if b == "base" else f"{arm(a)} - {arm(b)}", {}).get("GOP-SF-SD", {}).get(c_sf)
            if third is None and tag == "P3b":
                third = "none"  # sf_score.py does not compare the two kinds of contradictions
            OUT[tag, corpus] = (first, second, third)
            freeseeds = "3" if "x3" in a else "1"
            for k, v in zip(("with", "without", "free"), (first, second, third)):
                if v == "none":
                    put(f"score.{tag}.{corpus}.{k}", "--", "not computed by sf_score.py"); continue
                put(f"score.{tag}.{corpus}.{k}", iv(v) if v else r"\pending{score to come}", {"with": "core.json or scoring_checks.json", "without": "scoring_checks.json, blank, differences", "free": "saa-sf.json (sf_score.py)"}[k] + f", {a} - {b} / {c_blank}",
                    "3" if "x3" in a and (k == "with" or k == "without" and not alone or k == "free" and freeseeds == "3") else "1")
            rows.append(f"{label} & " + " & ".join("--" if v == "none" else (iv(v) + ("$^1$" if alone and v is second else "")) if v else r"\pending{}" for v in (first, second, third)) + r" \\" + ("\n\\midrule" if tag in ("P3b", "WB") else ""))
        table({"L2-ARCTIC": "tab-scores", "reliable": "app-scores-archive", "contrasts": "app-scores-contrasts"}[corpus], "llll", "Change in AUC & Blank a competitor & Blank left out & Segmentation-free", rows,
              "core.json, comparisons; scoring_checks.json, blank, differences; saa-sf.json (seed 0)")
    # Outcomes the text depends on: does the predicted sign hold, on L2-ARCTIC, without blank?
    known = bool(OUT["P1", "L2-ARCTIC"][1] and OUT["P2", "L2-ARCTIC"][1])
    flags = {"noblank": known, "lossholds": known and OUT["P1", "L2-ARCTIC"][1][2] < 0, "repairholds": known and OUT["P2", "L2-ARCTIC"][1][1] > 0, "repairarchive": known and OUT["P2", "reliable"][1][1] > 0,
             "three": three, "wideknown": bool(OUT["P3", "L2-ARCTIC"][1]), "swap": bool(OUT["P3", "reliable"][1]) and OUT["P3", "reliable"][1][1] > 0 >= OUT["P3", "reliable"][0][1] and OUT["P2", "reliable"][1][1] <= 0,
             "head": "head - base" in one, "headheld": "neutral - head" in one and one["neutral - head"]["L2-ARCTIC"][2] < 0, "free": bool(sf) and bool(OUT["P1", "L2-ARCTIC"][2]), "freeloss": bool(sf) and bool(OUT["P1", "L2-ARCTIC"][2]) and OUT["P1", "L2-ARCTIC"][2][2] < 0, "freerepair": bool(sf) and bool(OUT["P2", "L2-ARCTIC"][2]) and OUT["P2", "L2-ARCTIC"][2][1] > 0,
             "freerepairarchive": bool(sf) and bool(OUT["P2", "reliable"][2]) and OUT["P2", "reliable"][2][1] > 0, "plain": OUT["CB", "L2-ARCTIC"][0] is not None, "plainloss": OUT["CB", "L2-ARCTIC"][0] is not None and OUT["CB", "L2-ARCTIC"][0][2] < 0,
             "scaling": len(X["one_seed"]["slopes"]) == 3, "window": "plain trained at 500 ms - base 500 ms" in one}
    put("blank.seeds", "three seeds" if three else "seed 0 only", "scoring_checks.json, blank: the runs scored without blank")
    EARLY = [("f1-lpft x3 - base", "early.native"), ("d1-lpft-synth x2 - f1-lpft x3", "early.gain"), ("d1-lpft-synth x2 - base", "early.synth"), ("f1-head - base", "early.head"), ("app-synth - base", "early.app"), ("w2vbert-probe - base", "early.frozen")]
    for pair, key in EARLY:
        for k, n in (("with", "with blank"), ("without", "without blank")):
            put(f"{key}.{k}", iv(B[pair][n]["L2-ARCTIC"]), f"scoring_checks.json, blank, differences / {pair} / {n} / L2-ARCTIC", "3" if "x3 - base" in pair else "2 vs 3" if "x3" in pair else "2" if "x2" in pair else "1")
    LABEL = {"base": "Base", "koel": "KoelLabs", "gbphone": "GBPhone", "zipa": "ZIPA-large", "xeus": "PhoneticXEUS", "powsm": "POWSM-CTC", "l-asr-s0": "ASR encoder, seed 0", "app-synth": "French-typical, 4-bit copy of seed 0", "f1-head": "Earlier series: output layer only",
             "f1-lpft": "Earlier series: LP-FT, seed 0", "f1-lpft-s1": r"\quad seed 1", "f1-lpft-s2": r"\quad seed 2", "d1-lpft-synth": "Earlier series: contradictions, seed 0", "d1-lpft-synth-s1": r"\quad seed 1", "w2vbert-probe": "Frozen w2v-BERT 2.0, output layer",
             "k-plain-cl11-s0": "No splice, seed 0", "k-head-cl11-s0": "Output layer only, seed 0", "base-w500": "Base read at 0.5 s", "k-plain-cl11-s0-w500": "No splice, read at 0.5 s", "k-plain-b500-cl11-s0": "No splice, trained and read at 0.5 s"}
    LABEL |= {f"k-{k}-cl11-s{i}": f"{n}, seed {i}" for k, n in ARMS for i in range(3)} | {f"l-asr-s{i}": f"ASR encoder, seed {i}" for i in range(3)}
    rows = []
    for r in [r for r in LABEL if r in both]:
        v = S["blank"][r]; w, o = v["AUC"]["with blank"], v["AUC"]["without blank"]; fr = v["frames per token"]
        cell = lambda d, m: auc(d[m][0]) if m in d else "--"
        rows.append(f"{LABEL[r]} & " + " & ".join(f"{cell(w, m)} & {cell(o, m)}" for m in ("reliable", "contrasts", "L2-ARCTIC")) + f" & {fr.get('Archive, learners', 0) or float('nan'):.2f} & ".replace("nan", "--") + f"{fr.get('L2-ARCTIC', float('nan')):.2f}".replace("nan", "--") + r" \\")
    table("app-blank", "lrrrrrrrr", " & \\multicolumn{2}{c}{Archive} & \\multicolumn{2}{c}{Archive contrasts} & \\multicolumn{2}{c}{L2-ARCTIC} & \\multicolumn{2}{c}{Frames per token} \\\\\nRecognizer & with & without & with & without & with & without & Archive & L2-ARCTIC", rows,
          "scoring_checks.json, blank (AUC with and without blank; frames per token)")
    for r in ("base", "l-asr-s0", "app-synth", "f1-lpft"):
        fr = S["blank"][r]["frames per token"]; put(f"frames.{r}", f"{fr.get('L2-ARCTIC'):.2f}", f"scoring_checks.json, blank / {r} / frames per token / L2-ARCTIC", "1")
    put("frames.none", str(sum(v["units without frames"] for v in S["blank"].values())), "scoring_checks.json, blank, units without frames, all recognizers")

    # ---- Notation --------------------------------------------------------------------------------------------------------------------
    N = S["notation"]
    for k, n in (("own", "own symbols"), ("all", "all merged"), ("r", "only ɹ")):
        put(f"notation.con.{k}", auc(N[n]["all contrasts"]), f"scoring_checks.json, notation / {n} / all contrasts", "1"); put(f"notation.r.{k}", auc(N[n]["ɹ"]), f"scoring_checks.json, notation / {n} / r", "1")
    put("notation.rel.own", auc(N["own symbols"]["all reliable"]), "scoring_checks.json, notation / own symbols / all reliable", "1")
    put("notation.rel.all", auc(N["all merged"]["all reliable"]), "scoring_checks.json, notation / all merged / all reliable", "1")
    put("vocabulary", str(S["vocabulary"]["symbols"]), "scoring_checks.json, vocabulary / symbols"); put("vocabulary.merged", str(S["vocabulary"]["after merging"]), "scoring_checks.json, vocabulary / after merging")
    m = {k: v for k, v in S["merged symbols"].items() if len(v) > 1}
    items = [f"{ipa(k)}: " + " ".join(ipa(x) for x in sorted(v, key=lambda x: (len(x), x))) for k, v in sorted(m.items())]
    (G / "app-merged.tex").write_text("; ".join(items) + ".\n", encoding="utf8"); SOURCES["app-merged"] = "scoring_checks.json, merged symbols"

    # ---- What recognizers write ----------------------------------------------------------------------------------------------------------
    DEC = X["decoded"]
    NAMES = [("base", "Base"), ("neutral", "Neutral splices"), ("synth", "French-typical"), ("wide", "Any-sound"), ("app-synth", "French-typical, 4-bit$^a$"), ("asr", "ASR encoder")]
    COLS = ("England PER", "learner PER", "expected phone", "heard phone")
    rows = []
    for k, label in NAMES:
        if k == "app-synth" and "synth" in DEC:
            continue
        n = DEC[k]["runs"] if k in DEC else 0
        rows.append(f"{label} & {n or ''} & " + " & ".join(pct(DEC[k][c]["value"][0]) if n else r"\pending{}" for c in COLS) + r" \\")
    table("tab-written", "lcrrrr", " & & \\multicolumn{2}{c}{PER (\\%)} & \\multicolumn{2}{c}{At an error (\\%)} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(l){5-6}\nRecognizer & Seeds & natives & learners & expected & heard", rows, "extra.json, decoded")
    for k in [k for k, _ in NAMES if k in DEC] + ["koel", "gbphone", "zipa", "xeus", "powsm", "r11-lpft-l2a-only", "r12-lpft-human", "base-w2000", "base-w1000", "base-w500", "base-w300"]:
        for c, short in zip(COLS, ("native", "learner", "expected", "heard")):
            put(f"dec.{k}.{short}", pct(DEC[k][c]["value"][0]), f"extra.json, decoded / {k} / {c}", str(DEC[k]["runs"]))
            if k != "base":
                put(f"dec.{k}-base.{short}", f["points"](DEC[k][c]["minus base"]), f"extra.json, decoded / {k} / {c} / minus base", str(DEC[k]["runs"]))
    DD = X["decoded, differences"]
    for pair, key in (("r12-lpft-human - r11-lpft-l2a-only", "dec.many-few"), ("synth - neutral", "dec.synth-neutral"), ("neutral - base", "dec.neutral-base.paired"), ("wide - neutral", "dec.wide-neutral")):
        for c, short in zip(COLS, ("native", "learner", "expected", "heard")):
            put(f"{key}.{short}", f["points"](DD[pair][c]) if pair in DD else r"\pending{}", f"extra.json, decoded, differences / {pair} / {c}", str(min(DD[pair]["runs"])) if pair in DD else "")
    flags["written"] = "neutral" in DEC and "synth" in DEC; flags["writtenwide"] = "wide" in DEC
    put("written.seeds", {1: "one seed each", 2: "two seeds each", 3: "three seeds each"}[min(DEC.get(k, {"runs": 3})["runs"] for k in ("neutral", "synth"))], "extra.json, decoded / neutral, synth / runs")
    best = "synth" if "synth" in DEC else "app-synth"  # the full-precision recognizer once its output is there, its 4-bit copy before
    for c, short in zip(COLS, ("native", "learner", "expected", "heard")):
        put(f"typ.{short}", pct(DEC[best][c]["value"][0]), f"extra.json, decoded / {best} / {c}", str(DEC[best]["runs"])); put(f"typ-base.{short}", f["points"](DEC[best][c]["minus base"]), f"extra.json, decoded / {best} / {c} / minus base", str(DEC[best]["runs"]))
    put("typ.note", {"synth": {1: "one seed", 3: "three seeds"}.get(DEC[best]["runs"], "two seeds"), "app-synth": "4-bit copy of one seed"}[best], f"extra.json, decoded / {best} / runs")
    ALL = [("base", "Base"), ("koel", "KoelLabs"), ("gbphone", "GBPhone"), ("zipa", "ZIPA-large"), ("xeus", "PhoneticXEUS"), ("powsm", "POWSM-CTC"), ("neutral", "Neutral splices"), ("synth", "French-typical"), ("wide", "Any-sound"),
           ("app-synth", "French-typical, 4-bit copy of seed 0"), ("app-base", "Base, 4-bit"), ("asr", "ASR encoder"), ("r11-head-l2a-only", "Human labels, 2.6 h, output layer only"), ("r11-lpft-l2a-only", "Human labels, 2.6 h"),
           ("r12-head-human", "Human labels, 7.4 h, output layer only"), ("r12-lpft-human", "Human labels, 7.4 h"), ("base-w2000", "Base read in windows of 2 s"), ("base-w1000", r"\quad 1 s"), ("base-w500", r"\quad 0.5 s"), ("base-w300", r"\quad 0.3 s")]
    rows = [f"{n} & {DEC[k]['runs']} & " + " & ".join(f"{pct(DEC[k][c]['value'][0])} [{pct(DEC[k][c]['value'][1])}, {pct(DEC[k][c]['value'][2])}]" for c in COLS) + r" \\" for k, n in ALL if k in DEC]
    table("app-written", "lcllll", "Recognizer & Runs & PER, natives & PER, learners & Expected phone at an error & Heard phone at an error", rows, "extra.json, decoded (95 % intervals: natives or learners, and words for the last two)")

    # ---- The Archive and L2-ARCTIC, every recognizer -----------------------------------------------------------------------------------------
    A, L2 = X["archive"], X["l2arctic"]
    rows = []
    for k, n in ALL + [("kb-fused", "KoelLabs and base, geometric mean per frame"), ("kb-arith", "KoelLabs and base, arithmetic mean per frame")]:
        if k in A:
            rows.append(f"{n} & " + " & ".join(f"{auc(A[k][m]['AUC'][0])} & {iv(A[k][m]['minus base']) if k != 'base' else ''}" for m in ("reliable", "contrasts")) + r" \\")
    table("app-archive", "lrlrl", " & \\multicolumn{2}{c}{Archive} & \\multicolumn{2}{c}{Archive contrasts} \\\\\nRecognizer & AUC & change from base & AUC & change from base", rows, "extra.json, archive")
    GROUPS = [("Public recognizers", [("base", "Base"), ("app-base", "Base, 4-bit"), ("gbphone", "GBPhone"), ("zipa", "ZIPA-large"), ("xeus", "PhoneticXEUS"), ("powsm", "POWSM-CTC")]),
              ("Main experiment, 10.9 h", [("neutral", "Neutral splices"), ("synth", "French-typical contradictions"), ("wide", "Any-sound contradictions"), ("app-synth", "French-typical, 4-bit copy of seed 0"), ("asr", "ASR encoder, any-sound 25\\,\\%")]),
              ("Earlier series, 7.3 h, 32-bit", [("f1-head", "Output layer only"), ("f1-lpft", "Output layer, then all (LP-FT)"), ("f1-full-8ep", "All layers from the start, 8 epochs"), ("r1-full-fp32", "All layers from the start, 5 epochs"), ("f1-lpft-llrd", "LP-FT, layer-wise rate decay"),
                                                         ("f1-lpft-llrd-fr20", r"\quad with 20\,\% French"), ("f1-lpft-llrd-ml20", r"\quad with 20\,\% seven languages"), ("f1-head-fr20", r"Output layer only, 20\,\% French"), ("f1-lw2-head", "Output layer reading a learned mix of layers"),
                                                         ("wise-f1-lpft-0.25", "0.25 LP-FT + 0.75 base weights"), ("wise-f1-lpft-0.5", "0.5 LP-FT + 0.5 base weights"), ("wise-f1-lpft-0.75", "0.75 LP-FT + 0.25 base weights"),
                                                         ("c1-lpft-b1000-w1000", "LP-FT, blocks of 1 s"), ("c1-lpft-b500-w500", "LP-FT, blocks of 0.5 s"), ("d1-lpft-synth", "LP-FT, first version of the contradictions"), ("w2vbert-probe", "Frozen w2v-BERT 2.0, output layer")]),
              ("Earlier series, 7.3 h, bfloat16", [("r1-head", "Output layer only"), ("r1-lpft", "LP-FT"), ("r1-full", "All layers from the start"), ("r1-llrd", "Layer-wise rate decay"), ("r1-lpft-llrd", "LP-FT, layer-wise rate decay"), ("r1-lpft-llrd-fr20", r"\quad with 20\,\% French")])]
    rows = []
    for title, members in GROUPS:
        rows.append(rf"\multicolumn{{4}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        rows += [f"{n} & {len(L2[k]['runs'])} & {auc(L2[k]['AUC'][0])} & {iv(L2[k]['minus base']) if k != 'base' else ''} \\\\" for k, n in members]
    table("app-l2arctic", "lcrl", "Recognizer & Runs & AUC & Change from base", rows, "extra.json, l2arctic", long=True)
    for k in ("f1-lpft", "f1-head", "w2vbert-probe", "d1-lpft-synth", "c1-lpft-b500-w500", "c1-lpft-b1000-w1000", "f1-lw2-head"):
        put(f"l2.{k}", iv(L2[k]["minus base"]), f"extra.json, l2arctic / {k} / minus base", str(len(L2[k]["runs"])))
    put("l2.w2vbert-probe.auc", auc(L2["w2vbert-probe"]["AUC"][0]), "extra.json, l2arctic / w2vbert-probe / AUC", "1")
    H = X["held_out"]; R = H["recognizers"]
    HELD = [("base", "Base"), ("f1-lpft", "Native speech only (LP-FT)"), ("r5-head-l2a", r"Native and 30\,\% learner speech, output layer only"), ("r5-lpft-l2a", r"Native and 30\,\% learner speech (LP-FT)"), ("r5-lpft-llrd-l2a", r"\quad with layer-wise rate decay"),
            ("f1-lw2-head-l2a", r"\quad output layer reading a mix of layers"), ("r11-head-l2a-only", "Learner speech only, 2.6 h, output layer only"), ("r11-lpft-l2a-only", "Learner speech only, 2.6 h"), ("r12-head-human", "Learner speech only, 7.4 h, output layer only"),
            ("r12-lpft-human", "Learner speech only, 7.4 h"), ("d1-lpft-synth", "Native, first version of the contradictions"), ("w2vbert-probe", "Frozen w2v-BERT 2.0, output layer"), ("l-asr-s0", "ASR encoder, seed 0")]
    rows = [f"{n} & {len(R[k]['by seed'])} & {auc(R[k]['AUC'][0])} & {iv(R[k]['minus base']) if k != 'base' else ''} & {iv(R[k]['minus native only']) if k not in ('base', 'f1-lpft') else ''} \\\\" for k, n in HELD]
    table("app-heldout", "lcrll", "Recognizer & Runs & AUC & Change from base & Change from native only", rows, "extra.json, held_out")
    for k in ("f1-lpft", "r5-lpft-l2a", "r11-lpft-l2a-only", "r12-lpft-human", "c1-lpft-b500-w500", "w2vbert-probe"):
        put(f"six.{k}", iv(R[k]["minus base"]), f"extra.json, held_out / {k} / minus base", str(len(R[k]["by seed"])))
        put(f"six.{k}.native", iv(R[k]["minus native only"]), f"extra.json, held_out / {k} / minus native only", str(len(R[k]["by seed"])))
    put("six.positions", num(H["positions"]), "extra.json, held_out / positions"); put("six.errors", num(H["errors"]), "extra.json, held_out / errors")
    put("human.many-few.rel", iv(X["more human labels - fewer"]["reliable"]), "extra.json, more human labels - fewer / reliable", "1 vs 1")
    for k, n in (("few", "r11-lpft-l2a-only"), ("many", "r12-lpft-human")):
        for m, s in (("rel", "reliable"), ("con", "contrasts")):
            put(f"human.{k}.{m}", iv(A[n][m if m in A[n] else s]["minus base"]), f"extra.json, archive / {n} / {s} / minus base", "1")

    # ---- Breakdowns ------------------------------------------------------------------------------------------------------------------------------
    PAIR = (("neutral - base", "Neutral $-$ base"), ("synth - neutral", "French-typical $-$ neutral"), ("wide - neutral", "Any-sound $-$ neutral"), ("synth - base", "French-typical $-$ base"))

    def breakdown(name, section, first, label, extra):
        rows = [f"{label(k)} & " + " & ".join(str(v[e]) for e in extra) + f" & {auc(v['base AUC'][0])} & " + " & ".join(iv(v[p]) for p, _ in PAIR) + r" \\" for k, v in X[section].items()]
        table(name, "l" + "r" * len(extra) + "rllll", f"{first} & " + " & ".join(e.capitalize() for e in extra) + " & Base & " + " & ".join(n for _, n in PAIR), rows, f"extra.json, {section}")

    breakdown("app-first-language", "by_first_language", "First language", str.capitalize, ("speakers", "errors", "positions"))
    breakdown("app-phone", "by_phone", "Phone", lambda p: f"/{ipa(p)}/", ("errors", "positions"))
    breakdown("app-contrast", "by_contrast", "Contrast", lambda p: f"/{ipa(p)}/", ("units", "errors", "positions"))
    breakdown("app-taught", "taught, L2-ARCTIC", "Expected consonant", str.capitalize, ("errors", "positions"))
    for k, s in (("taught", "replaced in training"), ("other", "other consonants")):
        for p in ("neutral - base", "synth - neutral", "wide - neutral", "synth - base"):
            put(f"l2{k}.{p.replace(' - ', '-')}", iv(X["taught, L2-ARCTIC"][s][p]), f"extra.json, taught, L2-ARCTIC / {s} / {p}", "3")
        put(f"l2{k}.errors", num(X["taught, L2-ARCTIC"][s]["errors"]), f"extra.json, taught, L2-ARCTIC / {s} / errors")
    F, P = X["by_first_language"], X["by_phone"]
    for p, key in (("neutral - base", "loss"), ("synth - neutral", "gain")):
        v = sorted(x[p][0] for x in F.values())
        put(f"l1.{key}", f"{signed(v[0])} to {signed(v[-1])}", f"extra.json, by_first_language / {p}, lowest and highest of the six", "3")
    for ph, key in (("z", "z"), ("w", "w"), ("ɹ", "r"), ("l", "l")):
        for p, s in (("neutral - base", "loss"), ("synth - neutral", "gain"), ("synth - base", "net")):
            put(f"phone.{key}.{s}", iv(P[ph][p]), f"extra.json, by_phone / {ph} / {p}", "3")

    # ---- Seeds, controls, sizes ---------------------------------------------------------------------------------------------------------------------
    BS, SP = X["by_seed"], X["spread"]
    rows = [f"{n}, seed {i} & " + " & ".join(auc(BS[r][m]) for m, _ in SETS) + f" & {pct(next(x['best_val_per'] for x in L[r]['log'] if 'best_val_per' in x))} \\\\" for k, n, pre in (("neutral", "Neutral splices", "k-neutral-cl11-s"), ("synth", "French-typical", "k-synth-cl11-s"), ("wide", "Any-sound", "k-wide-cl11-s"), ("asr", "ASR encoder", "l-asr-s"))
            for i in range(3) for r in [f"{pre}{i}"]]
    table("app-seeds", "lrrrr", "Recognizer & Archive & Archive contrasts & L2-ARCTIC & Native PER (\\%)", rows, "extra.json, by_seed; training_logs.json, best_val_per")
    for k in ("neutral", "synth", "wide", "asr"):
        for m, s in (("reliable", "rel"), ("contrasts", "con"), ("L2-ARCTIC", "l2a")):
            put(f"spread.{k}.{s}", auc(SP[k][m]["range"]), f"extra.json, spread / {k} / {m} / range", "3")
    put("spread.l2a", auc(max(SP[k]["L2-ARCTIC"]["range"] for k in SP)), "extra.json, spread, largest range on L2-ARCTIC", "3"); put("spread.rel", auc(max(SP[k]["reliable"]["range"] for k in SP)), "extra.json, spread, largest range, reliable", "3")
    put("spread.con", auc(max(SP[k]["contrasts"]["range"] for k in SP)), "extra.json, spread, largest range, contrasts", "3")
    O = X["one_seed"]
    CON = [("plain - base", "No splice $-$ base"), ("neutral - plain", "Neutral splices $-$ no splice"), ("synth - plain", "French-typical $-$ no splice"), ("head - base", "Output layer only $-$ base"), ("neutral - head", "Neutral splices $-$ output layer only"), ("base 500 ms - base", "Base read at 0.5 s $-$ base"),
           ("plain trained at 500 ms - base 500 ms", "No splice, trained at 0.5 s $-$ base, both read at 0.5 s"), ("plain read at 500 ms - base 500 ms", "No splice, trained on whole utterances $-$ base, both read at 0.5 s"),
           ("plain trained at 500 ms - plain read at 500 ms", "Trained at 0.5 s $-$ trained on whole utterances, both read at 0.5 s")]
    rows = [f"{n} & " + " & ".join(iv(O["differences"][p][m]) if p in O["differences"] else r"\pending{}" for m, _ in SETS) + r" \\" for p, n in CON]
    table("app-controls", "llll", "Difference (seed 0 on both sides) & Archive & Archive contrasts & L2-ARCTIC", rows, "extra.json, one_seed / differences")
    for p, _ in CON:
        key = {"plain - base": "plain-base", "neutral - plain": "neutral-plain", "synth - plain": "synth-plain", "head - base": "head-base", "neutral - head": "neutral-head", "base 500 ms - base": "window-base", "plain trained at 500 ms - base 500 ms": "block-window", "plain read at 500 ms - base 500 ms": "read-window",
               "plain trained at 500 ms - plain read at 500 ms": "block-read"}[p]
        for m, s in (("reliable", "rel"), ("contrasts", "con"), ("L2-ARCTIC", "l2a")):
            put(f"one.{key}.{s}", iv(O["differences"][p][m]) if p in O["differences"] else r"\pending{control}", f"extra.json, one_seed / differences / {p} / {m}", "1 vs 1")
    put("one.neutral-base.l2a", iv(O["differences"]["neutral - base"]["L2-ARCTIC"]), "extra.json, one_seed / differences / neutral - base / L2-ARCTIC", "1 vs 1")
    HOURS = ("1.5", "2.82", "5.47", "10.87", "19.64")
    rows = []
    for h in HOURS:
        names = [("neutral" if h == "10.87" else f"neutral {h} h"), ("synth" if h == "10.87" else f"synth {h} h")]
        cell = lambda p, m: iv(O["differences"][p][m]) if p in O["differences"] else r"\pending{}"
        rows.append(f"{float(h):.1f} & " + " & ".join(cell(p, m) for m in ("reliable", "L2-ARCTIC") for p in (f"{names[0]} - base", f"{names[1]} - {names[0]}")) + r" \\" + ("\n\\midrule" if h == "10.87" else ""))
    table("app-scaling", "rllll", " & \\multicolumn{2}{c}{Archive} & \\multicolumn{2}{c}{L2-ARCTIC} \\\\\nHours & neutral $-$ base & French-typical $-$ neutral & neutral $-$ base & French-typical $-$ neutral", rows, "extra.json, one_seed / differences (seed 0)")
    of = lambda k, h: k if h == "10.87" else f"{k} {h} h"
    for key, pair in (("loss", lambda h: f"{of('neutral', h)} - base"), ("gain", lambda h: f"{of('synth', h)} - {of('neutral', h)}")):
        v = [O["differences"][pair(h)]["L2-ARCTIC"][0] for h in HOURS]
        for end, x in (("low", min(v)), ("high", max(v))):
            put(f"size.{key}.{end}", signed(x, 1, 3), f"extra.json, one_seed / differences, {key} at the five sizes / L2-ARCTIC", "1 per size")
    for k in ("neutral", "synth", "synth - neutral"):
        for m, s in (("reliable", "rel"), ("contrasts", "con"), ("L2-ARCTIC", "l2a")):
            put(f"slope.{k.replace(' - ', '-')}.{s}", iv(O["slopes"][k][m]) if k in O["slopes"] else r"\pending{sizes}", f"extra.json, one_seed / slopes / {k} / {m}", "1 per size")

    # ---- KoelLabs and the base together ------------------------------------------------------------------------------------------------------------------
    KB = X["KoelLabs + base"]; gains = KB["errors caught more, by range of correct productions flagged"]; parts = KB["by phone, share of the gain"]
    for k, v in gains.items():
        put(f"pair.roc.{k}", signed(v, 100, 1), f"extra.json, KoelLabs + base / errors caught more / {k}", "1")
    total = sum(v["contribution"] for v in parts.values()); top = list(parts.items())
    put("pair.phones", ", ".join(f"/{ipa(p)}/" for p, _ in top[:4]), "extra.json, KoelLabs + base / by phone, the four largest contributions", "1")
    put("pair.share", f"{100 * sum(v['contribution'] for _, v in top[:4]) / total:.0f}", "extra.json, KoelLabs + base / by phone, the four largest contributions over the total", "1")
    ch = X["choice"]; pair = ch["pairs chosen"]
    put("choice.times", str(pair.get("base+koel", 0)), "extra.json, choice / pairs chosen / base+koel"); put("choice.base", iv(ch["minus base"]), "extra.json, choice / minus base"); put("choice.single", iv(ch["minus best single"]), "extra.json, choice / minus best single")
    short = dict(base="Base", koel="KoelLabs", gbphone="GBPhone", zipa="ZIPA", xeus="XEUS", powsm="POWSM") | {"r11-lpft-l2a-only": "Human 2.6 h", "r12-lpft-human": "Human 7.4 h"}
    rows = [f"{' + '.join(short[x] for x in p.split('+'))} & {iv(v['reliable']['minus base'])} & {iv(v['contrasts']['minus base'])} \\\\" for p, v in X["pairs"].items()]
    half = (len(rows) + 1) // 2
    rows = [a[:-3] + " & " + (b if b else r"& & \\") for a, b in zip(rows[:half], rows[half:] + [""] * (2 * half - len(rows)))]
    table("app-pairs", "lll@{\\quad}lll", "Pair & Archive & Contrasts & Pair & Archive & Contrasts", rows, "extra.json, pairs")

    # ---- Connected speech, other scores -------------------------------------------------------------------------------------------------------------------------
    W = K["recognizers"]; M = ("natives' right units flagged", "learners' errors caught", "learners' right units flagged")
    READ = (("citation", "Citation forms"), ("rules", "\\quad + textbook rules"), ("synthetic", "\\quad + rules two of four synthetic voices apply"), ("natives", "\\quad + what three natives say (oracle)"))
    WHO = [("base", "Base"), ("neutral", None), ("app-synth", "French-typical, 4-bit copy of seed 0"), ("l-asr-s0", "ASR encoder, seed 0"), ("koel", "KoelLabs"), ("r11-lpft-l2a-only", "Human labels, 2.6 h"), ("r12-lpft-human", "Human labels, 7.4 h")]
    WHO += [(r, LABEL[r]) for r in W if r.startswith("k-") and r in LABEL]
    rows = []
    for r, n in WHO:
        if r in W and n:
            rows.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{n}}}}} \\")
            rows += [f"{label} & {auc(W[r][k]['AUC']['value'][0])} & " + " & ".join(pct(W[r][k][c]["value"][0]) + ("" if k == "citation" else f" ({f['points'](W[r][k][c]['minus citation'])})") for c in M) + r" \\" for k, label in READ]
    table("app-connected", "lrlll", "Expected reading & AUC & Natives' right units flagged & Learners' errors caught & Learners' right units flagged", rows, "connected.json, recognizers", long=True)
    for k in ("rules", "synthetic", "natives"):
        for c, s in zip(M, ("natives", "errors", "right")):
            put(f"speech.{k}.{s}", f["points"](W["base"][k][c]["minus citation"]), f"connected.json, recognizers / base / {k} / {c} / minus citation", "1")
        put(f"speech.{k}.auc", iv(W["base"][k]["AUC"]["minus citation"]), f"connected.json, recognizers / base / {k} / AUC / minus citation", "1")
    for c, s in zip(M, ("natives", "errors", "right")):
        put(f"speech.citation.{s}", pct(W["base"]["citation"][c]["value"][0]), f"connected.json, recognizers / base / citation / {c}", "1")
    put("speech.departures", pct(K["citation forms not used"]["natives"]), "connected.json, citation forms not used / natives"); put("speech.rules", str(K["units with a rule"]), "connected.json, units with a rule")
    rows = [f"{n} & " + " & ".join(iv(K["scores"][r][s][k]["minus plain"]) for s in ("reliable", "contrasts") for k in ("minus natives' mean", "minus synthetic voices' mean", "against typical substitutions")) + r" \\" for r, n in WHO if n and r in K["scores"]]
    table("app-references", "lllllll", " & \\multicolumn{3}{c}{Archive} & \\multicolumn{3}{c}{Archive contrasts} \\\\\nRecognizer & natives' mean & synthetic mean & typical subst. & natives' mean & synthetic mean & typical subst.", rows, "connected.json, scores (minus the plain ratio)")

    # ---- Examples -------------------------------------------------------------------------------------------------------------------------------------------------
    E = X["examples"]; show = [("base", "Base"), ("k-neutral-cl11-s0", "Neutral"), ("k-synth-cl11-s0", "Fr.-typ."), ("app-synth", "Fr.-typ.$^a$"), ("l-asr-s0", "ASR enc."), ("koel", "KoelLabs")]
    show = [(k, n) for k, n in show if k in E[0] and not (k == "app-synth" and "k-synth-cl11-s0" in E[0])]
    rows = [f"/{ipa(e['contrast'])}/ & {e['word'].lower()} & {ipa(e['dictionary'])} & {ipa(e['heard'])} & " + " & ".join((r"\textbf{%s}" if e[k] == e["dictionary"] else "%s") % ipa(e[k]) for k, _ in show) + r" \\" for e in E]
    table("tab-examples", "ll" + "l" * (2 + len(show)), " & Word & Dictionary & Heard & " + " & ".join(n for _, n in show), rows, "extra.json, examples")
    put("examples.speakers", ", ".join(dict.fromkeys(e["speaker"] for e in E)), "extra.json, examples / speaker")

    # ---- Development corpus ----------------------------------------------------------------------------------------------------------------------------------------
    dev = load("dev.json")
    DEV = [("base", "Base"), ("k-neutral-cl11-s0", "Neutral splices"), ("k-synth-cl11-s0", "French-typical"), ("k-wide-cl11-s0", "Any-sound 7\\,\\%, half of the audio"), ("l-wide25-half-s0", "Any-sound 25\\,\\%, half of the audio"), ("l-wide25-most-s0", "Any-sound 25\\,\\%, nine tenths of the audio"),
           ("l-ssl-s0", "Self-supervised encoder, any-sound 25\\,\\%"), ("l-asr-s0", "ASR encoder, any-sound 25\\,\\%, seed 0"), ("l-asr-s1", r"\quad seed 1"), ("l-asr-s2", r"\quad seed 2")]
    rows = [f"{n} & {auc(dev[r]['AUC'])} & {iv(dev[r]['minus base']) if r != 'base' else ''} & {pct(next(x['best_val_per'] for x in L[r]['log'] if 'best_val_per' in x)) if r != 'base' else ''} \\\\" for r, n in DEV]
    table("app-dev", "lrlr", "Recognizer (one run each) & AUC & Change from base & Native PER (\\%)", rows, "dev.json; training_logs.json")

    # ---- Every training run ------------------------------------------------------------------------------------------------------------------------------------------------
    START = {"d2-noaug-5e-6", "s1-full", "s1-full-lr3e-5-diverged", "s2-gradual", "s4-l2sp-0.1", "s4-l2sp-1", "d1-head"}

    def describe(r, c):
        bits = []
        if c.get("encoder"):
            bits.append("ASR encoder, " if "libri" in c["encoder"] else "Self-supervised encoder, ")
        elif r.startswith("l-"):
            bits.append("ASR encoder, " if "asr" in r else "Self-supervised encoder, " if "ssl" in r else "")
        base = "output layer only" if c.get("unfreeze") == "head" else "layers opened one by one" if c.get("unfreeze") == "gradual" else "LP-FT" if c.get("init") else "all layers"
        bits.append(base); more = []
        if c.get("llrd", 1) != 1: more.append("layer-wise decay 0.85")
        if c.get("l2sp") and r != "s4-l2sp-1": more.append(f"L2 penalty {c['l2sp']:g}")
        if r == "s4-l2sp-1": more.append("L2 penalty 1, output layer included")
        if c.get("crctc"): more.append("CR-CTC")
        if c.get("freeze_bottom") or r == "r1-freeze-bottom": more.append("input of the first layer frozen")
        if c.get("train_top"): more.append(f"top {c['train_top']} layers")
        if c.get("chunk_ms"): more.append(f"blocks of {c['chunk_ms'] / 1000:g} s")
        if c.get("layer_weights"): more.append("learned mix of layers" + ("" if c.get("layer_init") == "uniform" else " (stuck on the last)"))
        if not c.get("no_augment") and r != "r1-crctc" and r != "r1-lpft-crctc": more.append("time masking, LayerDrop")
        s, share = c.get("replay_set") or "fr", c.get("replay_fr", 0)  # the first code replayed French only
        if c.get("no_native"): more.append("human labels only" + (", 2.6 h" if s == "l2a" else ", 7.4 h"))
        elif share:
            more.append({"fr": f"{100 * share:.0f}\\,\\% French", "ml": f"{100 * share:.0f}\\,\\% seven languages", "l2a": f"{100 * share:.0f}\\,\\% learners, human labels", "synth": "first version of the contradictions"}.get(s) or
                        {"neutral": "neutral splices", "synth": "French-typical", "wide": "any-sound 7\\,\\%", "wide25": "any-sound 25\\,\\%"}[s.split("-")[0]] + (", nine tenths" if share == 0.9 else ""))
        return "".join(bits)[:1].upper() + "".join(bits)[1:] + (": " + ", ".join(more) if more else "")

    SERIES = [("First code, bfloat16, 7.3 h", lambda r: r in START), ("Earlier series, bfloat16, 7.3 h", lambda r: r.startswith("r1-") and r != "r1-full-fp32"), ("Earlier series, 32-bit, 7.3 h", lambda r: r.startswith(("f1-", "c1-", "d1-lpft")) or r == "r1-full-fp32"),
              ("Earlier series, 32-bit, with human labels of learners", lambda r: r.startswith(("r5-", "r11-", "r12-"))), ("Main experiment, 32-bit, filtered data, 10.9 h", lambda r: r.startswith("k-") and "cl11" in r), ("Fewer or more hours, 32-bit, filtered data", lambda r: r.startswith("k-") and "cl11" not in r),
              ("Dose and encoder, 32-bit, filtered data, 10.9 h", lambda r: r.startswith("l-"))]
    SIZE = {"cl1": "1.5 h", "cl3": "2.8 h", "cl5": "5.5 h", "cl21": "19.6 h"}
    rows, seconds, count = [], 0, 0
    for title, member in SERIES:
        runs = [r for r in L if member(r) and [x for x in L[r]["log"] if "val_per" in x]]
        if not runs:
            continue
        rows.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        for r in runs:
            c, v = L[r]["config"], [x["val_per"] for x in L[r]["log"] if "val_per" in x]; stop = any("stopped" in x for x in L[r]["log"])
            done = v[-1] <= 1.05 * min(v); seconds += L[r]["seconds"]; count += 1
            label = describe(r, c) + next((f", {h}" for k, h in SIZE.items() if f"-{k}-" in r), "")
            length = f"{num(c['steps'])} steps" if c.get("steps") else f"{c.get('epochs')} epochs"
            state = "stopped" if stop else "collapsed" if v[-1] > 1.5 * min(v) else "degraded" if not done else "stable"
            if min(v) > 0.99:
                state = "did not learn"
            if c.get("no_native"):
                state = "other labels"
            if r == "d1-lpft-synth-s2":
                state = "ended early"
            start = "--" if v[0] > 1 else pct(v[0])
            rows.append(f"{label} & {c.get('seed', 0)} & {c['lr']:.0e}".replace("e-0", "e-") + f" & {length} & {start} & {pct(min(v))} & {pct(v[-1])} & {state} \\\\")
    table("app-runs", "p{7.4cm}ccrrrrl", "Recipe & Seed & Rate & Length & First & Best & Last & End", [r.replace("{7}", "{8}") for r in rows], "training_logs.json: config and validation PER of every run", long=True)
    put("runs.later", str(sum(r.startswith(("a-", "h-", "p-")) for r in L)), "training_logs.json, runs of later experiments (METHODOLOGY.md §4.27, §4.28, §4.32)")
    put("runs.count", str(count), "training_logs.json, runs of the table"); put("runs.hours", f"{seconds / 3600:.0f}", "training_logs.json, sum of the seconds of every epoch")
    for k, r in (("main", "k-neutral-cl11-s0"),):
        put(f"runs.{k}.minutes", f"{L[r]['seconds'] / 60:.0f}", f"training_logs.json, {r}, seconds of its epochs", "1")
    return flags
