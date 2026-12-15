# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Copied from paper/make_tables.py (the fine-tuning and second-opinion study) and run by paper_main/make_tables.py, which
writes values.tex and NUMBERS.md from VALUES; reads paper_main/results/p1. Original description follows.

Every number of the paper, from the JSON files in paper/results (written by score_cached.sh) or, where no JSON holds
it, from a line of RESULTS.md or METHODOLOGY.md that must still contain the quoted text.

Writes generated/values.tex (\\val{key}), the tables generated/tab-*.tex, and NUMBERS.md (value, where it is used,
source, seeds). Run it, then compile; a value that is not available yet prints through \\pending. Lines starting with
« !! » name a sentence of the paper that the new numbers no longer support.

Usage: python make_tables.py <paper folder>
"""
import json
import math
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import appendix_tables
import second_tables

paper = Path(sys.argv[1]); repo = paper.parents[1]
R, G = paper / "results" / "p1", paper / "generated"
G.mkdir(exist_ok=True)
VALUES = {}  # key -> (text, source, seeds)


def load(name):
    return json.loads((R / name).read_text(encoding="utf8"))


def put(key, text, source, seeds=""):
    assert key not in VALUES, key
    VALUES[key] = (text, source, seeds)


def quoted(key, text, file, snippet, seeds=""):
    """A number that only the written record holds: `snippet` must be on a line of it."""
    for n, line in enumerate((repo / file).read_text(encoding="utf8").splitlines(), 1):
        if snippet in line:
            return put(key, text, f"{file}, line {n}: « {snippet} »", seeds)
    raise SystemExit(f"{file} no longer says: {snippet}")


def fixed(x, digits):
    """Rounded half away from zero on the decimal the JSON holds (a float ends in 4999… where the file says 5)."""
    return str(Decimal(str(round(x, 6))).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP))


def auc(x):
    return fixed(x, 3)


def signed(x, scale=1, digits=3):
    return ("$+$" if x >= 0 else "$-$") + fixed(abs(scale * x), digits)


def iv(v):
    return f"{signed(v[0])} [{signed(v[1])}, {signed(v[2])}]"


def points(v):
    return f"{signed(v[0], 100, 1)} [{signed(v[1], 100, 1)}, {signed(v[2], 100, 1)}]"


def pct(x):
    return fixed(100 * x, 1)


# ---- The two test corpora, clean data, merged notation (core_eval.py) -------------------------------------------------
core = load("core.json"); A, C = core["arms"], core["comparisons"]
ARM = {"base": "base", "neutral": "neutral 10.87 h", "synth": "synth 10.87 h", "wide": "wide 10.87 h", "asr": "ASR encoder, wide 25 %",
       "koel": "KoelLabs", "koelbase": "KoelLabs + base"}
M = {"rel": "AUC reliable", "con": "AUC contrasts", "l2a": "AUC L2-ARCTIC", "taught": "AUC taught phones", "other": "AUC other phones",
     "caught": "errors caught", "flagged": "learners' right units flagged", "natives": "natives' units flagged",
     "caught5": "errors caught at 5 % of learners' right units"}
SEEDS = {a: len(A[n]["runs"]) for a, n in ARM.items()}
for a, n in ARM.items():
    put(f"{a}.seeds", str(SEEDS[a]), f"core.json, arms / {n} / runs", str(SEEDS[a]))
    for m, name in M.items():
        v = A[n][name]
        if not math.isnan(v[0]):
            put(f"{a}.{m}", (auc if name.startswith("AUC") else pct)(v[0]), f"core.json, arms / {n} / {name}", f"{SEEDS[a]}")
WORD = {1: "one", 2: "two", 3: "three"}
put("neutral-base.rel.hi", auc(C[f"{ARM['neutral']} - base"][M["rel"]][2]), "core.json, comparisons / neutral 10.87 h - base / AUC reliable, upper bound", f"{SEEDS['neutral']} vs 1")
trained = {SEEDS[a] for a in ("neutral", "synth", "wide")}
put("spliced.seeds", WORD[trained.pop()] if len(trained) == 1 else r"\pending{unequal seeds}", "core.json, runs of the neutral, synth and wide arms at 10.87 h")
put("asr.seeds.word", WORD[SEEDS["asr"]], f"core.json, arms / {ARM['asr']} / runs")
PAIRS = [("neutral", "base"), ("synth", "neutral"), ("wide", "neutral"), ("wide", "synth"), ("synth", "base"), ("wide", "base"), ("asr", "base"),
         ("koelbase", "base"), ("koel", "base")]
D = {}
for a, b in PAIRS:
    c = f"{ARM[a]} - {ARM[b]}"
    for m, name in M.items():
        v = C[c][name]
        if not math.isnan(v[0]):
            D[a, b, m] = v
            put(f"{a}-{b}.{m}", (iv if name.startswith("AUC") else points)(v), f"core.json, comparisons / {c} / {name}", f"{SEEDS[a]} vs {SEEDS[b]}")
for a, full in (("app-base", "base, 4-bit - base"), ("app-synth", "synth 10.87 h seed 0, 4-bit - synth 10.87 h seed 0, fp32")):
    for m in ("rel", "l2a"):
        put(f"{a}.{m}", iv(C[full][M[m]]), f"core.json, comparisons / {full} / {M[m]}", "1")
logs = {k: v["log"] for k, v in load("training_logs.json").items()}


def best(run):
    return next(x["best_val_per"] for x in logs[run] if "best_val_per" in x)


PER = {a: [best(r) for r in A[ARM[a]]["runs"]] for a in ("neutral", "synth", "wide", "asr")}
PER["base"] = [next(x["val_per"] for x in logs["k-head-cl11-s0"] if x.get("epoch") == 0)]
for a, v in PER.items():
    src = "training_logs.json, " + ("k-head-cl11-s0, epoch 0 (the base model) / val_per" if a == "base" else ", ".join(A[ARM[a]]["runs"]) + " / best_val_per")
    put(f"{a}.per", pct(sum(v) / len(v)), src + (", mean" if len(v) > 1 else ""), str(len(v)))

# ---- Development corpus (dev_eval.py) ---------------------------------------------------------------------------------
dev, dssl, dwide = load("dev.json"), load("dev-vs-l-ssl-s0.json"), load("dev-vs-k-wide-cl11-s0.json")
for k, r in (("base", "base"), ("neutral", "k-neutral-cl11-s0"), ("synth", "k-synth-cl11-s0"), ("wide", "k-wide-cl11-s0"), ("half", "l-wide25-half-s0"), ("most", "l-wide25-most-s0"),
             ("ssl", "l-ssl-s0"), ("asr0", "l-asr-s0"), ("asr1", "l-asr-s1"), ("asr2", "l-asr-s2")):
    put(f"dev.{k}", auc(dev[r]["AUC"]), f"dev.json, {r} / AUC", "1")
    if r != "base":
        put(f"dev.{k}-base", iv(dev[r]["minus base"]), f"dev.json, {r} / minus base", "1")
put("dev.asr-ssl", iv(dssl["l-asr-s0"]["minus l-ssl-s0"]), "dev-vs-l-ssl-s0.json, l-asr-s0 / minus l-ssl-s0", "1 vs 1")
for k in ("half", "most"):
    put(f"dev.{k}-wide", iv(dwide[f"l-wide25-{k}-s0"]["minus k-wide-cl11-s0"]), f"dev-vs-k-wide-cl11-s0.json, l-wide25-{k}-s0 / minus k-wide-cl11-s0", "1 vs 1")
for k, r in (("ssl", "l-ssl-s0"), ("half", "l-wide25-half-s0"), ("most", "l-wide25-most-s0")):
    put(f"dev.{k}.per", pct(best(r)), f"training_logs.json, {r} / best_val_per", "1")

# ---- Sizes --------------------------------------------------------------------------------------------------------------
cc, tc = load("corpus_counts.json"), load("test_counts.json")


def num(n):
    return f"{n:,}".replace(",", r"\,") if n >= 10000 else str(n)


for s in ("cl1", "cl3", "cl5", "cl11"):
    put(f"{s}.speakers", str(cc[s]["speakers"]), f"corpus_counts.json, {s} / speakers")
for key, s, name in (("cl11.utterances", "cl11", "utterances"), ("cl11.phones", "cl11", "phones"), ("val.utterances", "cl11", "validation utterances"),
                     ("val.speakers", "cl11", "validation speakers"), ("cal.utterances", "calibration", "utterances"), ("cal.speakers", "calibration", "speakers"),
                     ("cal.phones", "calibration", "phones")):
    put(key, num(cc[s][name]), f"corpus_counts.json, {s} / {name}")
for k in ("synth", "wide", "wide25"):
    put(f"dose.{k}", pct(cc[f"{k}-cl11 labels changed"]["share"]), f"corpus_counts.json, {k}-cl11 labels changed / share")
leak = cc["paragraph in OpenSLR 83 southern"]["asr"]
assert leak["speakers with paragraph"] == leak["speakers"], "not every training speaker reads the paragraph"
for key, name in (("leak.train", "with paragraph"), ("leak.of", "utterances"), ("leak.speakers", "speakers with paragraph")):
    put(key, num(leak[name]), f"corpus_counts.json, paragraph in OpenSLR 83 southern / asr / {name}")
shared = cc["earlier validation utterances whose sentence is also trained on"]
put("leak.val", str(shared[0]), "corpus_counts.json, earlier validation utterances whose sentence is also trained on, first")
put("leak.valof", str(shared[1]), "corpus_counts.json, same, second")
for k, name in (("french", "french learners"), ("england", "england natives"), ("units", "units"), ("reliable", "reliable units"), ("contrasts", "contrast units"),
                ("positions", "learner positions, reliable"), ("errors", "learner errors, reliable"), ("contrast.errors", "learner errors, contrasts"),
                ("taught.errors", "learner errors, taught phones"), ("other.errors", "learner errors, other phones")):
    put(f"archive.{k}", num(tc["archive"][name]), f"test_counts.json, archive / {name}")
for k in ("positions", "errors", "speakers", "prompts"):
    put(f"l2arctic.{k}", num(tc["l2arctic"][k]), f"test_counts.json, l2arctic / {k}")

# ---- Earlier recipes on L2-ARCTIC (their training set held the Archive's paragraph: no Archive number is used), rescored -----
X = load("extra.json"); L2, ARCHIVE, DEC = X["l2arctic"], X["archive"], X["decoded"]
per = {**load("asr-per_eval-night.json"), **load("asr-per_eval-morning.json")}
RECIPES = [("f1-head", "Output layer only"), ("f1-lpft", "Output layer, then all (LP-FT)"), ("f1-full-8ep", "All layers from the start"),
           ("f1-lpft-llrd", "LP-FT, layer-wise rate decay"), ("f1-lpft-llrd-fr20", r"\quad with 20\,\% French replay"),
           ("f1-lpft-llrd-ml20", r"\quad with 20\,\% seven-language replay"),
           ("wise-f1-lpft-0.25", r"0.25 LP-FT + 0.75 base weights"), ("wise-f1-lpft-0.5", "0.5 LP-FT + 0.5 base weights"),
           ("wise-f1-lpft-0.75", "0.75 LP-FT + 0.25 base weights")]
put("night.base.per", pct(per["base"]["per"]), "asr-per_eval-night.json, base / per", "1")
rows = [rf"Unadapted & 1 & {VALUES['night.base.per'][0]} & \\"]
for r, label in RECIPES:
    d, n = L2[r]["minus base"], len(L2[r]["runs"]); x = [per[k]["per"] for k in L2[r]["runs"] if k in per]
    assert d[2] < 0, f"{r}: the interval reaches zero, reword the text"
    put(f"recipe.{r}.per", pct(sum(x) / len(x)), f"asr-per_eval-night.json, asr-per_eval-morning.json, {r} / per, mean of the runs there", str(len(x)))
    put(f"recipe.{r}", iv(d), f"extra.json, l2arctic / {r} / minus base", str(n))
    rows.append(rf"{label} & {n} & {pct(sum(x) / len(x))} & {iv(d)} \\")
(G / "tab-recipes.tex").write_text("\\begin{tabular}{@{}lcrl@{}}\n\\toprule\nRecipe & Runs & PER & Change in AUC \\\\\n\\midrule\n" + "\n".join(rows)
                                   + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf8")
morning = load("asr-per_eval-morning.json")
for k, r in (("native", "f1-lpft"), ("human", "r5-lpft-l2a")):
    v = [morning[f"{r}{s}"]["per"] for s in ("", "-s1", "-s2")]
    put(f"held.{k}.per", f"{pct(min(v))}--{pct(max(v))}" if pct(min(v)) != pct(max(v)) else pct(v[0]), f"asr-per_eval-morning.json, {r}, -s1, -s2 / per", "3")

# ---- Public recognizers -------------------------------------------------------------------------------------------------
EXT = [("base", "Base"), ("koel", "KoelLabs"), ("gbphone", "GBPhone"), ("zipa", "ZIPA-large"), ("xeus", "PhoneticXEUS"), ("powsm", "POWSM-CTC")]
rows = []
for k, label in EXT:
    cells = [pct(DEC[k][c]["value"][0]) for c in ("England PER", "learner PER", "expected phone")]
    for m in ("reliable", "contrasts"):
        cells.append(auc(ARCHIVE[k][m]["AUC"][0]) if k == "base" else iv(ARCHIVE[k][m]["minus base"]))
        put(f"ext.{k}.{m}", cells[-1], f"extra.json, archive / {k} / {m}", "1")
    cells.append("trained on it" if k == "koel" else auc(L2[k]["AUC"][0]) if k == "base" else iv(L2[k]["minus base"]))
    put(f"ext.{k}.l2a", cells[-1], "METHODOLOGY.md, Deviations, « KoelLabs xlsr-english-01 is excluded from L2-ARCTIC »" if k == "koel" else f"extra.json, l2arctic / {k}", "1")
    rows.append(f"{label} & " + " & ".join(cells) + r" \\" + ("\n\\midrule" if k == "base" else ""))
(G / "tab-external.tex").write_text(
    "\\begin{tabular}{@{}lrrrlll@{}}\n\\toprule\n & \\multicolumn{2}{c}{PER (\\%)} & Expected & \\multicolumn{3}{c}{Phone-stratified AUC: base, then change from it} \\\\\n"
    "\\cmidrule(lr){2-3}\\cmidrule(l){5-7}\nRecognizer & natives & learners & phone (\\%) & Archive & Archive contrasts & L2-ARCTIC \\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf8")
only = load("saa-posterior-merged.json"); lo, _, hi = only["reliable"]["koel"]["lpr_phone_stratified_diff"]
put("koel.learners", iv([only["reliable"]["koel"]["lpr_phone_stratified"] - only["reliable"]["base"]["lpr_phone_stratified"], lo, hi]), "saa-posterior-merged.json, reliable / koel minus base (learners resampled only)", "1")
quoted("human.few.hours", "2.6", "RESULTS.md", "alone (2.59 h;")
quoted("human.many.hours", "7.4", "RESULTS.md", "18 learners (7.42 h in all)")
quoted("human.so762.share", "3.6", "RESULTS.md", "only 3.6 % of its 94 445 phones differ")
quoted("human.l2arctic.share", "15", "RESULTS.md", "transcriptions: about 15 % of consonants")

# ---- Training precision, notation, and what the written record alone holds ------------------------------------------------
for k, r in (("fp32", "r1-full-fp32"), ("bf16", "r1-full-bf16-b100")):
    e = {x["epoch"]: x for x in logs[r] if "epoch" in x}
    for n in sorted(e):
        put(f"{k}.{n}", pct(e[n]["val_per"]), f"training_logs.json, {r}, epoch {n} / val_per", "1")
quoted("hours", "10.9", "METHODOLOGY.md", "1.5, 2.8, 5.5 and 10.9 h")
quoted("notation.base.old", "34.4", "RESULTS.md", "| base | 34.4 % [27, 42]", "1")
quoted("notation.fusion.old", "24.0", "RESULTS.md", "(round 8's best AUC) | **24.0 %**", "1")
quoted("notation.base.new", "44.6", "RESULTS.md", "With the spellings merged the base catches 44.6 %", "1")
quoted("notation.fusion.new", "49.9", "RESULTS.md", "KoelLabs fusion 49.9 %", "1")
quoted("variant.rules", "0.4", "RESULTS.md", "changes 0.4 % of them")
quoted("variant.heard", "2.2", "RESULTS.md", "and 2.2 % with any sound it hears clearly")
put("frame.fusion", iv(ARCHIVE["kb-fused"]["reliable"]["minus base"]), "extra.json, archive / kb-fused / reliable / minus base", "1")
learned = load("learned.json")["models"]["base"]


def gain(x):
    lo, _, hi = x["vector"]["phone_stratified_diff"]
    return [x["vector"]["phone_stratified"] - x["lpr"]["phone_stratified"], lo, hi]


put("learned.l2a", iv(gain(learned["l2a_held_out"])), "learned.json, base / l2a_held_out, vector minus lpr", "1")
put("learned.disjoint", iv(gain(learned["prompt_disjoint"]["l2a_held_out"])), "learned.json, base / prompt_disjoint / l2a_held_out, vector minus lpr", "1")
put("learned.con", iv(gain(learned["saa_contrast"])), "learned.json, base / saa_contrast, vector minus lpr", "1")
ret = load("saa-retrieval.json"); pools = ret["l2a_held_out"]
put("retrieval.l2a", auc(pools[ret["primary"]]["phone_stratified"]), f"saa-retrieval.json, l2a_held_out / {ret['primary']}", "1")
put("retrieval.l2a.human", auc(pools["layer 15, centred | l2arctic (human), as the paper | margin"]["phone_stratified"]), "saa-retrieval.json, l2a_held_out / l2arctic (human) pool, margin", "1")
put("retrieval.base", auc(X["held_out"]["recognizers"]["base"]["AUC"][0]), "extra.json, held_out / base / AUC", "1")
put("retrieval.con.auc", auc(ret["saa"]["contrast"][ret["primary"]]["phone_stratified"]), "saa-retrieval.json, saa / contrast / primary", "1")
quoted("retrieval.con", "$-$0.073 [$-$0.131, $-$0.021]", "RESULTS.md", "**-0.073 [-0.131, -0.021]** (contrasts)", "1")
tts = load("saa-tts_counterfactual.json"); judge = "best other consonant"
put("tts.l2a", auc(tts["l2a_held_out"]["table"][judge]["phone_stratified"]), f"saa-tts_counterfactual.json, l2a_held_out / {judge}", "1")
put("tts.con", auc(tts["saa"]["French contrasts"]["table"][judge]["phone_stratified"]), f"saa-tts_counterfactual.json, French contrasts / {judge}", "1")
mix = max((k for k in L2 if k.startswith("mixgop")), key=lambda k: L2[k]["AUC"][0])
put("mixgop.best", iv(L2[mix]["minus base"]), f"extra.json, l2arctic / {mix} / minus base, the best of six layers", "1")
vot = load("saa-vot.json")["scores"]["vot_ms"]; lo, hi = vot["ci_2.5_97.5"]
quoted("vot.initial", "61", "RESULTS.md", "(aspirated, n = 461) measure 61 ms"); quoted("vot.after", "26", "RESULTS.md", "(unaspirated, n = 44) 26 ms, AUC 0.915"); quoted("vot.valid", "0.915", "RESULTS.md", "(unaspirated, n = 44) 26 ms, AUC 0.915")
put("vot.natives", f"{vot['median']['england, all']:.0f}", "saa-vot.json, vot_ms / median / england, all"); put("vot.learners", f"{vot['median']['french, all']:.0f}", "saa-vot.json, vot_ms / median / french, all")
put("vot", f"{auc(vot['auc_within_groups'])} [{auc(lo)}, {auc(hi)}]", "saa-vot.json, vot_ms / auc_within_groups, ci")

# ---- Main table ----------------------------------------------------------------------------------------------------------
LABEL = {"base": "Base, unadapted", "neutral": "Native speech, neutral splices", "synth": "Native speech, French-typical",
         "wide": "Native speech, any-sound", "asr": "ASR encoder, any-sound 25\\,\\%", "koel": "KoelLabs", "koelbase": "KoelLabs + base, mean score"}
rows = []
for a, label in LABEL.items():
    v = A[ARM[a]]
    cells = [label, str(SEEDS[a]), VALUES[f"{a}.per"][0] if a in PER else "--"]
    for m in ("rel", "con", "l2a", "caught", "flagged", "natives", "caught5"):
        cells.append(VALUES[f"{a}.{m}"][0] if f"{a}.{m}" in VALUES else "--")
    rows.append(" & ".join(cells) + r" \\")
    if a in ("base", "wide", "asr"):
        rows.append(r"\midrule")
(G / "tab-main.tex").write_text(
    "\\begin{tabular}{@{}lcrcccrrrr@{}}\n\\toprule\n & & Native & \\multicolumn{3}{c}{Phone-stratified AUC} & \\multicolumn{3}{c}{Flagged, limits set on natives (\\%)} & Errors at 5\\,\\% \\\\\n"
    "\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\nRecognizer & Seeds & PER (\\%) & Archive & contrasts & L2-ARCTIC & errors & right units & natives & right units \\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf8")

# ---- Predictions ---------------------------------------------------------------------------------------------------------


def above(v):
    return v[1] > 0


def below(v):
    return v[2] < 0


P = [("Adaptation with dictionary labels lowers detection", [("Archive contrasts", ("neutral", "base", "con"), below), ("L2-ARCTIC", ("neutral", "base", "l2a"), below)]),
     ("French-typical contradictions detect better than neutral splices",
      [("Archive", ("synth", "neutral", "rel"), above), ("Archive contrasts", ("synth", "neutral", "con"), above), ("L2-ARCTIC", ("synth", "neutral", "l2a"), above)]),
     ("Any-sound contradictions detect better than neutral splices", [("Archive", ("wide", "neutral", "rel"), above), ("L2-ARCTIC", ("wide", "neutral", "l2a"), above)]),
     ("Any-sound beat French-typical for learners of other first languages", [("L2-ARCTIC", ("wide", "synth", "l2a"), above)])]
NOT = r"\textbf{not held}"
rows, outcomes = [], []
for text, tests in P:
    for i, (corpus, key, ok) in enumerate(tests):
        outcomes.append(ok(D[key]))
        rows.append(f"{'' if i else text} & {corpus} & {iv(D[key])} & {'held' if outcomes[-1] else NOT} \\\\")
if outcomes != [False, True, True, True, True, False, True, False]:
    print("!! a prediction's outcome changed; reread the abstract, results, discussion and conclusion:", outcomes)
for a, b, m, ok in (("synth", "base", "l2a", below), ("wide", "base", "l2a", below), ("asr", "base", "l2a", below), ("asr", "base", "con", below),
                    ("neutral", "base", "caught5", below), ("neutral", "base", "flagged", above), ("synth", "base", "flagged", above), ("synth", "base", "caught", above),
                    ("synth", "neutral", "taught", above), ("koelbase", "base", "rel", above)):
    if not ok(D[a, b, m]):
        print("!! the text says this interval excludes zero:", a, b, m, D[a, b, m])
for a, b, m in (("neutral", "base", "rel"), ("neutral", "base", "con"), ("neutral", "base", "caught"), ("synth", "base", "rel"), ("synth", "base", "con"), ("synth", "neutral", "caught5"),
                ("synth", "base", "caught5"), ("synth", "neutral", "other"), ("wide", "base", "rel"), ("wide", "base", "con"), ("koelbase", "base", "con"), ("asr", "base", "rel")):
    if above(D[a, b, m]) or below(D[a, b, m]):
        print("!! the text says this interval includes zero:", a, b, m, D[a, b, m])


def V(k):
    return VALUES[k][0]


flags = appendix_tables.build(put, load, G, {"auc": auc, "iv": iv, "pct": pct, "signed": signed, "points": points, "num": num}, SEEDS)
SECOND = second_tables.build(put, load, G, {"auc": auc, "iv": iv, "pct": pct, "points": points, "num": num})

# ---- Same audio, other labels: TIMIT with dictionary labels against its hand labels (METHODOLOGY.md §4.57; timit_labels_eval.sh) ----
# Keys follow second_tables.py: so.<test>.<a>-<b>, with timitdict and timithand for the two runs; the base's and the public TIMIT
# recognizer's numbers are second_opinion.json's own (asserted), so only the keys naming a new run are written.
TL = load("timit-labels.json"); TLA = {"base": "base", "timit": "timit", "dictionary": "timitdict", "hand": "timithand"}
TLA |= {f"base + {a}": f"b+{k}" for a, k in list(TLA.items()) if a != "base"}
TLT = {"972 learners": ("new", "others, reliable"), "L2-ARCTIC (24)": ("l2", "L2-ARCTIC, all")}
TLS = {"paper's score": ("", "with blank"), "without blank": (".noblank", "without blank"), "ranks averaged": (".rank", "ranks averaged")}
for tn, (t, son) in TLT.items():
    for sn, (s, sos) in TLS.items():
        for kind in ("AUC", "minus"):
            for name, v in TL[kind][tn][sn].items():
                key = f"so.{t}." + (TLA[name] if kind == "AUC" else "-".join(TLA[x] for x in name.split(" - "))) + s
                if "timitdict" in key or "timithand" in key:
                    put(key, auc(v[0]) if kind == "AUC" else iv(v), f"timit-labels.json, {kind} / {tn} / {sn} / {name}", "1")
                else:
                    w = SECOND[kind][son][sos][name]
                    assert max(abs(a - b) for a, b in zip(v, w)) < 1e-6, ("timit-labels.json and second_opinion.json disagree", tn, sn, name)
for a in ("dictionary", "hand"):
    for k, x in TL["written"][a].items():
        put(f"so.new.{k}.{TLA[a]}", pct(x["value"][0]), f"timit-labels.json, written / {a} / {k} / value", "1")
        put(f"so.new.{k}.{TLA[a]}-base", points(x["minus base"]), f"timit-labels.json, written / {a} / {k} / minus base", "1")
        if a != "hand":
            put(f"so.new.{k}.{TLA[a]}-timithand", points(x["minus hand"]), f"timit-labels.json, written / {a} / {k} / minus hand", "1")
if not all(TL["predictions"].values()):
    print("!! a prediction of §4.57 no longer holds; reread the abstract, Section 5.1, the discussion and the conclusion:", TL["predictions"])
tm = lambda t, name, s="paper's score": TL["minus"][t][s][name]
for t in TLT:
    for s in TLS:
        if not above(tm(t, "base + hand - base + dictionary", s)):
            print("!! the text says (base + hand) - (base + dictionary) is above zero:", t, s)
        if above(tm(t, "base + dictionary - base", s)):
            print("!! the text says the dictionary-label run brings no established gain as a partner:", t, s)
    if above(tm(t, "base + timit - base + hand")) or below(tm(t, "base + timit - base + hand")):
        print("!! the text says the hand-label run and the public TIMIT recognizer are not distinguishable as partners:", t)
if not above(tm("972 learners", "base + hand - base")):
    print("!! the text says the hand-label run gains as a partner on the new learners")
for t, tn in (("new", "972 learners"), ("l2", "L2-ARCTIC (24)")):  # the hand-label run's gain as a share of the public recognizer's (points)
    put(f"tl.share.{t}", str(round(100 * tm(tn, "base + hand - base")[0] / tm(tn, "base + timit - base")[0])),
        f"timit-labels.json, minus / {tn} / paper's score / base + hand - base over base + timit - base, point estimates", "1")
v = tm("L2-ARCTIC (24)", "base + timit - base + hand", "without blank")  # its lower end rounds to +0.000 at three decimals
put("so.l2.b+timit-b+timithand.noblank.fine", f"{signed(v[0], digits=4)} [{signed(v[1], digits=4)}, {signed(v[2], digits=4)}]",
    "timit-labels.json, minus / L2-ARCTIC (24) / without blank / base + timit - base + hand, four decimals", "1")
if not (0 < v[1] < 0.001):
    print("!! the text says the public recognizer stays ahead of the hand-label run on L2-ARCTIC without the blank, interval just above zero:", v)
# Exploratory, after the results (timit_labels_more.py): the r-coloured vowels left out, and the weight of each run as a partner.
RC = TL["r-coloured vowels left out, 972 learners (exploratory)"]
for name, key in (("base + hand - base + dictionary", "b+timithand-b+timitdict"), ("base + dictionary - base", "b+timitdict-base"), ("base + hand - base", "b+timithand-base"),
                  ("dictionary - base", "timitdict-base"), ("hand - base", "timithand-base")):
    put(f"rc.new.{key}", iv(RC["minus"][name]), f"timit-labels.json, r-coloured vowels left out, 972 learners (exploratory) / minus / {name}", "1")
put("rc.units", str(RC["units left out of the paragraph"]), "timit-labels.json, r-coloured vowels left out / units left out of the paragraph")
put("rc.errors", num(RC["errors, all learners"][1] - RC["errors, all learners"][0]), "timit-labels.json, r-coloured vowels left out / errors, all learners, total minus kept")
put("rc.words", ", ".join(rf"\emph{{{w}}}" for w in RC["words"]), "timit-labels.json, r-coloured vowels left out / words")
if RC["units left out of the paragraph"] != 1:
    print("!! the text says a single reliable unit is left out with the r-coloured vowels:", RC["units left out of the paragraph"])
if not above(RC["minus"]["base + hand - base + dictionary"]):
    print("!! the text says (base + hand) - (base + dictionary) stays above zero with the r-coloured vowels left out")
TW = TL["weights (exploratory)"]
for t, test in (("new", "new learners"), ("l2", "L2-ARCTIC")):
    for k, short in (("dictionary", "timitdict"), ("hand", "timithand")):
        x = TW[test][k]
        put(f"wt.{t}.{short}.best", iv(x["at the best lambda"]), f"timit-labels.json, weights (exploratory) / {test} / {k} / at the best lambda", "1")
        put(f"wt.{t}.{short}.lam", fixed(x["best lambda"], 2), f"timit-labels.json, weights (exploratory) / {test} / {k} / best lambda", "1")
        put(f"wt.{t}.{short}.timit", iv(x["TIMIT at its best lambda minus this run at its best"]), f"timit-labels.json, weights (exploratory) / {test} / {k} / TIMIT at its best lambda minus this run at its best", "1")
    put(f"wt.{t}.timithand.timitdict", iv(TW[test]["hand at its best minus dictionary at its best"]), f"timit-labels.json, weights (exploratory) / {test} / hand at its best minus dictionary at its best", "1")
# A second seed of the two recipes (METHODOLOGY.md §4.59; timit_labels_gpu.sh 1): keys so1.<test>.<a>-<b>, as above.
if "seed 1" in TL:
    T1 = TL["seed 1"]
    for tn, (t, _) in TLT.items():
        for sn, (s, _) in TLS.items():
            for name, v in T1["minus"][tn][sn].items():
                key = f"so1.{t}." + "-".join(TLA[x] for x in name.split(" - ")) + s
                if "timitdict" in key or "timithand" in key:
                    put(key, iv(v), f"timit-labels.json, seed 1 / minus / {tn} / {sn} / {name}", "1")
    for a in ("dictionary", "hand"):
        put(f"so1.new.expected.{TLA[a]}", pct(T1["written"][a]["expected"]["value"][0]), f"timit-labels.json, seed 1 / written / {a} / expected / value", "1")
    put("so1.new.expected.timitdict-timithand", points(T1["written"]["dictionary"]["expected"]["minus hand"]), "timit-labels.json, seed 1 / written / dictionary / expected / minus hand", "1")
    P1 = list(T1["predictions (METHODOLOGY.md §4.59)"].values())
    put("so1.held", {(True, True): "Both predictions held", (True, False): "The first prediction held and the second did not",
                     (False, True): "The first prediction did not hold; the second did", (False, False): "Neither prediction held"}[tuple(P1)],
        "timit-labels.json, seed 1 / predictions (METHODOLOGY.md §4.59)", "1")
    m1 = T1["minus"]["972 learners"]
    if above(m1["paper's score"]["base + hand - base"]) or not below(m1["paper's score"]["base + dictionary - base"]) or above(m1["without blank"]["base + hand - base + dictionary"]):
        print("!! the text on seed 1 (hand partner's gain not established, dictionary partner loses, no-blank interval reaches below zero) no longer holds")
    if not P1[0]:
        print("!! §4.59 prediction 1 failed: withdraw the sentence that the labels decide whether the partner helps (abstract, Section 5.1, discussion, conclusion)")
for key, text, snippet in (("tl.utterances", "3691", "not redistributed), 3 691 utterances, 462"), ("tl.speakers", "462", "not redistributed), 3 691 utterances, 462"),
                           ("tl.hours", "3.1", "speakers, 3.14 hours. Five utterances"), ("tl.val.utterances", "671", "Validation: 671 utterances, 0.57 hour, the 144"),
                           ("tl.val.hours", "0.6", "Validation: 671 utterances, 0.57 hour, the 144"), ("tl.val.speakers", "144", "Validation: 671 utterances, 0.57 hour, the 144"),
                           ("tl.differ", "4347", "4 347 of the 4 362 label sequences differ"), ("tl.sequences", "4362", "4 347 of the 4 362 label sequences differ")):
    quoted(key, text, "RESULTS.md", snippet)

# ---- What the recognizers do where the new learners err (figure_data.py, figure_data.sh) -------------------------------------
FD = load("figure_data.json"); ASCII = {"z": "z", "s": "s", "ð": "dh", "d": "d", "ɪ": "ih", "i": "iy", "θ": "th", "t": "t"}
FREC, half = {"base": "base", "fine-tuned": "neutral", "TIMIT": "timit"}, FD["half window, frames"]
for p in FD["pairs"]:
    c, h = p["expected"], p["heard"]; k = f"{ASCII[c]}-{ASCII[h]}"; post = FD["posteriors"][f"{c} {h}"]
    put(f"fig.n.{k}", num(p["errors"]), f"figure_data.json, pairs / {c} {h} / errors")
    for kind in ("errors", "correct"):
        for name, short in FREC.items():
            for r, row in enumerate(("expected", "heard")):
                put(f"fig.post.{k}.{kind}.{short}.{row}", fixed(post[kind][name][r][half], 2), f"figure_data.json, posteriors / {c} {h} / {kind} / {name}, row {row}, aligned frame", "1")
    at = lambda name, r: post["errors"][name][r][half]
    if not (at("fine-tuned", 0) > at("base", 0) and at("fine-tuned", 1) < at("base", 1)):
        print("!! the text says the fine-tuned recognizer gives the dictionary phone more posterior and the phone heard less at errors:", c, h)
    if not post["correct"]["fine-tuned"][0][half] > post["correct"]["base"][0][half]:
        print("!! the text says the fine-tuned recognizer is surer of the dictionary phone at correct productions:", c, h)
    pos = {name: FD["points"][f"{c} {h}"][name]["position of the errors, 0 = correct h, 1 = correct c"] for name in FREC}
    for name, short in FREC.items():
        put(f"fig.pos.{k}.{short}", fixed(pos[name][0], 2), f"figure_data.json, points / {c} {h} / {name} / position of the errors", "1")
if sum(FD["posteriors"][f"{p['expected']} {p['heard']}"]["errors"]["TIMIT"][1][half] > FD["posteriors"][f"{p['expected']} {p['heard']}"]["errors"]["base"][1][half] for p in FD["pairs"]) != 3:
    print("!! the caption says the TIMIT recognizer gives the phone heard more posterior than the base in three of the four pairs")
POS = lambda c, h, name: FD["points"][f"{c} {h}"][name]["position of the errors, 0 = correct h, 1 = correct c"]
if not (POS("ɪ", "i", "fine-tuned")[1] > POS("ɪ", "i", "base")[2] and POS("θ", "t", "fine-tuned")[1] > POS("θ", "t", "base")[2] and POS("ð", "d", "fine-tuned")[0] > POS("ð", "d", "base")[0]
        and POS("z", "s", "fine-tuned")[0] <= POS("z", "s", "base")[0] and POS("z", "s", "TIMIT")[2] < POS("z", "s", "base")[1] and POS("ð", "d", "TIMIT")[2] < POS("ð", "d", "base")[1]):
    print("!! the appendix no longer describes where fine-tuning and the TIMIT recognizer place the errors (figure_data.json, points)")
# The repair by contradictions as a share of the loss, on its interval (abstract, after review).
SOM = load("second_opinion.json")["minus"]
for t, test in (("new", "others, reliable"), ("l2", "L2-ARCTIC, all")):
    loss, rep = SOM[test]["with blank"]["neutral - base"], SOM[test]["with blank"]["synth - neutral"]
    put(f"loss.{t}", fixed(abs(loss[0]), 3), f"second_opinion.json, minus / {test} / with blank / neutral - base, point, absolute value", "3 vs 1")
    for end, v in (("lo", rep[1]), ("hi", rep[2])):
        put(f"repair.{t}.{end}", str(round(100 * v / abs(loss[0]))), f"second_opinion.json, minus / {test} / with blank / synth - neutral, interval end over the loss's point", "3 vs 3")
# The weight of the partner chosen in hindsight (weights.py, weights.sh; exploratory).
WT = load("weights.json")
put("tie.max", fixed(WT["ties"]["largest AUC difference, ties one half against ties by index"], 4), "weights.json, ties / largest AUC difference, ties one half against ties by index")
for t, test in (("new", "new learners"), ("l2", "L2-ARCTIC")):
    for short, name in (("gb", "British control"), ("us", "American control"), ("timit", "TIMIT")):
        x = WT[test][name]
        put(f"wt.{t}.{short}.best", iv(x["at the best lambda"]), f"weights.json, {test} / {name} / at the best lambda (minus lambda 0)", "1")
        put(f"wt.{t}.{short}.lam", fixed(x["best lambda"], 2), f"weights.json, {test} / {name} / best lambda", "1")
        if short != "timit":
            put(f"wt.{t}.{short}.timit", iv(x["TIMIT at its best lambda minus this partner at its best"]), f"weights.json, {test} / {name} / TIMIT at its best lambda minus this partner at its best", "1")
            if not (x["at the best lambda"][1] > 0 and x["TIMIT at its best lambda minus this partner at its best"][1] > 0):
                print("!! the text on the weight curves no longer holds:", test, name)
PC = FD["percentiles"]
for name, short in (("fine-tuned", "neutral"), ("American control", "us"), ("TIMIT", "timit")):
    x = PC[name]; seeds = "1"
    put(f"fig.rho.{short}", fixed(x["rank correlation over errors"], 2), f"figure_data.json, percentiles / {name} / rank correlation over errors", seeds)
    put(f"fig.only.{short}", pct(x["errors in the top fifth of the partner, not of the base"]), f"figure_data.json, percentiles / {name} / errors in the top fifth of the partner, not of the base", seeds)
    put(f"fig.baseonly.{short}", pct(x["errors in the top fifth of the base, not of the partner"]), f"figure_data.json, percentiles / {name} / errors in the top fifth of the base, not of the partner", seeds)
if not (PC["fine-tuned"]["rank correlation over errors"] > max(PC["TIMIT"]["rank correlation over errors"], PC["American control"]["rank correlation over errors"])
        and PC["American control"]["errors in the top fifth of the base, not of the partner"] > PC["American control"]["errors in the top fifth of the partner, not of the base"]):
    print("!! the text on where the partners differ (figure_data.json, percentiles) no longer holds")
quoted("share.linear", "13", "RESULTS.md", "| linear head, last layer | +0.005 [-0.014, +0.016] | 13 % |", "1")
quoted("share.mix", "37", "RESULTS.md", "| linear head, sum of layers | +0.014 [-0.003, +0.034] | 37 % |", "1")
quoted("share.tf", "82", "RESULTS.md", "+0.031 [+0.013, +0.056]** | **82 %** |", "1")
quoted("share.last", "92", "RESULTS.md", "`h3` keeps 92 % of the teacher's gain", "1")
quoted("weight.mix", "97", "RESULTS.md", "The learned sum puts 97 % of its weight on layer 17", "1")
quoted("index.rho", "$-$0.16", "RESULTS.md", "Rank correlation of the index with the AUC on L2-ARCTIC: **-0.161**")
quoted("exit.22", "$-$0.006 [$-$0.011, $-$0.001]", "RESULTS.md", "layer 22, 0.781 (-0.006", "1")
quoted("exit.20", "$-$0.031 [$-$0.048, $-$0.016]", "RESULTS.md", "layer 20, 0.756 (-0.031 [-0.048, -0.016])", "1")
SLOPES = X["one_seed"]["slopes"]
SF = load("saa-sf.json") if (R / "saa-sf.json").exists() else None


def outcome(text, corpus, v, ok):
    return f"{text} & {corpus} & " + (f"{iv(v)} & {'held' if ok(v) else NOT}" if v else r"\pending{} & \pending{}") + r" \\"


one = X["one_seed"]["differences"]; get = lambda p, m: one.get(p, {}).get(m)
rows += [outcome("More hours without contradictions do not raise detection (slope per doubling)", "Archive contrasts", SLOPES.get("neutral", {}).get("contrasts"), lambda v: not above(v)),
         outcome("", "L2-ARCTIC", SLOPES.get("neutral", {}).get("L2-ARCTIC"), lambda v: not above(v)),
         outcome("More hours with contradictions raise it (slope per doubling)", "Archive contrasts", SLOPES.get("synth", {}).get("contrasts"), above),
         outcome("", "L2-ARCTIC", SLOPES.get("synth", {}).get("L2-ARCTIC"), above),
         r"\midrule",
         outcome("Adaptation without any splice lowers detection", "L2-ARCTIC", get("plain - base", "L2-ARCTIC"), below),
         outcome(r"Neutral splices and no splice differ by less than 0.01 (point estimate)", "L2-ARCTIC", get("neutral - plain", "L2-ARCTIC"), lambda v: abs(v[0]) <= 0.01),
         outcome(r"The loss is there with only 0.5\,s of speech in view", "L2-ARCTIC", get("plain trained at 500 ms - base 500 ms", "L2-ARCTIC"), below),
         outcome("The loss is there with the segmentation-free score", "L2-ARCTIC", SF and SF["minus base"].get("k-neutral-cl11-s0", {}).get("GOP-SF-SD", {}).get("L2-ARCTIC"), below),
         outcome(r"\quad and it is smaller than with the ratio (change of the loss)", "L2-ARCTIC", SF and SF["change of the loss"].get("k-neutral-cl11-s0", {}).get("L2-ARCTIC"), above),
         outcome("Training all layers loses more than the output layer alone", "L2-ARCTIC", get("neutral - head", "L2-ARCTIC"), below),
         r"\midrule",
         rf"Detection rises with the share of contradictions: 25\,\% in half of the audio & development & {V('dev.half-wide')} & {NOT} \\",
         rf"\quad 25\,\% in nine tenths of the audio & development & {V('dev.most-wide')} & {NOT} \\",
         rf"An encoder trained for ASR beats the same encoder without that training & development & {V('dev.asr-ssl')} & held \\",
         rf"The recipe chosen on the development corpus beats the base & Archive & {V('asr-base.rel')} & {NOT} \\",
         rf" & L2-ARCTIC & {V('asr-base.l2a')} & {NOT} \\",
         r"\midrule",
         rf"Human labels of learners alone ({V('human.few.hours')}\,h) beat the base & Archive & {V('human.few.rel')} & {NOT} \\",
         rf"More human labels ({V('human.many.hours')}\,h) beat the base & Archive & {V('human.many.rel')} & {NOT} \\",
         rf"Retrieval from unannotated native speech beats the base & Archive contrasts & {V('retrieval.con')}$^\dagger$ & {NOT} \\",
         rf"A TTS model judges single consonants as well as the base & Archive contrasts & AUC {V('tts.con')}, base {V('base.con')} & {NOT} \\",
         rf"Averaging two recognizers frame by frame beats the base & Archive & {V('frame.fusion')} & {NOT} \\",
         rf"Measured voice onset time agrees with transcribed aspiration & Archive, 7 words & AUC {V('vot')} & {NOT} \\"]
put("pred.held", str(sum(r.rstrip(" \\").endswith("& held") for r in rows)), "generated/tab-predictions.tex, lines that held"); put("pred.missed", str(sum(NOT in r for r in rows)), "generated/tab-predictions.tex, lines that did not hold")
put("pred.done", str(sum(r.rstrip(" \\").endswith("& held") or NOT in r for r in rows)), "generated/tab-predictions.tex, lines with an outcome")
put("pred.wait", str(sum(r"\pending" in r for r in rows)), "generated/tab-predictions.tex, lines that await a run")
(G / "tab-predictions.tex").write_text("\\begin{tabular}{@{}p{7.9cm}lll@{}}\n\\toprule\nPrediction written before the runs & Corpus & Difference in AUC, or AUC & Outcome \\\\\n\\midrule\n"
                                       + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf8")

# ---- The synthetic set, secondary evidence (synthanglish.json, synth_eval.py, METHODOLOGY.md §4.61) ------------------------
if (R / "synthanglish.json").exists():
    SY = load("synthanglish.json"); SW, SWD, SYF, SFD = SY["written"], SY["written, differences"], SY["flagged"], SY["flagged, differences"]
    src = lambda *k: "synthanglish.json, " + " / ".join(k)
    put("sy.changes", str(SY["changes"]), src("changes")); put("sy.voices", str(SY["voices"]), src("voices"))
    TD, TH = "TIMIT audio, dictionary labels, seed {}", "TIMIT audio, hand labels, seed {}"
    for k, name, seeds in (("base", "base", ""), ("dict", "dictionary labels", "3"), ("timit", "TIMIT recognizer", ""),
                           ("td0", TD.format(0), "1"), ("td1", TD.format(1), "1"), ("th0", TH.format(0), "1"), ("th1", TH.format(1), "1")):
        put(f"sy.w.{k}", pct(SW[name]["dictionary phone"][0]), src("written", name, "dictionary phone"), seeds)
        put(f"sy.a.{k}", pct(SW[name]["asked phone"][0]), src("written", name, "asked phone"), seeds)
    for k, d, seeds in (("dict-base", "dictionary labels - base", "3"), ("timit-base", "TIMIT recognizer - base", ""),
                        ("td-th.s0", f"{TD.format(0)} - {TH.format(0)}", "1+1"), ("td-th.s1", f"{TD.format(1)} - {TH.format(1)}", "1+1")):
        put(f"sy.w.{k}", points(SWD[d]["dictionary phone"]), src("written, differences", d, "dictionary phone"), seeds)
        put(f"sy.wc.{k}", points(SWD[d]["dictionary phone, consonant changes"]), src("written, differences", d, "dictionary phone, consonant changes"), seeds)
    for k, name, seeds in (("base", "base", ""), ("dict", "dictionary labels", "3"), ("timit", "TIMIT recognizer", ""), ("b+timit", "base + TIMIT recognizer", ""),
                           ("b+dict", "base + dictionary labels", "3"), ("b+td0", "base + " + TD.format(0), "1"), ("b+td1", "base + " + TD.format(1), "1"),
                           ("b+th0", "base + " + TH.format(0), "1"), ("b+th1", "base + " + TH.format(1), "1")):
        put(f"sy.f.{k}", pct(SYF[name][0]), src("flagged", name), seeds)
    FD = {"b+timit-base": ("base + TIMIT recognizer - base", ""), "b+dict-base": ("base + dictionary labels - base", "3"),
          "b+timit-b+dict": ("base + TIMIT recognizer - base + dictionary labels", "3"), "dict-base": ("dictionary labels - base", "3"),
          **{f"b+th-b+td.s{s}": (f"base + {TH.format(s)} - base + {TD.format(s)}", "1+1") for s in (0, 1)},
          **{f"b+th{s}-base": (f"base + {TH.format(s)} - base", "1") for s in (0, 1)}, **{f"b+td{s}-base": (f"base + {TD.format(s)} - base", "1") for s in (0, 1)}}
    for k, (d, seeds) in FD.items():
        put(f"sy.f.{k}", points(SFD[d]), src("flagged, differences", d), seeds)
    # The predictions of §4.61, judged here so that the paragraph cannot drift from the file.
    SYP = {1: SWD["dictionary labels - base"]["dictionary phone"][0] >= 0.076 and above(SWD["dictionary labels - base"]["dictionary phone"]),
           2: all(SWD[f"{TD.format(s)} - {TH.format(s)}"]["dictionary phone"][0] >= 0.095 and above(SWD[f"{TD.format(s)} - {TH.format(s)}"]["dictionary phone"]) for s in (0, 1)),
           3: SFD["base + TIMIT recognizer - base"][0] >= 0.018 and above(SFD["base + TIMIT recognizer - base"]),
           4: all(above(SFD[f"base + {TH.format(s)} - base + {TD.format(s)}"]) for s in (0, 1)),
           5: above(SFD["base + TIMIT recognizer - base + dictionary labels"])}
    put("sy.held", str(sum(SYP.values())), "synthanglish.json, predictions of METHODOLOGY.md §4.61 that held (make_tables.py, SYP)")
    print("SynthAnglish (§4.61), predictions held:", {k: v for k, v in SYP.items()})

# ---- Outside review: the head trained with CTC on TIMIT's hand labels (§4.68), MaxLogit (§4.67), entropy regularisation (§4.69) ----
HCT = {"new": "new learners", "heldnew": "L2-ARCTIC, held out, new sentences", "l2": "L2-ARCTIC (24)", "fr": "French learners"}
if (R / "head-ctc.json").exists():
    HC = load("head-ctc.json")
    for t, tn in HCT.items():
        for s, sn in (("", "paper's score"), (".rank", "ranks averaged")):
            for key, name in (("b+hc-base", "base + CTC head - base"), ("b+hc-b+head", "base + CTC head - base + distilled head"), ("hc-base", "CTC head - base"),
                              ("b+hc-b+timithand", "base + CTC head - base + timit hand s0")):
                if name in HC["minus"][tn][sn]:
                    put(f"hc.{t}.{key}{s}", iv(HC["minus"][tn][sn][name]), f"head-ctc.json, minus / {tn} / {sn} / {name}", "1")
    put("hc.new.expected", pct(HC["written"]["CTC head"]["expected"]["value"][0]), "head-ctc.json, written / CTC head / expected / value", "1")
    put("hc.new.expected-base", points(HC["written"]["CTC head"]["expected"]["minus base"]), "head-ctc.json, written / CTC head / expected / minus base", "1")
    quoted("hc.per", "13.7", "RESULTS.md", "TIMIT validation PER 13.7 % from step 2 402 to the end")
if (R / "maxlogit.json").exists():
    MLJ = load("maxlogit.json")
    for t, tn in (("new", "new learners"), ("l2", "L2-ARCTIC (24)"), ("fr", "French learners"), ("heldnew", "L2-ARCTIC, held out, new sentences")):
        for kind, s in (("scores averaged", ""), ("ranks averaged", ".rank")):
            for name, v in MLJ["minus"][tn][kind].items():
                key = name.replace("base + ", "b+").replace(" - ", "-").replace(" ", "")
                put(f"ml.{t}.{key}{s}", iv(v), f"maxlogit.json, minus / {tn} / {kind} / {name}", "")
        if tn in MLJ["MaxLogit - paper's score, base"]:
            x = MLJ["MaxLogit - paper's score, base"][tn]
            put(f"ml.{t}.base", auc(x["MaxLogit"][0]), f"maxlogit.json, MaxLogit - paper's score, base / {tn} / MaxLogit", "1")
            put(f"ml.{t}.base-eq1", iv(x["difference"]), f"maxlogit.json, MaxLogit - paper's score, base / {tn} / difference", "1")
if (R / "entropy.json").exists():
    EN = load("entropy.json")
    for t, tn in (("new", "new learners"), ("l2", "L2-ARCTIC (24)"), ("fr", "French learners")):
        for s, sn in (("", "paper's score"), (".noblank", "without blank")):
            for key, name in (("ent-base", "entropy - base"), ("ent-neutral", "entropy - dictionary")):
                put(f"en.{t}.{key}{s}", iv(EN["minus"][tn][sn][name]), f"entropy.json, minus / {tn} / {sn} / {name}", "1 vs 3" if "dictionary" in name else "1")
    W = EN["written"]["entropy"]["expected"]
    put("en.new.expected", pct(W["value"][0]), "entropy.json, written / entropy / expected / value", "1")
    put("en.new.expected-neutral", points(W["minus dictionary"]), "entropy.json, written / entropy / expected / minus dictionary", "1 vs 3")
    put("en.new.expected-base", points(W["minus base"]), "entropy.json, written / entropy / expected / minus base", "1")
    ch = EN["training"]["chosen epoch"]
    put("en.entropy", fixed(ch["frame_entropy"], 2), "entropy.json, training / chosen epoch / frame_entropy", "1")
    put("en.per", pct(ch["val_per"]), "entropy.json, training / chosen epoch / val_per", "1")
    put("en.neutral.entropy", fixed(next(x["frame_entropy"] for x in logs["k-neutral-cl11-s0"] if x.get("val_per") == best("k-neutral-cl11-s0") and "epoch" in x), 2),
        "training_logs.json, k-neutral-cl11-s0, chosen epoch / frame_entropy", "1")

# ---- Hand-labelled speech replayed in fine-tuning (METHODOLOGY.md §4.58; timit_replay_eval.py → timit-replay.json) ----------
TR = load("timit-replay.json"); src = lambda *k: "timit-replay.json, " + " / ".join(k)
for t, tn in (("new", "972 learners"), ("l2", "L2-ARCTIC (24)")):
    for k, name in (("replay-app", "timit replay - app"), ("replay-base", "timit replay - base"), ("app-base", "app - base")):
        put(f"tr.{t}.{k}", iv(TR["minus"][tn][name]), src("minus", tn, name), "1")
for k, name in (("replay", "timit replay"), ("app", "app")):
    put(f"tr.w.{k}", pct(TR["written"][name]["expected"]["value"][0]), src("written", name, "expected", "value"), "1")
    put(f"tr.per.{k}", pct(TR["British validation PER (best_val_per)"][name]), src("British validation PER (best_val_per)", name), "1")
put("tr.w.replay-app", points(TR["written"]["timit replay"]["expected"]["minus app"]), src("written", "timit replay", "expected", "minus app"), "1")
put("tr.w.replay-base", points(TR["written"]["timit replay"]["expected"]["minus base"]), src("written", "timit replay", "expected", "minus base"), "1")
put("tr.sy.replay-app", points(TR["SynthAnglish"]["minus"]["timit replay - app"][:3]), src("SynthAnglish", "minus", "timit replay - app"), "1")
TRP = list(TR["predictions"].values())
if TRP != [False, False, True, True]:
    print("!! the outcomes of §4.58's predictions changed; reread Section 5.6 and the predictions table:", TRP)
quoted("tr.share", "a quarter", "METHODOLOGY.md", "drawn for a quarter")

# ---- External reference point: the base's F1 on the standard L2-ARCTIC test split (f1_protocol.py → f1-protocol.json) ------
F1P = load("f1-protocol.json")["base recognizer"]["usual F1, precision, recall"]
for k, v in zip(("f1", "precision", "recall"), F1P):
    put(f"f1.base.{k}", fixed(v, 2), f"f1-protocol.json, base recognizer / usual F1, precision, recall / {k}", "")

# ---- Re-analyses after review (referee_eval.py → referee.json): per speaker, λ chosen on L2-ARCTIC, two seeds pooled, unit subsets, Holm ----
if (R / "referee.json").exists():
    RF = load("referee.json"); src = lambda *k: "referee.json, " + " / ".join(k)
    pv = lambda p: r"$<$0.001" if p < 0.001 else fixed(p, 3)
    PS = RF["per speaker"]
    for t, test in (("held", "L2-ARCTIC, held out"), ("heldnew", "L2-ARCTIC, held out, new sentences"), ("new", "new learners")):
        for k, name in (("b+timit", "base+timit-xlsr - base"), ("b+head", "base+h3-tf - base")):
            if name in PS[test]:
                x = PS[test][name]; st = x["sign test"]
                put(f"ref.{t}.sign.{k}", f"{st['positive']} of {st['positive'] + st['negative']}", src("per speaker", test, name, "sign test"), "1")
                put(f"ref.{t}.sign.{k}.p", pv(st["p, two-sided"]), src("per speaker", test, name, "sign test", "p, two-sided"), "1")
                put(f"ref.{t}.median.{k}", signed(x["median"]), src("per speaker", test, name, "median"), "1")
    rows = []
    for i, spk in enumerate(PS["held-out L2-ARCTIC learners"]):
        g = [PS["L2-ARCTIC, held out"]["base+timit-xlsr - base"]["gains"][i], PS["L2-ARCTIC, held out, new sentences"]["base+timit-xlsr - base"]["gains"][i],
             PS["L2-ARCTIC, held out, new sentences"]["base+h3-tf - base"]["gains"][i]]
        rows.append(f"{spk} & " + " & ".join(signed(v) for v in g) + r" \\")
    st = lambda test, name: PS[test][name]["sign test"]
    rows += [r"\midrule", "Positive, sign test $p$ & " + " & ".join(f"{st(t, n)['positive']} of {st(t, n)['positive'] + st(t, n)['negative']}, {pv(st(t, n)['p, two-sided'])}"
                                                         for t, n in (("L2-ARCTIC, held out", "base+timit-xlsr - base"), ("L2-ARCTIC, held out, new sentences", "base+timit-xlsr - base"),
                                                                      ("L2-ARCTIC, held out, new sentences", "base+h3-tf - base"))) + r" \\"]
    (G / "app-speakers.tex").write_text("\\begin{tabular}{@{}llll@{}}\n\\toprule\n & Base + TIMIT $-$ base & Base + TIMIT $-$ base & Base + head $-$ base \\\\\nLearner & all sentences & 60 new sentences & 60 new sentences \\\\\n\\midrule\n"
                                        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf8")
    LR = RF["lambda from L2-ARCTIC"]
    LK = {"British control": "gb", "American control": "us", "TIMIT": "timit", "dictionary, seed 0": "td0", "dictionary, seed 1": "td1", "hand, seed 0": "th0", "hand, seed 1": "th1",
          "dictionary, two seeds": "td", "hand, two seeds": "th"}
    for p, k in LK.items():
        put(f"ref.lam.{k}", fixed(LR["lambda"][p], 2), src("lambda from L2-ARCTIC", "lambda", p), "1" if "two" not in p else "2")
        put(f"ref.lam.new.{k}-base", iv(LR["new learners, minus base"][p]), src("lambda from L2-ARCTIC", "new learners, minus base", p), "1" if "two" not in p else "2")
    for name, k in (("TIMIT - British control", "timit-gb"), ("TIMIT - American control", "timit-us"), ("hand - dictionary, seed 0", "th-td.s0"),
                    ("hand - dictionary, seed 1", "th-td.s1"), ("hand - dictionary, two seeds", "th-td")):
        put(f"ref.lam.new.{k}", iv(LR["new learners, differences"][name]), src("lambda from L2-ARCTIC", "new learners, differences", name), "2" if "two" in name else "1")
    for t, tn in (("new", "new learners"), ("l2", "L2-ARCTIC (24)"), ("held", "L2-ARCTIC, held out (6)")):
        for s, sn in (("", "paper's score"), (".noblank", "without blank")):
            for name, k in (("dictionary - base", "td-base"), ("hand - base", "th-base"), ("hand - dictionary", "th-td"), ("base + dictionary - base", "b+td-base"),
                            ("base + hand - base", "b+th-base"), ("base + hand - base + dictionary", "b+th-b+td")):
                put(f"ref.pool.{t}.{k}{s}", iv(RF["two seeds pooled"][tn][sn][name]), src("two seeds pooled", tn, sn, name), "2+2")
    for name, k in (("dictionary - base", "timitdict-base"), ("hand - base", "timithand-base"), ("base + dictionary - base", "b+timitdict-base"), ("base + hand - base", "b+timithand-base")):
        put(f"ref.held.{k}", iv(RF["held out (6), seed 0"][name]), src("held out (6), seed 0", name), "1")
    US = RF["unit subsets, new learners"]
    SUBK = {"all reliable units": "all", "consonants": "cons", "American reading agrees": "ga"}
    COMPK = {"dictionary - base": "neutral-base", "contradictions - dictionary": "synth-neutral", "base + timit - base": "b+timit-base", "base + head - base": "b+head-base",
             "base + hand - base + dictionary, seed 0": "b+th-b+td.s0", "base + hand - base + dictionary, seed 1": "b+th-b+td.s1", "base + hand - base + dictionary, two seeds": "b+th-b+td"}
    rows = []
    for sn, s in SUBK.items():
        put(f"ref.sub.{s}.units", num(US[sn]["units"]), src("unit subsets, new learners", sn, "units")); put(f"ref.sub.{s}.errors", num(US[sn]["errors"]), src("unit subsets, new learners", sn, "errors"))
        for cn, c in COMPK.items():
            put(f"ref.sub.{s}.{c}", iv(US[sn]["minus"][cn]), src("unit subsets, new learners", sn, "minus", cn))
    for cn, c in COMPK.items():
        label = {"dictionary - base": "Dictionary labels $-$ base", "contradictions - dictionary": "Contradictions $-$ dictionary labels", "base + timit - base": "Base + TIMIT $-$ base",
                 "base + head - base": "Base + head $-$ base", "base + hand - base + dictionary, seed 0": "Hand $-$ dictionary pair, seed 0",
                 "base + hand - base + dictionary, seed 1": "\\quad seed 1", "base + hand - base + dictionary, two seeds": "\\quad two seeds pooled"}[cn]
        cell = lambda v: (r"\textbf{" + iv(v) + "}" if v[1] > 0 or v[2] < 0 else iv(v))
        rows.append(f"{label} & " + " & ".join(cell(US[sn]["minus"][cn]) for sn in SUBK) + r" \\")
    head = " & ".join(f"{num(US[sn]['units'])} / {num(US[sn]['errors'])}" for sn in SUBK)
    (G / "app-subsets.tex").write_text("\\begin{tabular}{@{}llll@{}}\n\\toprule\n & All reliable units & Consonants & American reading agrees \\\\\nUnits / errors & " + head
                                       + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf8")
    put("ref.ga.differ", str(len(US["units with an American reading that differs"])), src("unit subsets, new learners", "units with an American reading that differs, count"))
    PR = RF["primary contrasts"]; rows = []
    PRL = ["Dictionary labels $-$ base & L2-ARCTIC (24)", "Contradictions $-$ dictionary labels & L2-ARCTIC (24)", "Base + TIMIT $-$ base & new learners",
           "Base + head $-$ base & new learners", "Hand $-$ dictionary pair, seed 0 & new learners", "Hand $-$ dictionary pair, seed 1 & new learners"]
    small = lambda p: f"$<${fixed(2 / RF['draws'], 3)}" if p == 0 else fixed(p, 3)
    for (k, x), label in zip(PR.items(), PRL):
        rows.append(f"{label} & {iv(x['difference'])} & {small(x['p, two-sided bootstrap'])} & {small(x['p, Holm'])} \\\\")
    (G / "app-primary.tex").write_text("\\begin{tabular}{@{}lllll@{}}\n\\toprule\nPrimary contrast & Learners & Difference in AUC & $p$ & $p$, Holm \\\\\n\\midrule\n"
                                       + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf8")
    put("ref.holm.n", str(sum(x["below 0.05 after Holm"] for x in PR.values())), src("primary contrasts", "below 0.05 after Holm, count"))
    put("ref.holm.of", WORD.get(len(PR), str(len(PR))) if len(PR) <= 3 else {4: "four", 5: "five", 6: "six"}[len(PR)], src("primary contrasts, count"))
    put("ref.holm.max", small(max(x["p, Holm"] for x in PR.values())), src("primary contrasts", "largest p, Holm"))
    assert RF["largest difference against the published intervals"] < 1e-6, RF["largest difference against the published intervals"]

