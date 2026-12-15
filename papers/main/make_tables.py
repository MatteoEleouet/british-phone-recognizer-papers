# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Every number of the merged paper (paper_main), from result files; nothing is computed here beyond rounding and choosing.

1. tables_finetune.py (copied from paper/make_tables.py) reads results/p1/ and writes the fine-tuning and second-opinion values
   and tables, under their own keys (so.*, ref.*, tl.*, ...).
2. tables_mech.py (copied from paper_mech/make_tables.py) reads results/mech/ and writes the mechanism values and tables; its keys
   are prefixed here with « mech. » (also inside the tables it writes).
3. This file adds the values of the merged paper: results/analyses.json (analyses_eval.py, the GPU queue), results/saa/patching.json
   (activation patching, METHODOLOGY.md §4.75), and the files of METHODOLOGY.md §4.72-4.79 that build.sh copies into results/saa/
   from the bench's precomputed/saa/ when they exist. A missing file leaves its keys undefined, so \\val prints \\pending; nothing
   is invented. Keys of those protocols start with « tn. ». A prediction's outcome is printed from the file (holds / fails).

Writes generated/values.tex, the generated tables and NUMBERS.md. Fails when the text cites a key that no file defines, except the
« tn. » keys of a file not there yet. Lines starting with « !! » name a sentence that the numbers no longer support.

Usage: python make_tables.py <paper_main folder>
"""
import json
import re
import runpy
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

paper = Path(sys.argv[1]); R, G = paper / "results", paper / "generated"
G.mkdir(exist_ok=True)
sys.path.insert(0, str(paper))
P1 = runpy.run_path(str(paper / "tables_finetune.py"), run_name="tables_finetune")
MECH = runpy.run_path(str(paper / "tables_mech.py"), run_name="tables_mech")
for f in ("tab-windows", "tab-swaps", "tab-attend", "tab-silence", "tab-fusion"):  # the mechanism study's tables cite its keys
    t = G / f"{f}.tex"
    t.write_text(re.sub(r"\\val\{", r"\\val{mech.", t.read_text(encoding="utf8")), encoding="utf8")
# One name per group of learners in this paper: the 972 held-out learners of the Archive are « Archive learners », and the
# fine-tuned recognizers are named by their labels; the copied studies' tables used other names.
NAMES = [("New Archive learners", "Archive learners"), ("New learners", "Archive learners"), ("new learners", "Archive learners"),
         ("972 new learners", "972 Archive learners"), ("Base, fine-tuned (Section~\\ref{sec:adapt})", "Base fine-tuned on British speech")]
for f in G.glob("*.tex"):
    if f.name == "values.tex":
        continue
    t = f.read_text(encoding="utf8")
    for a, b in NAMES:
        t = t.replace(a, b)
    f.write_text(t, encoding="utf8")
VALUES ={k: (v[0], "results/p1/" + v[1], v[2]) for k, v in P1["VALUES"].items()}
for k, v in MECH["VALUES"].items():
    VALUES["mech." + k] = (v[0], "results/mech/" + v[1], "")
NEW = set()


def put(key, text, source, seeds=""):
    assert key not in VALUES, key
    VALUES[key] = (text, source, seeds); NEW.add(key)


def fixed(x, digits=3):
    return str(Decimal(repr(round(float(x), 8))).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP))


def signed(x, digits=3, scale=1):
    x = scale * x
    return ("$-$" if x < 0 else "$+$") + fixed(abs(x), digits)


def div(v, digits=3, scale=1):
    return f"{signed(v[0], digits, scale)} [{signed(v[1], digits, scale)}, {signed(v[2], digits, scale)}]"


def points(v):
    return div(v, 1, 100)


def pct(x):
    return fixed(100 * x, 1)


def load(rel):
    p = R / rel
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else None


def outcome(ok):
    return "holds" if ok else "fails"


above, below = (lambda v: v[1] > 0), (lambda v: v[2] < 0)

def r2(x):
    """A share of the loss recovered, two decimals, with a typographic minus (none for a value that rounds to zero)."""
    t = fixed(abs(x), 2)
    return ("$-$" if x < 0 and t != "0.00" else "") + t


def r2iv(v):
    return f"{r2(v[0])} [{r2(v[1])}, {r2(v[2])}]"


# ---- Activation patching (results/saa/patching.json; METHODOLOGY.md §4.75; RESULTS.md « Activation patching ») -------------------
PA = load("saa/patching.json")
assert PA is not None, "results/saa/patching.json is missing (build.sh copies it from precomputed/saa)"
src = lambda *k: "results/saa/patching.json, " + " / ".join(k)
for c, t in (("L2-ARCTIC", "l2a"), ("new learners", "new")):
    for name, key in (("base", "base"), ("fine-tuned", "ft")):
        put(f"pa.auc.{key}.{t}", fixed(PA["AUC"][name][c][0]), src("AUC", name, c, "point"))
    for layer in (1, 8, 12, 16, 24):
        put(f"pa.res{layer}.{t}", r2iv(PA["patches"][f"residual after layer {layer}"][c]["R"]),
            src("patches", f"residual after layer {layer}", c, "R"))
        put(f"pa.res{layer}.{t}.v", r2(PA["patches"][f"residual after layer {layer}"][c]["R"][0]), src("patches", f"residual after layer {layer}", c, "R, point"))
    x = PA["patches"]["attention 9-16"][c]["R"]
    put(f"pa.att.{t}", r2iv(x), src("patches", "attention 9-16", c, "R"))
    one = [PA["patches"][f"attention {l}"][c]["R"][0] for l in range(9, 17)]
    put(f"pa.att1.max.{t}", fixed(max(one), 2), src("patches", "attention 9 ... 16", c, "R, largest point"))
    put(f"pa.att1.sum.{t}", fixed(sum(one), 2), src("patches", "attention 9 ... 16", c, "R, sum of the eight points"))
    put(f"pa.res24-base.{t}", div(PA["patches"]["residual after layer 24"][c]["patched - base"]), src("patches", "residual after layer 24", c, "patched - base"))
r17 = [PA["patches"][f"residual after layer {l}"]["L2-ARCTIC"]["R"][0] for l in range(17, 24)]
put("pa.res17-23.l2a", f"{fixed(min(r17), 2)}--{fixed(max(r17), 2)}", src("patches", "residual after layers 17-23", "L2-ARCTIC", "R, range of points"))
for i, (k, ok) in enumerate(PA["predictions"].items(), 1):
    put(f"pa.p{i}", outcome(ok), src("predictions", k))
if list(PA["predictions"].values()) != [False, False, True]:
    print("!! §4.75's outcomes changed; reread Section 6 (where) and the predictions table:", PA["predictions"])

# ---- Analyses added for this paper (results/analyses.json, analyses_eval.py; exploratory) ------------------------------------------
AN = load("analyses.json")
if AN is not None:
    src = lambda *k: "results/analyses.json, " + " / ".join(k)
    CL = {"θ": "th", "ð": "dh", "h": "h", "ɹ": "r", "other consonants": "oc", "vowels": "v", "all": "all"}
    for corpus, t in (("new learners", "new"), ("L2-ARCTIC", "l2a")):
        for entry, x in AN["classes"][corpus].items():
            if " | " not in entry:
                continue
            c, kind = entry.split(" | ")
            kk = {"all errors": "", "substitutions": ".sub", "deletions": ".del"}[kind]
            key = f"an.{t}.{CL[c]}{kk}"
            put(f"{key}.errors", str(x["errors"]), src("classes", corpus, entry, "errors"))
            for name, short in (("dictionary labels - base", "dict-base"), ("contradictions - dictionary labels", "contra-dict"),
                                ("contradictions - base", "contra-base"), ("base + TIMIT recognizer - base", "timit-base")):
                put(f"{key}.{short}", div(x["minus"][name]), src("classes", corpus, entry, "minus", name), "3" if "TIMIT" not in name else "1")
    WR = AN["written"]
    WA = {"base": "base", "dictionary labels": "dict", "contradictions": "contra", "TIMIT recognizer": "timit", "American control": "us",
          "TIMIT audio, dictionary labels": "td", "TIMIT audio, hand labels": "th"}
    for c, rows in WR.items():
        for a, x in rows.items():
            for part, short in (("dictionary phone", "d"), ("phone heard", "h"), ("something else", "o")):
                put(f"an.w.{CL[c]}.{WA[a]}.{short}", pct(x[part][0]), src("written", c, a, part))
            for part, short in (("dictionary phone, minus base", "d-base"), ("phone heard, minus base", "h-base")):
                put(f"an.w.{CL[c]}.{WA[a]}.{short}", points(x[part]), src("written", c, a, part))
    X = AN["written, cross-table (counts of errors, reliable places)"]["base -> dictionary labels, seed 0"]
    hb = sum(v for k, v in X.items() if k.startswith("H ->"))
    put("an.cross.h.n", str(hb), src("written, cross-table", "base -> dictionary labels, seed 0", "H -> *"))
    put("an.cross.h-d", pct(X["H -> D"] / hb), src("written, cross-table", "base -> dictionary labels, seed 0", "H -> D over H -> *"), "1")
    put("an.cross.d-h", pct(X["D -> H"] / sum(v for k, v in X.items() if k.startswith("D ->"))), src("written, cross-table", "base -> dictionary labels, seed 0", "D -> H over D -> *"), "1")
    put("an.cross.hd", str(X["H -> D"]), src("written, cross-table", "H -> D")); put("an.cross.dh", str(X["D -> H"]), src("written, cross-table", "D -> H"))
    put("an.examples.pool", f"{AN['examples, pool']:,}".replace(",", r"\,"), src("examples, pool"))
    ex = AN["examples (eight single-segment substitutions drawn at random, seed 0)"]
    TIPA = {"θ": "T", "ð": "D", "ʃ": "S", "ʒ": "Z", "ŋ": "N", "ɹ": "\\*r", "ə": "@", "ɜ": "3", "ʌ": "2", "ɔ": "O", "ɑ": "A", "ɒ": "6", "ɪ": "I", "ʊ": "U",
            "æ": "\\ae{}", "ɛ": "E", "ɡ": "g", "ɾ": "R", "ʔ": "P", "ː": ":", "ɐ": "5", "ɚ": "\\textrhookschwa{}", "ɝ": "\\textrhookrevepsilon{}", "ʧ": "tS",
            "ʤ": "dZ", "ɫ": "\\textltilde{}", "ɨ": "1", "ʉ": "0", "ø": "\\o{}", "œ": "\\oe{}", "ɯ": "W", "ɣ": "G", "χ": "X", "ʁ": "K", "ɲ": "\\textltailn{}",
            "ɟ": "\\textbardotlessj{}", "ç": "\\c{c}", "β": "B", "ɸ": "F", "ɬ": "\\textbeltl{}", "ʎ": "L", "ɻ": "\\textturnrrtail{}", "ʋ": "V", "ɦ": "H", "ɘ": "9", "ɵ": "8", "ɤ": "7",
            "ʂ": "\\textrtails{}", "ʐ": "\\textrtailz{}", "ɕ": "C", "ʑ": "\\textctz{}", "ɖ": "\\textrtaild{}", "ʈ": "\\textrtailt{}", "ɳ": "\\textrtailn{}", "ɭ": "\\textrtaill{}", "x": "x"}

    def ipa(s):
        if s == "-":
            return "--"
        bad = [c for c in s if c not in TIPA and not ("a" <= c <= "z")]
        if bad:
            print("!! a symbol without a TIPA spelling in the examples table:", bad)
        return "\\textipa{" + "".join(TIPA.get(c, c if "a" <= c <= "z" else "?") for c in s) + "}"

    rows = []
    for e in ex:
        rows.append(f"\\emph{{{e['word']}}} & {e['first language'].replace('_', ' ').capitalize()} & /{ipa(e['dictionary'])}/ & [{ipa(e['heard'])}] & "
                    + " & ".join(ipa(e[k]) for k in ("base", "dictionary labels, seed 0", "contradictions, seed 0", "TIMIT recognizer")) + r" \\")
    (G / "tab-examples.tex").write_text("\\begin{tabular}{@{}llllllll@{}}\n\\toprule\n & & & & \\multicolumn{4}{c}{Written by} \\\\\n\\cmidrule(l){5-8}\n"
                                        "Word & First language & Dictionary & Heard & Base & Dict.\\ labels & Contradictions & TIMIT \\\\\n\\midrule\n"
                                        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf8")
    NA = AN["natives"]; rates = NA["rates (share of natives' correct productions flagged)"]; j5 = rates.index(0.05)
    put("an.nat.natives", str(NA["natives"]), src("natives", "natives")); put("an.nat.prods", f"{NA['native productions']:,}".replace(",", r"\,"), src("natives", "native productions"))
    for what, w in (("errors flagged", "e"), ("correct productions flagged", "c")):
        for a, short in (("base", "base"), ("dictionary labels", "dict"), ("contradictions", "contra"), ("base + TIMIT recognizer", "b+timit"), ("base + head", "b+head")):
            if a in NA[what]:
                v = NA[what][a][j5]
                put(f"an.nat5.{w}.{short}", f"{pct(v[0])} [{pct(v[1])}, {pct(v[2])}]", src("natives", what, a, "at 5 %"))
                if a != "base":
                    put(f"an.nat5.{w}.{short}-base", points(NA[what][f"{a} - base"][j5]), src("natives", what, f"{a} - base", "at 5 %"))
    # Sentences of the text this file must keep true.
    m = lambda corpus, entry: AN["classes"][corpus][entry]["minus"]["dictionary labels - base"]
    if not (below(m("new learners", "h | all errors")) and below(m("L2-ARCTIC", "h | all errors")) and below(m("L2-ARCTIC", "ɹ | all errors"))):
        print("!! the text says fine-tuning costs most on /h/ (both corpora) and /ɹ/ (L2-ARCTIC), intervals below zero")
    mm = lambda corpus, entry, name: AN["classes"][corpus][entry]["minus"][name]
    if not (below(mm("new learners", "h | all errors", "base + TIMIT recognizer - base")) and above(mm("new learners", "other consonants | all errors", "contradictions - dictionary labels"))
            and above(mm("new learners", "θ | all errors", "contradictions - dictionary labels")) and not above(mm("new learners", "h | all errors", "contradictions - dictionary labels"))):
        print("!! the text on contradictions and the TIMIT partner by phone class (Section 4, Section 8) no longer holds")
    if not all(AN["written"]["all"][a]["dictionary phone"][0] > AN["written"]["all"]["base"]["dictionary phone"][0] for a in ("dictionary labels", "American control", "TIMIT audio, dictionary labels")):
        print("!! the text says every dictionary-label recognizer writes the dictionary phone more often than the base")
else:
    print("!! results/analyses.json is missing: run analyses_eval.py through the GPU queue (build.sh says how)")

# ---- Tonight's protocols, METHODOLOGY.md §4.72-4.79 (copied into results/saa/ by build.sh when they exist) ------------------------
# §4.72: two more masks (mech_random_mask.py --second -> random-mask-2.json).
RM2 = load("saa/random-mask-2.json")
if RM2 is not None:
    src = lambda *k: "results/saa/random-mask-2.json, " + " / ".join(k)
    rows = RM2["seeds"]
    for c, t in (("L2-ARCTIC", "l2a"), ("new learners", "new")):
        for name, key in (("G local - G a", "glr-a"), ("G local - G b", "glr-b"), ("G a (self + random)", "ga"), ("G b (shifted band)", "gb"),
                          ("base: self + random - random", "selfsave"), ("fine-tuned: local - self + random", "lr-a")):
            v = [r[c][name][0] for r in rows.values()]
            put(f"tn.rm2.{key}.{t}", f"{signed(min(v))} to {signed(max(v))}", src("seeds", "*", c, name, "range of the three seeds' points"), "3")
        put(f"tn.rm2.glr-a.{t}.above", str(sum(r[c]["G local - G a"][1] > 0 for r in rows.values())), src("seeds", "*", c, "G local - G a", "seeds whose interval is above zero"), "3")
    for i, (k, ok) in enumerate(RM2["predictions"].items(), 1):
        put(f"tn.rm2.p{i}", outcome(ok), src("predictions", k))
# §4.73: the window chosen on 18 L2-ARCTIC speakers (window_heldout.py -> window-heldout.json). The selection is in the file
# already; the test part arrives with it tonight.
WH = load("saa/window-heldout.json")
if WH is not None:
    src = lambda *k: "results/saa/window-heldout.json, " + " / ".join(k)
    ch = WH["chosen"]; k, a, b = ch.split("-")
    put("tn.wh.chosen", f"layers {a}--{b}, $k={k}$", src("chosen"))
    sel = WH["selection (18 speakers, seed 0, point estimate of G)"]
    put("tn.wh.sel.chosen", signed(sel[ch]), src("selection", ch)); put("tn.wh.sel.3-9-16", signed(sel["3-9-16"]), src("selection", "3-9-16"))
    put("tn.wh.nset", str(len(sel)), src("selection", "count"))
    if "test" in WH:
        T = WH["test"]
        for s, run in enumerate(("k-neutral-cl11-s0", "k-neutral-cl11-s1", "k-neutral-cl11-s2")):
            put(f"tn.wh.six.s{s}", div(T[run]["G, held-out six"]), src("test", run, "G, held-out six"), "1")
            if "G, 972 learners" in T[run]:
                put(f"tn.wh.new.s{s}", div(T[run]["G, 972 learners"]), src("test", run, "G, 972 learners"), "1")
        sp = T["k-neutral-cl11-s0"]["G per held-out speaker"]
        put("tn.wh.spk", f"{sum(v > 0 for v in sp.values())} of {len(sp)}", src("test", "k-neutral-cl11-s0", "G per held-out speaker", "positive"), "1")
    if "predictions" in WH:
        for i, (key, ok) in enumerate(WH["predictions"].items(), 1):
            put(f"tn.wh.p{i}", outcome(ok), src("predictions", key))
        if list(WH["predictions"].values())[0]:
            print("!! §4.73: the setting chosen on the 18 is a window over layers 9-16; the text says it is not (layers 1-24)")
    else:  # prediction 1 needs the selection only, which the file already holds
        put("tn.wh.p1", outcome(ch.endswith("-9-16")), src("chosen", "prediction 1 of METHODOLOGY.md §4.73: a window over layers 9-16"))
# §4.74 and §4.76: two trained controls (trained_controls_eval.py -> reheaded.json, stopped.json).
for name, short, pairs in (("reheaded", "rh", (("reheaded - k-neutral", "rh-ft"), ("reheaded - k-head", "rh-head"), ("reheaded - base", "rh-base"))),
                           ("stopped", "st", (("stopped - limited", "st-lim"), ("stopped - base", "st-base"), ("stopped - free", "st-free")))):
    TC = load(f"saa/{name}.json")
    if TC is None:
        continue
    src = lambda *k, n=name: f"results/saa/{n}.json, " + " / ".join(k)
    for pair, key in pairs:
        for c, t in (("L2-ARCTIC", "l2a"), ("new learners", "new")):
            put(f"tn.{key}.{t}", div(TC["minus"][pair][c]), src("minus", pair, c), "1")
    per = TC["native validation PER (best_val_per)"][name]
    if per is not None:
        put(f"tn.{short}.per", pct(per), src("native validation PER (best_val_per)", name), "1")
    for i, (key, ok) in enumerate(TC["predictions"].items(), 1):
        put(f"tn.{short}.p{i}", outcome(ok), src("predictions", key))
    want = [False, True] if name == "stopped" else [True, True]
    if list(TC["predictions"].values()) != want:
        print(f"!! the text states the outcomes {want} of {name}.json's predictions; the file says {list(TC['predictions'].values())}")
    if name == "stopped":
        sl = TC["minus"]["stopped - limited"]
        if not (below(sl["L2-ARCTIC"]) and not below(sl["new learners"]) and not above(sl["new learners"])):
            print("!! the text says the limited run beats the stopped run on L2-ARCTIC and not on the 972 learners (§4.76)")
# §4.77: the base fine-tuned on TIMIT, hand against dictionary labels (timit_finetune_eval.py 477 -> timit-finetune.json).
TF = load("saa/timit-finetune.json")
if TF is not None:
    src = lambda *k: "results/saa/timit-finetune.json, " + " / ".join(k)
    for c, t in (("972 learners", "new"), ("L2-ARCTIC (24)", "l2a")):
        for pair, key in (("dictionary - base", "dict-base"), ("hand - base", "hand-base"), ("hand - dictionary", "hand-dict")):
            put(f"tn.tf.{t}.{key}", div(TF["minus"][c]["paper's score"][pair]), src("minus", c, "paper's score", pair), "2+2")
    for a in ("dictionary", "hand"):
        put(f"tn.tf.w.{a}", pct(TF["written"][a]["expected"]["value"][0]), src("written", a, "expected", "value"), "2")
    put("tn.tf.w.hand-dict", points(TF["written"]["hand"]["expected"]["minus dictionary"]), src("written", "hand", "expected", "minus dictionary"), "2+2")
    put("tn.tf.w.hand-base", points(TF["written"]["hand"]["expected"]["minus base"]), src("written", "hand", "expected", "minus base"), "2")
    if above(TF["written"]["hand"]["expected"]["minus base"]) or below(TF["written"]["hand"]["expected"]["minus base"]):
        print("!! the text says the hand-label runs write the dictionary phone about as often as the base (interval holds zero)")
    PRED = {"random-mask-2.json": (RM2, [True, False, True]), "window-heldout.json": (WH, [False, True, True]), "timit-finetune.json": (TF, [True, True, True, True])}
    for f, (J, want) in PRED.items():
        got = list((J.get("predictions") or J.get("predictions (METHODOLOGY.md §4.77)")).values()) if J else None
        if got != want:
            print(f"!! the text states the outcomes {want} of {f}'s predictions; the file says {got}")
    for a, short in (("dictionary", "timitdict"), ("hand", "timithand")):  # each run's own validation set and notation, mean of the two seeds
        v = [TF["validation"][f"k-{short}-s{s}"]["best validation PER"] for s in (0, 1)]
        put(f"tn.tf.per.{a}", pct(sum(v) / 2), src("validation", f"k-{short}-s0, -s1", "best validation PER, mean"), "2")
    m = TF["minus"]
    if not (abs(m["972 learners"]["paper's score"]["hand - base"][0]) < 0.01 and abs(m["L2-ARCTIC (24)"]["paper's score"]["hand - base"][0]) < 0.01
            and not above(m["972 learners"]["paper's score"]["hand - base"]) and not below(m["972 learners"]["paper's score"]["hand - base"])
            and not above(m["L2-ARCTIC (24)"]["paper's score"]["hand - base"]) and not below(m["L2-ARCTIC (24)"]["paper's score"]["hand - base"])):
        print("!! the text says fine-tuning on hand labels is not distinguishable from the base on both corpora (§4.77)")
    for i, (key, ok) in enumerate(TF["predictions (METHODOLOGY.md §4.77)"].items(), 1):
        put(f"tn.tf.p{i}", outcome(ok), src("predictions (METHODOLOGY.md §4.77)", key))
# §4.78: the label-only control with a third seed, λ chosen on L2-ARCTIC (timit_finetune_eval.py 478 -> timit-third-seed.json).
TS = load("saa/timit-third-seed.json")
if TS is not None:
    src = lambda *k: "results/saa/timit-third-seed.json, " + " / ".join(k)
    x = TS["three seeds"]
    for c, t in (("972 learners", "new"), ("L2-ARCTIC (24)", "l2a")):
        put(f"tn.ts.{t}", div(x[c]["base + hand - base + dictionary"]), src("three seeds", c, "base + hand - base + dictionary"), "3+3")
    put("tn.ts.lam.dict", fixed(x["lambda"]["dictionary"], 2), src("three seeds", "lambda", "dictionary"), "3")
    put("tn.ts.lam.hand", fixed(x["lambda"]["hand"], 2), src("three seeds", "lambda", "hand"), "3")
    put("tn.ts.p1", outcome(list(TS["predictions (METHODOLOGY.md §4.78)"].values())[0]), src("predictions (METHODOLOGY.md §4.78)"))
    put("tn.ts.status", "established" if list(TS["predictions (METHODOLOGY.md §4.78)"].values())[0] else "not established",
        src("predictions (METHODOLOGY.md §4.78)", "the wording it allows"))
    if not list(TS["predictions (METHODOLOGY.md §4.78)"].values())[0] or x["972 learners"]["base + hand - base + dictionary"][1] > 0.005:
        print("!! the text says the third seed's prediction holds narrowly (lower end near zero); reread Section 8, the limitations and the conclusion")
# §4.79: phone recognition on British natives against human transcriptions (saa_eval.py, OUT_TAG british-bench -> eval-british-bench.json).
EB = load("saa/eval-british-bench.json")
if EB is not None and "england" in EB:
    src = lambda *k: "results/saa/eval-british-bench.json, " + " / ".join(k)
    E = EB["england"]; PUB = "k-synth-cl11-s0"
    put("tn.eb.n", str(E["speakers"]), src("england", "speakers"))
    LAB = {PUB: "pub", "anglish-mix8": "q4", "base": "base", "k-neutral-cl11-s0": "dict", "koel": "koel", "gbphone": "gbphone", "zipa": "zipa",
           "xeus": "xeus", "powsm": "powsm", "huper": "huper", "timit-xlsr": "timit", "timit-xlsr2": "timit2"}
    for m, short in LAB.items():
        if m in E:
            put(f"tn.eb.{short}.per", pct(E[m]["per"]), src("england", m, "per"))
            if m != PUB:  # saa_eval.py's interval: 5th to 95th percentile of the speaker bootstrap of (m - published)
                d = E[m]["per_diff_5_50_95"]
                put(f"tn.eb.pub-{short}", f"{signed(-d[1], 1, 100)} [{signed(-d[2], 1, 100)}, {signed(-d[0], 1, 100)}]", src("england", m, "per_diff_5_50_95, sign reversed (published - m), points"))
    EXT = [m for m in ("koel", "gbphone", "zipa", "xeus", "powsm", "huper", "timit-xlsr", "timit-xlsr2") if m in E]
    best = min(EXT, key=lambda m: E[m]["per"])
    put("tn.eb.bestext", {"koel": "KoelLabs", "gbphone": "GBPhone", "zipa": "ZIPA", "xeus": "PhoneticXEUS", "powsm": "POWSM", "huper": "HuPER",
                          "timit-xlsr": "the TIMIT recognizer", "timit-xlsr2": "the second TIMIT recognizer"}[best], src("england", "lowest PER among the external recognizers"))
    put("tn.eb.pub-best", f"{signed(-E[best]['per_diff_5_50_95'][1], 1, 100)} [{signed(-E[best]['per_diff_5_50_95'][2], 1, 100)}, {signed(-E[best]['per_diff_5_50_95'][0], 1, 100)}]", src("england", best, "per_diff_5_50_95, reversed"))
    p = [E["base"]["per_diff_5_50_95"][0] > 0, min(E, key=lambda m: E[m]["per"] if isinstance(E[m], dict) else 9) == PUB,
         E[best]["per_diff_5_50_95"][0] > 0, abs(E["anglish-mix8"]["per"] - E[PUB]["per"]) <= 0.005 if "anglish-mix8" in E else False]
    for i, ok in enumerate(p, 1):
        put(f"tn.eb.p{i}", outcome(ok), "METHODOLOGY.md §4.79, prediction %d, judged on eval-british-bench.json (90 %% speaker-bootstrap interval of saa_eval.py)" % i)

# ---- Readings asked by the independent review (results/readings.json, readings_eval.py): output drift of the TIMIT
# fine-tunings, and what the fine-tuned recognizer writes under activation patching ------------------------------------------------
RD = load("readings.json")
if RD is not None:
    src = lambda *k: "results/readings.json, " + " / ".join(k)
    KL = RD["drift, mean frame KL(base || run) on 400 L2-ARCTIC utterances"]
    rng2 = lambda runs: (lambda v: f"{fixed(min(v), 2)}--{fixed(max(v), 2)}" if fixed(min(v), 2) != fixed(max(v), 2) else fixed(v[0], 2))([KL[r] for r in runs if KL.get(r) is not None])
    put("rd.kl.td", rng2(["k-timitdict-s0", "k-timitdict-s1"]), src("drift", "TIMIT, dictionary labels, two seeds (range)"), "2")
    put("rd.kl.th", rng2(["k-timithand-s0", "k-timithand-s1"]), src("drift", "TIMIT, hand labels, two seeds (range)"), "2")
    put("rd.kl.dict", rng2([f"k-neutral-cl11-s{s}" for s in range(3)]), src("drift", "British, dictionary labels, three seeds (range)"), "3")
    put("rd.kl.head", fixed(KL["k-head-cl11-s0"], 2), src("drift", "output layer trained alone"), "1")
    old = RD["check: drift-kl.json's value for the same runs"]
    assert all(abs(KL[r] - v) < 1e-3 for r, v in old.items() if KL.get(r) is not None), "readings.json's drift disagrees with drift-kl.json"
    if not min(KL["k-timithand-s0"], KL["k-timithand-s1"]) > max(KL["k-timitdict-s0"], KL["k-timitdict-s1"]):
        print("!! the text says the hand-label TIMIT fine-tunings moved further from the base than the dictionary-label ones")
    WP = RD["written at the 972 learners' errors (dictionary phone, phone heard)"]
    for name, short in (("base", "base"), ("fine-tuned", "ft"), ("residual after layer 4", "r4"), ("residual after layer 8", "r8"), ("residual after layer 12", "r12"),
                        ("residual after layer 16", "r16"), ("residual after layer 20", "r20"), ("residual after layer 24", "r24"), ("attention 9-16", "att")):
        put(f"rd.w.{short}", pct(WP[name]["dictionary phone"][0]), src("written", name, "dictionary phone"), "1")
        if name not in ("base", "fine-tuned"):
            put(f"rd.w.{short}-ft", points(WP[name]["dictionary phone, minus fine-tuned"]), src("written", name, "dictionary phone, minus fine-tuned"), "1")
            put(f"rd.w.{short}-base", points(WP[name]["dictionary phone, minus base"]), src("written", name, "dictionary phone, minus base"), "1")
    chk = RD["check: share of greedy strings identical to the cached ones"]
    put("rd.check", f"{pct(min(chk.values()))}", src("check", "share of greedy strings identical to the cached ones, smaller of base and fine-tuned"))
    # The share recovered by the patch, on the written measure: (ft - patched) / (ft - base).
    gap = WP["fine-tuned"]["dictionary phone"][0] - WP["base"]["dictionary phone"][0]
    for name, short in (("residual after layer 8", "r8"), ("residual after layer 16", "r16"), ("residual after layer 24", "r24"), ("attention 9-16", "att")):
        put(f"rd.wr.{short}", r2((WP["fine-tuned"]["dictionary phone"][0] - WP[name]["dictionary phone"][0]) / gap), src("written", name, "share of the bias removed, points over the fine-tuned - base gap"), "1")
else:
    print("!! results/readings.json is missing: run readings_eval.py through the GPU queue")

# ---- Two tests of the native-listener account (METHODOLOGY.md §4.80-4.81; src/eval/assimilation_eval.py -> assimilation.json, lexical.json) ----
LX = load("saa/lexical.json")
if LX is not None:
    src = lambda *k: "results/saa/lexical.json, " + " / ".join(k)
    N = LX["972 learners"]; D = N["delta (recognizer - base)"]
    put("lx.n.word", f"{N['errors']['word-forming']:,}".replace(",", r"\,"), src("972 learners", "errors", "word-forming"))
    put("lx.n.non", f"{N['errors']['non-word']:,}".replace(",", r"\,"), src("972 learners", "errors", "non-word"))
    for a, short in (("dictionary labels", "dict"), ("contradictions", "contra"), ("TIMIT, dictionary labels", "td"), ("TIMIT, hand labels", "th")):
        for k, kk in (("word-forming", "word"), ("non-word", "non"), ("non-word - word-forming", "diff")):
            put(f"lx.{short}.{kk}", points(D[a][k]), src("972 learners", "delta (recognizer - base)", a, k), "3" if short in ("dict", "contra") else "2")
    put("lx.l2a.dict.diff", points(LX["L2-ARCTIC (24)"]["delta (recognizer - base)"]["dictionary labels"]["non-word - word-forming"]),
        src("L2-ARCTIC (24)", "delta", "dictionary labels", "non-word - word-forming"), "3")
    SH = N["share where it writes the dictionary phone"]["base"]
    put("lx.base.word", pct(SH["word-forming"][0]), src("972 learners", "share", "base", "word-forming"))
    put("lx.base.non", pct(SH["non-word"][0]), src("972 learners", "share", "base", "non-word"))
    LD = LX["L2-ARCTIC (24)"]["delta (recognizer - base)"]
    put("lx.l2a.th.diff", points(LD["TIMIT, hand labels"]["non-word - word-forming"]), src("L2-ARCTIC (24)", "delta", "TIMIT, hand labels", "non-word - word-forming"), "2")
    if not below(LD["TIMIT, hand labels"]["non-word - word-forming"]):
        print("!! the text says the hand-label runs reverse the non-word effect on L2-ARCTIC")
    WP2 = LX.get("post hoc: non-word - word-forming within canonical-heard pairs")
    if WP2:
        w = WP2["972 learners, dictionary labels"]; s2 = lambda *k: src("post hoc: non-word - word-forming within canonical-heard pairs", "972 learners, dictionary labels", *k)
        put("lx.wp.pairs", str(w["pairs (in both classes)"]), s2("pairs (in both classes)"))
        put("lx.wp.n", f"{w['errors in those pairs']['word-forming'] + w['errors in those pairs']['non-word']:,}".replace(",", r"\,"), s2("errors in those pairs, both classes"))
        put("lx.wp.diff", points(w["delta, non-word - word-forming"]), s2("delta, non-word - word-forming"), "3")
        put("lx.wp.base.word", pct(w["base share, word-forming"][0]), s2("base share, word-forming"))
        put("lx.wp.base.non", pct(w["base share, non-word"][0]), s2("base share, non-word"))
        put("lx.wp.holds", "remains" if above(w["delta, non-word - word-forming"]) else "is not established" if not below(w["delta, non-word - word-forming"]) else "reverses",
            s2("delta, non-word - word-forming", "interval above zero / holding zero / below zero"))
    else:
        print("!! lexical.json has no post-hoc within-pairs reading yet")
    T = LX["SynthAnglish traps (counts only)"]["recognizers"]
    for a, short in (("dictionary labels", "dict"), ("base", "base")):
        for kind in ("context", "neutral"):
            per = list(T[a][kind]["expected phone written (per run)"].values())
            put(f"lx.sy.{short}.{kind}", f"{per[0]} of {T[a][kind]['changes']}" + ("" if len(set(per)) == 1 else " (first run)"), src("SynthAnglish traps", a, kind, "expected phone written"))
    for i, p in LX["predictions"].items():
        put(f"lx.p{i}", outcome(p["verdict"] == "holds"), src("predictions", i, "verdict"))
    if [p["verdict"] for p in LX["predictions"].values()] != ["holds", "holds"]:
        print("!! the text says both predictions of §4.81 hold:", [p["verdict"] for p in LX["predictions"].values()])
    if not all(above(D[a]["non-word - word-forming"]) for a in ("contradictions", "TIMIT, dictionary labels", "TIMIT, hand labels")):
        print("!! the text says every fine-tuning shows the non-word effect on the Archive learners, hand labels included")
    if not (D["contradictions"]["non-word - word-forming"][0] > D["dictionary labels"]["non-word - word-forming"][0]
            and D["TIMIT, dictionary labels"]["non-word - word-forming"][0] > D["dictionary labels"]["non-word - word-forming"][0]):
        print("!! the text says the effect is larger with contradictions and with TIMIT dictionary labels than with British dictionary labels")
    if not below(D["TIMIT, hand labels"]["word-forming"]):
        print("!! the text says hand labels lower the dictionary-phone share at word-forming errors")
AS = load("saa/assimilation.json")
if AS is not None:
    src = lambda *k: "results/saa/assimilation.json, " + " / ".join(k)
    N = AS["972 learners"]; D = N["delta (recognizer - base)"]
    put("as.n.eng", f"{N['errors']['English']:,}".replace(",", r"\,"), src("972 learners", "errors", "English"))
    put("as.n.non", f"{N['errors']['non-English']:,}".replace(",", r"\,"), src("972 learners", "errors", "non-English"))
    put("as.dict.diff", points(D["dictionary labels"]["non-English - English"]), src("972 learners", "delta", "dictionary labels", "non-English - English"), "3")
    put("as.dict.eng", points(D["dictionary labels"]["English"]), src("972 learners", "delta", "dictionary labels", "English"), "3")
    cnt = AS["heard phones, non-English (counts)"]["972 learners"]
    for ph, k in (("o", "o"), ("ɾ", "flap"), ("ʔ", "glottal")):
        put(f"as.n.{k}", f"{cnt[ph]:,}".replace(",", r"\,"), src("heard phones, non-English (counts)", "972 learners", ph))
    PH = AS["post hoc: non-English without o, oʊ, ɾ, ʔ"]["972 learners"]; key = "non-English without o, oʊ, ɾ, ʔ"
    put("as.ph.n", f"{PH['errors'][key]:,}".replace(",", r"\,"), src("post hoc", "errors", key))
    put("as.ph.dict.diff", points(PH["delta (recognizer - base)"]["dictionary labels"][key + " - English"]), src("post hoc", "delta", "dictionary labels", key + " - English"), "3")
    put("as.ph.dict.non", points(PH["delta (recognizer - base)"]["dictionary labels"][key]), src("post hoc", "delta", "dictionary labels", key), "3")
    put("as.ph.td.diff", points(PH["delta (recognizer - base)"]["TIMIT, dictionary labels"][key + " - English"]), src("post hoc", "delta", "TIMIT, dictionary labels", key + " - English"), "2")
    put("as.ph.base.non", pct(PH["share where it writes the dictionary phone"]["base"][key][0]), src("post hoc", "share", "base", key))
    put("as.ph.base.eng", pct(PH["share where it writes the dictionary phone"]["base"]["English"][0]), src("post hoc", "share", "base", "English"))
    put("as.p1", outcome(AS["predictions"]["1"]["verdict"] == "holds"), src("predictions", "1", "verdict"))
    put("as.p3", outcome(AS["predictions"]["3"]["verdict"] == "holds"), src("predictions", "3", "verdict"))
    if not below(PH["delta (recognizer - base)"]["dictionary labels"][key + " - English"]):
        print("!! the text says the post-hoc restricted non-English class reverses the ordering (interval below zero)")

# ---- values.tex, checks, NUMBERS.md ---------------------------------------------------------------------------------------------------
flags = P1["flags"]
(G / "values.tex").write_text("% Written by make_tables.py; do not edit.\n\\newif\\ifinterim\\interimfalse"
                              + "".join(f"\n\\newif\\if{k}\\{k}{str(v).lower()}" for k, v in flags.items()) + "\n"
                              + "".join(f"\\expandafter\\def\\csname val@{k}\\endcsname{{{v[0]}}}\n" for k, v in VALUES.items()), encoding="utf8")
tex = {f.name: re.sub(r"(?m)(?<!\\)%.*$", "", f.read_text(encoding="utf8")) for f in (paper / "main.tex", paper / "appendix.tex", paper / "overview.tex", *sorted(G.glob("*.tex"))) if f.exists() and f.name != "values.tex"}
used = sorted({k for t in tex.values() for k in re.findall(r"\\(?:val|pt)\{([^}]*)\}", t)})
unknown = [k for k in used if k not in VALUES and not k.startswith("tn.")]
assert not unknown, f"cited but defined by no result file: {unknown}"
pending = [k for k in used if k not in VALUES]
print("pending (tonight's files not there yet):", pending or "none")
clean = lambda s: s.replace("$", "").replace(r"\textbf{", "").replace("|", "/").replace("\\,", " ")
(paper / "NUMBERS.md").write_text(
    "# Where every number of the merged paper comes from\n\nWritten by `make_tables.py`; do not edit. `results/p1/` is a copy of `paper/results/`"
    " (the fine-tuning and second-opinion study), `results/mech/` of `paper_mech/results/` (the mechanism study); `results/saa/` holds\n"
    "copies of the bench's `precomputed/saa/` files of METHODOLOGY.md §4.72-4.79 (build.sh); `results/analyses.json` is written by\n"
    "`analyses_eval.py` on the GPU queue. Keys `mech.*` are the mechanism study's own; keys `tn.*` belong to §4.72-4.79 and print\n"
    "PENDING until their file exists. « Seeds »: training runs behind the number.\n\n"
    "## Values\n\n| Key | Value | Source | Seeds |\n|---|---|---|---|\n"
    + "\n".join(f"| `{k}` | {clean(VALUES[k][0]) if k in VALUES else 'PENDING'} | {VALUES[k][1].replace('|', '/') if k in VALUES else 'file not there yet'} | {VALUES[k][2] if k in VALUES else ''} |" for k in used)
    + "\n", encoding="utf8")
print(len(VALUES), "values,", len(used), "used,", len(pending), "pending")
