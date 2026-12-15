"""Every number of the paper, from the JSON files in paper_f1/results:
  f1-public.json    written by f1_public.py: every output scored under five rules from one decoding, on the CPU, with intervals
                    and paired differences over the same resamplings, the check against the released file and its variants,
                    padding, other alignments, corpus counts;
  f1-protocol.json  written by f1_protocol.py (METHODOLOGY.md §4.34): only the limits of the text-only output, chosen there;
  f1-revision.json, f1-speakers.json, f1-controls.json  written by the scripts of the same names in paper_f1 (see NUMBERS.md);
  f1-key.json       written by f1_key.py on the GPU: the key paired differences with 10 000 resamplings, Bonferroni intervals,
                    the insertion rate and two normalized expected costs over canonical places;
  reported.json     figures read in the papers cited.

Writes generated/values.tex (\\val{key}), the tables generated/tab-*.tex and NUMBERS.md. A prediction's outcome is computed
here from the numbers, never typed. Values are rounded once, from the six decimals of the result files.

Usage: python make_tables.py <paper folder>
"""
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

paper = Path(sys.argv[1])
R, G = paper / "results", paper / "generated"
G.mkdir(exist_ok=True)
VALUES = {}  # key -> (text, source)


def load(name):
    return json.loads((R / name).read_text(encoding="utf8"))


def put(key, text, source):
    assert key not in VALUES, key
    VALUES[key] = (text, source)


def fixed(x, digits=1):
    return str(Decimal(repr(x)).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP))


def pc(x, digits=1):
    return fixed(round(100 * x, 6), digits)


def signed(x, digits=1):
    return ("$+$" if x >= 0 else "$-$") + fixed(abs(x), digits)


def spc(x, digits=1):
    return signed(round(100 * x, 6), digits)


def dv(a, b):
    """A difference of two percentages as the reader can check it: of the two values rounded to one decimal."""
    q = lambda x: Decimal(repr(round(x, 6))).quantize(Decimal("0.1"), ROUND_HALF_UP)
    return float(q(a) - q(b))


def iv(v):
    return f"{pc(v[0])} [{pc(v[1])}, {pc(v[2])}]"


def div(v):
    return f"{spc(v[0])} [{spc(v[1])}, {spc(v[2])}]"


def auc_iv(v):
    return f"{signed(v[0], 3)} [{signed(v[1], 3)}, {signed(v[2], 3)}]"


Q = load("f1-public.json"); O, I, D, C, MAP, CO, PAD = Q["outputs"], Q["intervals"], Q["paired differences"], Q["check"], Q["mapping"], Q["corpus"], Q["padding"]
assert C["holds"], "the check failed: nothing of f1-public.json may be read"
OUT = {"rel": "released", "base": "base", "second": "base, second choice added", "rand1": "base, 1 random phones added", "rand2": "base, 2 random phones added",
       "rand4": "base, 4 random phones added", "copy": "canonical phones copied", "all": "all 39 phones at each place", "empty": "empty output",
       "text": "other learners' errors", "textl1": "other learners' errors, first language", "prior": "phone prior", "retr": "retrieval", "retrother": "retrieval, other sentences only"}
# Other public recognizers (METHODOLOGY.md §4.48, amendment of 2026-12-13 21:50); the last was trained on L2-ARCTIC and is never ranked.
OTH = {"tx": "vitouphy/wav2vec2-xls-r-300m-timit-phoneme", "txb": "jimregan/wav2vec2-xls-r-300m-phoneme-timit", "hup": "huper29/huper_recognizer", "koel": "KoelLabs/xlsr-english-01"}
OTH_NAME = {"base": "the base", "tx": "TIMIT recognizer A", "txb": "TIMIT recognizer B", "hup": "HuPER"}
RANKED = ("base", "tx", "txb", "hup")
OUT |= OTH
RULE = {"usual": "usual", "inter": "intermediate", "strict": "strict", "places": "places only", "heard": "heard phone"}
# One value per quantity: one random phone after each phone is the padding at p = 1 (same draws as the figure).
O = {**O, OUT["rand1"]: PAD["base"]["1.0"]}
FL = {"usual": "usual F1", "inter": "intermediate F1", "strict": "strict F1", "places": "places only F1", "heard": "heard phone F1", "der": "diagnosis error rate", "per": "phone error rate"}
for k, name in OUT.items():
    s = O[name]; src = "padding / base / 1.0" if k == "rand1" else f"outputs / {name}"  # the entry the value is read from
    for r, field in RULE.items():
        put(f"o.{k}.{r}", pc(s[field][0]), f"f1-public.json, {src} / {field} [0]")
    put(f"o.{k}.usual.p", pc(s["usual"][1], 2 if k == "all" else 1), f"f1-public.json, {src} / usual [1]")
    put(f"o.{k}.usual.r", pc(s["usual"][2]), f"f1-public.json, {src} / usual [2]")
    put(f"o.{k}.strict.p", pc(s["strict"][1], 2 if k == "all" else 1), f"f1-public.json, {src} / strict [1]")
    put(f"o.{k}.strict.r", pc(s["strict"][2]), f"f1-public.json, {src} / strict [2]")
    put(f"o.{k}.der", pc(s["diagnosis error rate"]), f"f1-public.json, {src} / diagnosis error rate")
    put(f"o.{k}.frr", pc(s["false rejection rate"]), f"f1-public.json, {src} / false rejection rate")
    put(f"o.{k}.per", pc(s["phone error rate"]), f"f1-public.json, {src} / phone error rate")
    for m, field in FL.items() if k != "rand1" else ():
        put(f"i.{k}.{m}", iv(I[name][field]), f"f1-public.json, intervals / {name} / {field}")
u = lambda k, r="usual": 100 * O[OUT[k]][RULE[r]][0]
put("rand1-base.usual", fixed(dv(u("rand1"), u("base"))), "f1-public.json, padding / base / 1.0 - outputs / base: usual F1")
put("rand1-base.heard", signed(dv(u("rand1", "heard"), u("base", "heard"))), "f1-public.json, padding / base / 1.0 - outputs / base: heard phone F1")
put("rand1-base.der", signed(dv(100 * O[OUT["rand1"]]["diagnosis error rate"], 100 * O[OUT["base"]]["diagnosis error rate"])), "f1-public.json, padding / base / 1.0 - outputs / base: diagnosis error rate")
put("rel.loss", fixed(dv(u("rel"), u("rel", "strict"))), "f1-public.json, outputs / released: usual - strict")
put("rel.loss.ins", fixed(dv(u("rel"), u("rel", "inter"))), "f1-public.json, outputs / released: usual - intermediate")
put("rel.loss.realign", fixed(dv(u("rel", "inter"), u("rel", "strict"))), "f1-public.json, outputs / released: intermediate - strict")
put("base.loss.ins", fixed(dv(u("base"), u("base", "inter"))), "f1-public.json, outputs / base: usual - intermediate")
put("base.loss.realign", fixed(dv(u("base", "inter"), u("base", "strict"))), "f1-public.json, outputs / base: intermediate - strict")
PAIRS = {"retr-rel": "retrieval - released", "rel-base": "released - base", "retr-base": "retrieval - base", "text-base": "other learners' errors - base",
         "text-prior": "other learners' errors - phone prior", "rel-text": "released - other learners' errors", "retr-retrother": "retrieval - retrieval, other sentences only"}
PAIRS |= {f"{k}-base": f"{hub} - base" for k, hub in OTH.items()}
for k, name in PAIRS.items():
    for m, field in FL.items():
        put(f"d.{k}.{m}", div(D[name][field]), f"f1-public.json, paired differences / {name} / {field}")
        put(f"d.{k}.{m}.v", spc(D[name][field][0]), f"f1-public.json, paired differences / {name} / {field} [0]")
        put(f"d.{k}.{m}.ci", f"[{spc(D[name][field][1])}, {spc(D[name][field][2])}]", f"f1-public.json, paired differences / {name} / {field} [1, 2]")
    put(f"d.{k}.usual.abs", fixed(round(abs(100 * D[name]["usual F1"][0]), 6)), f"f1-public.json, paired differences / {name} / usual F1 [0], absolute")
    put(f"d.{k}.strict.abs", fixed(round(abs(100 * D[name]["strict F1"][0]), 6)), f"f1-public.json, paired differences / {name} / strict F1 [0], absolute")
established = lambda name, field: D[name][field][1] > 0 or D[name][field][2] < 0
widths = [100 * (v[2] - v[1]) for n in I for f, v in I[n].items() if f.endswith("F1") and n in ("released", "base")]
put("width.min", fixed(round(min(widths), 6), 0), "f1-public.json, intervals: narrowest F1 interval of released and base (points)")
put("width.max", fixed(round(max(widths), 6), 0), "f1-public.json, intervals: widest F1 interval of released and base (points)")

# ---- Corpus ---------------------------------------------------------------------------------------------------------------------
put("files.all", str(CO["test files"]), "f1-public.json, corpus / test files")
put("files.seen", str(CO["test files whose sentence a training learner read"]), "f1-public.json, corpus / test files whose sentence a training learner read")
put("files.unseen", str(CO["test files"] - CO["test files whose sentence a training learner read"]), "f1-public.json, corpus: test files - those whose sentence a training learner read")
put("err.events", pc((CO["substitutions"] + CO["deletions"] + CO["insertions"]) / CO["events"]), "f1-public.json, corpus: (substitutions + deletions + insertions) / events")
put("err.canon", pc((CO["substitutions"] + CO["deletions"]) / CO["canonical phones"]), "f1-public.json, corpus: (substitutions + deletions) / canonical phones")
put("corpus.ins", str(CO["insertions"]), "f1-public.json, corpus / insertions")
put("corpus.del", str(CO["deletions"]), "f1-public.json, corpus / deletions")
put("corpus.sub", str(CO["substitutions"]), "f1-public.json, corpus / substitutions")

# ---- The counts behind each F1, and the empty output in closed form -------------------------------------------------------------------
# Under every rule TR + FA is the number of errors the annotators marked (E: substitutions, deletions and insertions; at canonical
# places only, without insertions, for places only), whatever the output. So the counts follow from the stored precision and
# recall: TR = R E, FA = E - TR, FR = TR (1/P - 1). Checked against f1_public.judged on the same outputs (2026-12-14).
S_, D_, I_, N_ = CO["substitutions"], CO["deletions"], CO["insertions"], CO["canonical phones"]; C_ = N_ - S_ - D_
ERR = {r: S_ + D_ + (0 if r == "places only" else I_) for r in RULE.values()}


def counts(s, r):
    """(TR, FR, FA) of one output under rule r, from its stored F1, precision and recall."""
    f, p, rec = s[r]; tr = rec * ERR[r]
    return tr, (tr / p - tr if p else float("nan")), ERR[r] - tr


for n in (OUT[k] for k in ("rel", "base", "retr", "empty", "text", "prior", *OTH)):
    for r in RULE.values():
        tr, fr, fa = counts(O[n], r)
        assert abs(tr - round(tr)) < 0.05 and abs(fr - round(fr)) < 0.5, (n, r, tr, fr)  # whole counts: the identity holds
        assert abs(2 * tr / (2 * tr + fr + fa) - O[n][r][0]) < 2e-5, (n, r)
# The empty output: TR = S + D, FR = C (canonical phones said correctly), FA = I; the heard-phone rule credits only deletions.
EMPTY = {"usual": 2 * (S_ + D_) / (2 * (S_ + D_) + C_ + I_), "intermediate": 2 * (S_ + D_) / (2 * (S_ + D_) + C_ + I_), "strict": 2 * (S_ + D_) / (2 * (S_ + D_) + C_ + I_),
         "places only": 2 * (S_ + D_) / (2 * (S_ + D_) + C_), "heard phone": 2 * D_ / (2 * D_ + C_ + S_ + I_)}
for r, v in EMPTY.items():
    assert abs(O[OUT["empty"]][r][0] - v) < 1e-6, f"!! the empty output's {r} F1 is not the closed form"
put("corpus.canonical", f"{N_:,}".replace(",", r"\,"), "f1-public.json, corpus / canonical phones")
put("corpus.correct", f"{C_:,}".replace(",", r"\,"), "f1-public.json, corpus: canonical phones - substitutions - deletions")
put("corpus.heard", f"{CO['events'] - D_:,}".replace(",", r"\,"), "f1-public.json, corpus: events - deletions (phones heard)")
put("corpus.errors", f"{ERR['usual']:,}".replace(",", r"\,"), "f1-public.json, corpus: substitutions + deletions + insertions")
# Proposition 3: all symbols at every canonical position, each perceived phone paired with an identical symbol: TR = S + I, FA = D, FR = 0.
BOUND = 2 * (S_ + I_) / (2 * (S_ + I_) + D_)
put("bound.all", pc(BOUND), "f1-public.json, corpus: 2(S + I) / (2(S + I) + D)")
put("ratio.he", fixed(round((CO["events"] - D_) / (S_ + D_ + I_), 6)), "f1-public.json, corpus: perceived phones / errors")
put("ratio.he.half", fixed(round((CO["events"] - D_) / (2 * (S_ + D_ + I_)), 6)), "f1-public.json, corpus: perceived phones / (2 errors)")
assert abs(BOUND - O[OUT["all"]]["usual"][0]) < 0.005, "the text says the measured F1 of all 39 phones is close to the closed form"
put("corpus.errors.places",f"{ERR['places only']:,}".replace(",", r"\,"), "f1-public.json, corpus: substitutions + deletions")
# Counting added phones: F1 = 2TR / (2TR + FR + FA), and the intermediate rule adds A false rejections, so 1/F1 grows by A / (2 TR).
for k in ("rel", "retr"):
    tr, fr, _ = counts(O[OUT[k]], "usual"); added = counts(O[OUT[k]], "intermediate")[1] - fr
    assert abs(1 / O[OUT[k]]["intermediate"][0] - 1 / O[OUT[k]]["usual"][0] - added / (2 * tr)) < 1e-4, k
    put(f"{k}.added", f"{round(added):,}".replace(",", r"\,"), f"f1-public.json, outputs / {OUT[k]}: FR intermediate - FR usual, FR = TR (1/P - 1), TR = R E")
    put(f"{k}.tr", f"{round(tr):,}".replace(",", r"\,"), f"f1-public.json, outputs / {OUT[k]} / usual: TR = recall x (substitutions + deletions + insertions)")
    put(f"{k}.added.ratio", fixed(round(added / (2 * tr), 6), 2), f"f1-public.json, outputs / {OUT[k]}: A / (2 TR) = 1/intermediate F1 - 1/usual F1")

# ---- After review: added phones at deleted places, and further paired differences (f1-revision.json, f1_revision.py) -----------------
RV = load("f1-revision.json"); AP, RD = RV["added phones"], RV["paired differences"]
for k in ("rel", "retr", "base"):
    a = AP[OUT[k]]
    assert abs(a["intermediate F1"] - O[OUT[k]]["intermediate"][0]) < 1e-6 and a["A"] == round(counts(O[OUT[k]], "intermediate")[1] - counts(O[OUT[k]], "usual")[1]), k
    src = f"f1-revision.json, added phones / {OUT[k]}"
    put(f"{k}.added.del", f"{a['A at deleted canonical places']:,}".replace(",", r"\,"), src + " / A at deleted canonical places")
    put(f"{k}.added.delcanon", f"{a['of which the deleted canonical phone']:,}".replace(",", r"\,"), src + " / of which the deleted canonical phone")
    put(f"{k}.added.rest", f"{a['A, the rest']:,}".replace(",", r"\,"), src + " / A, the rest")
    put(f"o.{k}.inter.add", pc(a["intermediate F1, the rest only"]), src + " / intermediate F1, the rest only")
    put(f"{k}.loss.add", fixed(dv(u(k), 100 * a["intermediate F1, the rest only"])), src + ": usual F1 - intermediate F1 counting the rest only")
for k in ("rel",):  # the share of the usual-to-strict loss that the added phones themselves explain, as defined and additions only
    loss = dv(u(k), u(k, "strict"))
    put(f"{k}.share.ins", fixed(round(100 * dv(u(k), u(k, "inter")) / loss, 6), 0), "f1-public.json, outputs / released: (usual - intermediate) / (usual - strict), %")
    put(f"{k}.share.add", fixed(round(100 * dv(u(k), 100 * AP[OUT[k]]["intermediate F1, the rest only"]) / loss, 6), 0), "f1-revision.json and f1-public.json: (usual - intermediate, the rest only) / (usual - strict), %")
RVP = {"prior-base": "phone prior - base", "rand1-base": "base, 1 random phone after each phone - base", "rand2-base": "base, 2 random phones added - base",
       "rand4-base": "base, 4 random phones added - base", "relpad-rel": "released, 1 random phone after each phone - released",
       "txb-tx": f"{OTH['txb']} - {OTH['tx']}", "txb-hup": f"{OTH['txb']} - {OTH['hup']}"}
RVP |= {f"{k}pad-{k}": f"{h}, 1 random phone after each phone - {h}" for k, h in OTH.items()}
for k, name in RVP.items():
    for m, field in FL.items():
        put(f"d.{k}.{m}", div(RD[name][field]), f"f1-revision.json, paired differences / {name} / {field}")
        put(f"d.{k}.{m}.ci", f"[{spc(RD[name][field][1])}, {spc(RD[name][field][2])}]", f"f1-revision.json, paired differences / {name} / {field} [1, 2]")
sig = lambda name, field: RD[name][field][1] > 0 or RD[name][field][2] < 0
# The padded base of the tables is the padding at p = 1 of f1-public.json, and so are these differences (same draws).
assert abs(100 * RD[RVP["rand1-base"]]["usual F1"][0] - (u("rand1") - u("base"))) < 1e-6

# ---- The check --------------------------------------------------------------------------------------------------------------------
put("check.pub.usual", pc(C["published"]["insertions not counted"], 2), "f1-public.json, check / published / insertions not counted")
put("check.pub.strict", pc(C["published"]["insertions counted"], 2), "f1-public.json, check / published / insertions counted")
put("check.ours.usual", pc(C["ours"]["insertions not counted"], 2), "f1-public.json, check / ours / insertions not counted")
put("check.ours.strict", pc(C["ours"]["insertions counted"], 2), "f1-public.json, check / ours / insertions counted")
gap = lambda v, k: pc(abs(v[k] - C["published"][k]), 2)
put("check.gap.usual", gap(C["ours"], "insertions not counted"), "f1-public.json, check: |ours - published|, insertions not counted")
put("check.gap.strict", gap(C["ours"], "insertions counted"), "f1-public.json, check: |ours - published|, insertions counted")
CV = {"gap": "ties resolved by a gap", "ed": "plain edit distance, ties by pairing", "edgap": "plain edit distance, ties by a gap",
      "same": "files whose reference sequences are the same in both copies", "theirs": "the file's own reference pairs"}
for k, name in CV.items():
    put(f"cv.{k}.usual", pc(C["variants"][name]["insertions not counted"], 2), f"f1-public.json, check / variants / {name} / insertions not counted")
    put(f"cv.{k}.strict", pc(C["variants"][name]["insertions counted"], 2), f"f1-public.json, check / variants / {name} / insertions counted")
put("cv.same.files", str(C["variants"][CV["same"]]["files"]), "f1-public.json, check / variants / same / files")
put("map.files", str(MAP["files"][0]), "f1-public.json, mapping / files [0]")
put("map.heard", str(len(MAP["heard phones differ"])), "f1-public.json, mapping / heard phones differ (count)")
put("map.canonical", str(len(MAP["canonical phones differ"])), "f1-public.json, mapping / canonical phones differ (count)")
put("map.differ", str(len(set(MAP["heard phones differ"]) | set(MAP["canonical phones differ"]))), "f1-public.json, mapping: files where either sequence differs")
put("source.commit", Q["source"]["url"].split("/resolve/")[1][:8], "f1-public.json, source / url (commit)")

# ---- Padding, alignments, limits -----------------------------------------------------------------------------------------------------
PADS = list(PAD["released"])
for s in ("released", "base"):
    for p in PADS:
        for r, field in RULE.items():
            put(f"pad.{s}.{p}.{r}", pc(PAD[s][p][field][0]), f"f1-public.json, padding / {s} / {p} / {field} [0]")
        put(f"pad.{s}.{p}.per", pc(PAD[s][p]["phone error rate"]), f"f1-public.json, padding / {s} / {p} / phone error rate")
pv = lambda s, p, r: 100 * PAD[s][p][r][0]
for s, k in (("released", "rel"), ("base", "base"), *((hub, k) for k, hub in OTH.items())):
    put(f"{k}.pad.usual", signed(dv(pv(s, "1.0", "usual"), pv(s, "0", "usual"))), f"f1-public.json, padding / {s}: usual at 1.0 - at 0")
    put(f"{k}.pad.strict", signed(dv(pv(s, "1.0", "strict"), pv(s, "0", "strict"))), f"f1-public.json, padding / {s}: strict at 1.0 - at 0")
    put(f"{k}.pad.heard", signed(dv(pv(s, "1.0", "heard phone"), pv(s, "0", "heard phone"))), f"f1-public.json, padding / {s}: heard phone at 1.0 - at 0")
A = Q["alignments"]; ANAMES = list(A); ALIGN_OUT = {"released": "rel", "base": "base", "base, second choice added": "second", "other learners' errors": "text", "retrieval": "retr", "retrieval, other sentences only": "retrother"}
for i, v in enumerate(ANAMES):
    for n, k in ALIGN_OUT.items():
        put(f"align.{k}.{i}", pc(A[v][n]), f"f1-public.json, alignments / {v} / {n}")
put("align.maxgap", pc(max(abs(A[v][n] - O[n]["usual"][0]) for v in A for n in A[v])), "f1-public.json, largest |usual F1 under another alignment - usual F1|")
LIM = load("f1-protocol.json")["limits"]
put("limit.plain", f"{LIM[0][1]:g}", "f1-protocol.json, limits [0] [1]"); put("limit.l1", f"{LIM[1][1]:g}", "f1-protocol.json, limits [1] [1]"); put("limit.l1.weight", f"{LIM[1][0]:g}", "f1-protocol.json, limits [1] [0]")
put("limit.prior", f"{Q['phone prior']['limit']:g}", "f1-public.json, phone prior / limit")


# ---- Literature ------------------------------------------------------------------------------------------------------------------
for k, v in load("reported.json")["literature"].items():
    put(k, v["value"], "reported.json: " + v["source"])

# ---- Expectations recorded before the measurement (outcomes computed) ---------------------------------------------------------------
# Each outcome is read twice: on the point estimate, and on the 95 % interval (percentile for a level, paired for a difference). "held"
# only when the interval supports the expectation too; "point estimate only" when the point does and the interval does not.
OUTCOME = {(True, True): "held", (True, False): "point estimate only", (False, False): r"\textbf{failed}", (False, True): r"\textbf{failed}"}
lo = lambda k, r="usual": 100 * I[OUT[k]][f"{RULE[r]} F1"][1]
hi = lambda k, r="usual": 100 * I[OUT[k]][f"{RULE[r]} F1"][2]
rd = lambda k, f="usual F1": [100 * x for x in RD[RVP[k]][f]]
pd_ = lambda name, f="usual F1": [100 * x for x in D[name][f]]
pred = {"pred.all": (u("all") > 80, lo("all") > 80), "pred.text": (u("text") > 30, lo("text") > 30),
        "pred.rand": (all(u(k) > u("base") for k in ("rand1", "rand2", "rand4")), all(rd(f"{k}-base")[1] > 0 for k in ("rand1", "rand2", "rand4"))),
        "pred.retr.strict": (u("retr", "strict") < 50, hi("retr", "strict") < 50),
        "pred.retr.other": (u("retr") - u("retrother") >= 3, pd_("retrieval - retrieval, other sentences only")[1] >= 3),
        "pred.pad": (pv("released", "1.0", "usual") - pv("released", "0", "usual") >= 3 and pv("released", "1.0", "strict") < pv("released", "0", "strict"),
                     rd("relpad-rel")[1] >= 3 and rd("relpad-rel", "strict F1")[2] < 0)}
# Amendment of 2026-12-13 21:50: (a) one random phone per phone raises the usual F1 and lowers the strict F1 of each other recognizer;
# (b) the recognizers never trained on L2-ARCTIC are ordered differently by the usual and the strict rule for at least one pair.
pred["pred.oth.pad"] = (all(pv(h, "1.0", "usual") > pv(h, "0", "usual") and pv(h, "1.0", "strict") < pv(h, "0", "strict") for h in OTH.values()),
                        all(rd(f"{k}pad-{k}")[1] > 0 and rd(f"{k}pad-{k}", "strict F1")[2] < 0 for k in OTH))
FLIPS = [(a, b) for i, a in enumerate(RANKED) for b in RANKED[i + 1:] if (u(a) - u(b)) * (u(a, "strict") - u(b, "strict")) < 0]
# Paired differences of the three pairs ordered differently: both must be established, with opposite signs, for the interval to support it.
neg = lambda v: [-v[0], -v[2], -v[1]]  # a - b from b - a: the bounds swap
FLIPD = {("base", "txb"): [neg(pd_(f"{OTH['txb']} - base", f)) for f in ("usual F1", "strict F1")],
         ("tx", "txb"): [neg(rd("txb-tx", f)) for f in ("usual F1", "strict F1")], ("txb", "hup"): [rd("txb-hup", f) for f in ("usual F1", "strict F1")]}
assert set(FLIPD) == set(FLIPS), FLIPS
flip_ok = lambda us, st: (us[1] > 0 and st[2] < 0) or (us[2] < 0 and st[1] > 0)
FLIPS_CI = [p for p in FLIPS if flip_ok(*FLIPD[p])]
pred["pred.oth.order"] = (bool(FLIPS), bool(FLIPS_CI))
put("oth.flips.ci", "; ".join(f"{OTH_NAME[a]} and {OTH_NAME[b]}" for a, b in FLIPS_CI) or "no pair", "f1-public.json and f1-revision.json: pairs ordered differently with both paired differences established")
put("oth.flips.ci.n", str(len(FLIPS_CI)), "count of such pairs")
put("oth.flips", "; ".join(f"{OTH_NAME[a]} and {OTH_NAME[b]}" for a, b in FLIPS) or "no pair", "f1-public.json, outputs: pairs of recognizers whose usual and strict F1s are ordered differently")
put("oth.flips.n", str(len(FLIPS)), "count of such pairs")
OR = Q["other recognizers"]
gain = [dv(pv(h, "1.0", "usual"), pv(h, "0", "usual")) for h in OTH.values()]; fall = [dv(pv(h, "0", "strict"), pv(h, "1.0", "strict")) for h in OTH.values()]
put("oth.pad.usual.min", fixed(min(gain)), "f1-public.json, padding / other recognizers: smallest usual at 1.0 - at 0")
put("oth.pad.usual.max", fixed(max(gain)), "f1-public.json, padding / other recognizers: largest usual at 1.0 - at 0")
put("oth.pad.strict.min", fixed(min(fall)), "f1-public.json, padding / other recognizers: smallest strict at 0 - at 1.0")
put("oth.pad.strict.max", fixed(max(fall)), "f1-public.json, padding / other recognizers: largest strict at 0 - at 1.0")
assert all(OR[h]["files read"] == {"l2a-test": CO["test files"]} for h in OTH.values()), "every recognizer must be read from the 900 files decoded for this paper"
# ---- The referee's controls (f1-controls.json, f1_controls.py on the GPU, METHODOLOGY.md §4.64): strict with diagnosis, MCC over
# canonical places, and the annotation degraded by known amounts -------------------------------------------------------------------
FC = load("f1-controls.json"); FO, FD = FC["outputs"], FC["paired differences"]
CNAME = {**{k: v for k, v in OUT.items() if k not in ("rand1",)}, "rand1": "base, 1 random phone after each phone"}
SD, MCC = "strict with diagnosis F1", "MCC over places"
mcc_s = lambda x: ("$-$" if x < 0 else "") + fixed(abs(round(x, 6)), 2)
for k, name in CNAME.items():
    assert abs(FO[name]["strict F1"][0] - O[OUT[k]]["strict"][0]) < 1e-6, k  # the same output as in f1-public.json
    put(f"o.{k}.sd", pc(FO[name][SD][0]), f"f1-controls.json, outputs / {name} / {SD} [0]")
    put(f"i.{k}.sd", iv(FO[name][SD]), f"f1-controls.json, outputs / {name} / {SD}")
    put(f"o.{k}.mcc", mcc_s(FO[name][MCC][0]), f"f1-controls.json, outputs / {name} / {MCC} [0]")
    put(f"i.{k}.mcc", f"{mcc_s(FO[name][MCC][0])} [{mcc_s(FO[name][MCC][1])}, {mcc_s(FO[name][MCC][2])}]", f"f1-controls.json, outputs / {name} / {MCC}")
put("o.all.mcc.3", ("$-$" if FO[OUT["all"]][MCC][0] < 0 else "") + fixed(abs(FO[OUT["all"]][MCC][0]), 3), f"f1-controls.json, outputs / {OUT['all']} / {MCC} [0], three decimals")
FPAIRS = {"retr-rel": "retrieval - released", "rel-base": "released - base", "rel-text": "released - other learners' errors", "retr-base": "retrieval - base",
          "text-base": "other learners' errors - base", "rand1-base": "base, 1 random phone after each phone - base", "rand2-base": "base, 2 random phones added - base",
          "rand4-base": "base, 4 random phones added - base", "relpad-rel": "released, 1 random phone after each phone - released"}
mdiv = lambda v: f"{mcc_sgn(v[0])} [{mcc_sgn(v[1])}, {mcc_sgn(v[2])}]"
mcc_sgn = lambda x: ("$-$" if x < 0 else "$+$") + fixed(abs(round(x, 6)), 2)
for k, name in FPAIRS.items():
    put(f"c.{k}.sd", div(FD[name][SD]), f"f1-controls.json, paired differences / {name} / {SD}")
    put(f"c.{k}.mcc", mdiv(FD[name][MCC]), f"f1-controls.json, paired differences / {name} / {MCC}")
DG = FC["degradation"]; KINDS = ("substitutions", "insertions", "deletions"); ORACLE = "oracle (annotators' heard phones)"
DRULES = {"usual": "usual F1", "inter": "intermediate F1", "strict": "strict F1", "places": "places only F1", "heard": "heard phone F1", "sd": SD, "mcc": MCC}
lvl = lambda kind, r: ORACLE if r == 0 else f"oracle, {kind} {r}"
for r, f in DRULES.items():
    put(f"dg.oracle.{r}", mcc_s(FO[ORACLE][f][0]) if r == "mcc" else pc(FO[ORACLE][f][0]), f"f1-controls.json, outputs / {ORACLE} / {f} [0]")
    for kind in KINDS:
        for rate in DG[kind]["rates"][1:]:
            v = FO[lvl(kind, rate)][f][0]
            put(f"dg.{kind[:3]}.{rate:g}.{r}", mcc_s(v) if r == "mcc" else pc(v), f"f1-controls.json, outputs / {lvl(kind, rate)} / {f} [0]")
        top = DG[kind]["level - oracle"][lvl(kind, 0.4)][f]
        put(f"dg.{kind[:3]}.drop.{r}", mdiv(top) if r == "mcc" else div(top), f"f1-controls.json, degradation / {kind} / level - oracle / 0.4 / {f}")
for k, name in (("oracle", ORACLE), ("dsub", lvl("substitutions", 0.4)), ("dins", lvl("insertions", 0.4)), ("ddel", lvl("deletions", 0.4))):  # rows of the main table
    for r, f in (("usual", "usual F1"), ("inter", "intermediate F1"), ("strict", "strict F1"), ("places", "places only F1"), ("heard", "heard phone F1"), ("sd", SD),
                 ("der", "diagnosis error rate"), ("per", "phone error rate")):
        put(f"o.{k}.{r}", pc(FO[name][f][0]), f"f1-controls.json, outputs / {name} / {f} [0]")
    put(f"o.{k}.mcc", mcc_s(FO[name][MCC][0]), f"f1-controls.json, outputs / {name} / {MCC} [0]")
falls = lambda kind, f: (all(a < b for a, b in zip(*(lambda p: (p[1:], p))([FO[lvl(kind, r)][f][0] for r in DG[kind]["rates"]]))),
                         DG[kind]["level - oracle"][lvl(kind, 0.4)][f][2] < 0)
MONO = {(kind, r): falls(kind, f) for kind in KINDS for r, f in DRULES.items()}
KWORD = {"substitutions": "subst.", "insertions": "ins.", "deletions": "del."}
for r in DRULES:
    put(f"dg.mono.{r}", ", ".join(KWORD[kind] for kind in KINDS if all(MONO[kind, r])) or "none", "f1-controls.json: the kinds of degradation under which it falls at every level (points) with the 0.4 - oracle interval below zero")
pt = lambda name, f: 100 * FO[name][f][0]
ins_gap = lambda f: max(abs(pt(lvl("insertions", r), f) - pt(ORACLE, f)) for r in RATES_)
RATES_ = DG["insertions"]["rates"][1:]
put("dg.ins.heard.max", fixed(round(ins_gap("heard phone F1"), 6)), "f1-controls.json: largest |level - oracle| of the heard-phone F1 under insertions (points)")
put("dg.ins.places.max", fixed(round(ins_gap("places only F1"), 6)), "f1-controls.json: largest |level - oracle| of the places-only F1 under insertions (points)")
put("dg.ins.usual.max", fixed(round(ins_gap("usual F1"), 6)), "f1-controls.json: largest |level - oracle| of the usual F1 under insertions (points)")
put("dg.err", str(FC["corpus"]["ERR tokens in the oracle"]), "f1-controls.json, corpus / ERR tokens in the oracle")
# §4.64's expectations, read as the others are (point, interval)
o100 = lambda f: FO[ORACLE][f][0] > 1 - 1e-9
pred["pred.c1"] = (all(o100(f) for f in ("usual F1", "intermediate F1", "heard phone F1")) and FO[ORACLE]["strict F1"][0] >= 0.95 and FO[ORACLE][SD][0] >= 0.95 and FO[ORACLE]["places only F1"][0] >= 0.97,
                   all(o100(f) for f in ("usual F1", "intermediate F1", "heard phone F1")) and FO[ORACLE]["strict F1"][1] >= 0.95 and FO[ORACLE][SD][1] >= 0.95 and FO[ORACLE]["places only F1"][1] >= 0.97)
SIX = [f for r, f in DRULES.items() if r != "mcc"]
pred["pred.c2"] = tuple(all(MONO[kind, r][i] for kind in ("substitutions", "deletions") for r in DRULES if r != "mcc") for i in (0, 1))
fall20 = lambda f: (pt(ORACLE, f) - pt(lvl("insertions", 0.4), f) > 20, 100 * DG["insertions"]["level - oracle"][lvl("insertions", 0.4)][f][2] < -20)
within = lambda f, d: (ins_gap(f) <= d, all(-d <= 100 * x <= d for r in RATES_ for x in DG["insertions"]["level - oracle"][lvl("insertions", r)][f][1:]))
c3 = [MONO["insertions", r] for r in ("inter", "strict", "sd")] + [fall20(f) for f in ("intermediate F1", "strict F1", SD)] + [within("usual F1", 1), within("heard phone F1", 1), within("places only F1", 3)]
pred["pred.c3"] = tuple(all(x[i] for x in c3) for i in (0, 1))
loss = lambda f, r: pt(ORACLE, f) - pt(lvl("substitutions", r), f)
c4 = all(loss("usual F1", r) < loss("heard phone F1", r) and loss("strict F1", r) < loss(SD, r) for r in DG["substitutions"]["rates"][1:])
pred["pred.c4"] = (c4, c4)  # a comparison of two rules on the same output: read on the point estimates (no paired interval was computed)
pred["pred.c5"] = (all(FD[FPAIRS[k]][SD][0] < 0 for k in ("rand1-base", "rand2-base", "rand4-base")) and round(100 * FO[OUT["all"]][SD][0], 1) == 0,
                   all(FD[FPAIRS[k]][SD][2] < 0 for k in ("rand1-base", "rand2-base", "rand4-base")) and round(100 * FO[OUT["all"]][SD][2], 1) == 0)
pred["pred.c6"] = (FD[FPAIRS["retr-rel"]][SD][0] < 0 and FD[FPAIRS["rel-base"]][SD][0] > 0 and FD[FPAIRS["rel-text"]][SD][0] > 0,
                   FD[FPAIRS["retr-rel"]][SD][2] < 0 and FD[FPAIRS["rel-base"]][SD][1] > 0 and FD[FPAIRS["rel-text"]][SD][1] > 0)
zero2 = lambda x: abs(round(x, 2)) < 0.005  # 0 at the two decimals MCC is reported with
pred["pred.c7"] = (zero2(FO[OUT["empty"]][MCC][0]) and zero2(FO[OUT["all"]][MCC][0]) and all(FD[FPAIRS[k]][MCC][0] < 0 for k in ("rand1-base", "rand2-base", "rand4-base")),
                   zero2(FO[OUT["empty"]][MCC][0]) and zero2(FO[OUT["all"]][MCC][0]) and all(FD[FPAIRS[k]][MCC][2] < 0 for k in ("rand1-base", "rand2-base", "rand4-base")))
pred["pred.c8"] = tuple(all(MONO[kind, "mcc"][i] for kind in ("substitutions", "deletions")) and not all(MONO["insertions", "mcc"]) for i in (0, 1))
for k, ok in pred.items():
    put(k, OUTCOME[ok], "computed from the values of the expectations table and their 95 % intervals")
put("pred.failed", str(sum(not v[0] for v in pred.values())), "count of failed expectations"); put("pred.n", str(len(pred)), "count of expectations")
put("pred.point", str(sum(v[0] and not v[1] for v in pred.values())), "count of expectations held by the point estimate only")
put("pred.held", str(sum(v[0] and v[1] for v in pred.values())), "count of expectations held with their interval")
# What the text says about each paired difference; the build stops if the numbers no longer say it.
F1S = ("usual F1", "intermediate F1", "strict F1", "places only F1", "heard phone F1")
CLAIMS = [("retrieval - released", "usual F1", True), ("retrieval - released", "strict F1", True), ("retrieval - released", "places only F1", True),
          ("retrieval - released", "heard phone F1", False), ("released - base", "places only F1", True), ("released - base", "strict F1", False),
          ("released - other learners' errors", "strict F1", False), ("released - other learners' errors", "usual F1", True), ("retrieval - retrieval, other sentences only", "usual F1", True),
          ("released - other learners' errors", "intermediate F1", True)]
CLAIMS += [(n, f, False) for n in ("other learners' errors - phone prior", "other learners' errors - base") for f in F1S]
CLAIMS += [(f"{OTH[k]} - base", f, False) for k in ("tx", "hup") for f in ("usual F1", "strict F1")]
CLAIMS += [(f"{OTH['txb']} - base", "usual F1", True), (f"{OTH['txb']} - base", "strict F1", False)]
CLAIMS += [(f"{OTH['koel']} - base", f, True) for f in F1S]
for name, f, ok in CLAIMS:
    assert established(name, f) == ok, f"!! the text says {name}, {f} is {'' if ok else 'not '}established"
RCLAIMS = [("prior-base", f, False) for f in F1S] + [("rand1-base", "heard phone F1", False), ("rand1-base", "strict F1", True), ("rand1-base", "intermediate F1", True),
           ("rand1-base", "places only F1", True), ("relpad-rel", "heard phone F1", False), ("txb-tx", "usual F1", True), ("txb-tx", "strict F1", True),
           ("txb-hup", "usual F1", True), ("txb-hup", "strict F1", False), ("rand4-base", "heard phone F1", True)]
for k, f, ok in RCLAIMS:
    assert sig(RVP[k], f) == ok, f"!! the text says {k}, {f} is {'' if ok else 'not '}established"

assert not MONO["insertions", "usual"][0], "the text says the usual F1 does not fall at every rate of insertions"

# ---- The key differences with 10 000 resamplings (f1-key.json, f1_key.py on the GPU, third review) ---------------------------------
KY = load("f1-key.json"); KO, KD, KB = KY["outputs"], KY["paired differences"], KY["paired differences, Bonferroni"]
assert KY["draws"] == 10000
KM = {"usual": "usual F1", "heard": "heard phone F1", "places": "places only F1", "strict": "strict F1", "sd": "strict with diagnosis F1",
      "mcc": "MCC over places", "necb": "NEC_b over places", "nec2": "NEC_2 over places", "ins": "insertion rate", "per": "phone error rate"}
UNIT = lambda m: m in ("mcc", "necb", "nec2")  # read in hundredths, not in points
KOUT = {"rel": "released", "base": "base", "all": OUT["all"], "empty": OUT["empty"], "text": OUT["text"], "prior": OUT["prior"], "retr": OUT["retr"],
        "retrother": OUT["retrother"], "txb": OTH["txb"], "tx": OTH["tx"], "oracle": ORACLE, "rand4": OUT["rand4"],
        "rand1": "base, 1 random phone after each phone", "relpad": "released, 1 random phone after each phone"}
for k, name in KOUT.items():
    for m, f in KM.items():
        v = KO[name][f]
        if k in CNAME and m in ("usual", "heard", "places", "strict", "sd", "mcc") and k != "rand1":  # the same output as in f1-controls.json
            assert abs(v[0] - FO[CNAME[k]][f][0]) < 1.5e-6, (k, m)
        txt = (f"{mcc_s(v[0])} [{mcc_s(v[1])}, {mcc_s(v[2])}]" if UNIT(m) else iv(v))
        put(f"ko.{k}.{m}", txt, f"f1-key.json, outputs / {name} / {f}")
        put(f"ko.{k}.{m}.v", mcc_s(v[0]) if UNIT(m) else pc(v[0]), f"f1-key.json, outputs / {name} / {f} [0]")
KPAIRS = {"rand1-base": "base, 1 random phone after each phone - base", "rand4-base": "base, 4 random phones added - base",
          "relpad-rel": "released, 1 random phone after each phone - released", "rel-text": "released - other learners' errors",
          "rel-prior": "released - phone prior", "base-text": "base - other learners' errors", "base-prior": "base - phone prior",
          "retr-rel": "retrieval - released", "rel-base": "released - base", "retr-retrother": "retrieval - retrieval, other sentences only",
          "txb-tx": f"{OTH['txb']} - {OTH['tx']}", "all-empty": "all 39 phones at each place - empty output"}
ex0 = lambda v: v[1] > 0 or v[2] < 0  # an interval that excludes zero
for k, name in KPAIRS.items():
    for m, f in KM.items():
        v, b = KD[name][f], KB[name][f]
        txt = mdiv(v) if UNIT(m) else div(v)
        put(f"k.{k}.{m}", txt, f"f1-key.json, paired differences / {name} / {f}")
        put(f"k.{k}.{m}.v", mcc_sgn(v[0]) if UNIT(m) else spc(v[0]), f"f1-key.json, paired differences / {name} / {f} [0]")
        put(f"k.{k}.{m}.ci", f"[{', '.join(mcc_sgn(x) if UNIT(m) else spc(x) for x in v[1:])}]", f"f1-key.json, paired differences / {name} / {f} [1, 2]")
        put(f"k.{k}.{m}.bf", f"[{', '.join(mcc_sgn(x) if UNIT(m) else spc(x) for x in b[1:])}]", f"f1-key.json, paired differences, Bonferroni / {name} / {f} [1, 2]")
        # a table cell: the 95 % interval, starred when the Bonferroni interval excludes zero too
        put(f"k.{k}.{m}.cell", txt + (r"$^{*}$" if ex0(b) else ""), f"f1-key.json, paired differences (and Bonferroni) / {name} / {f}")
# One rule for "established": the paired 95 % interval excludes zero AND the difference has the same sign for each of the six test
# speakers (f1-anatomy.json, by speaker). The Bonferroni intervals are not used: their tails rest on a handful of the 10 000 draws.
SPK_ANAT = load("f1-anatomy.json"); SPK_BY, SPK_LIST = SPK_ANAT["by speaker"], SPK_ANAT["speakers"]
SPK_OF = {"rand1-base": ("base, p=1", "base"), "rand4-base": ("base, 4 phones", "base"), "relpad-rel": ("released, p=1", "released"),
          "rel-text": ("released", "other learners' errors"), "rel-prior": ("released", "phone prior"), "base-text": ("base", "other learners' errors"),
          "base-prior": ("base", "phone prior"), "retr-rel": ("retrieval", "released"), "rel-base": ("released", "base"),
          "retr-retrother": ("retrieval", "retrieval, other sentences only"), "txb-tx": ("TIMIT B", "TIMIT A")}
SPK_FIELD = {"usual": "usual F1", "heard": "heard phone F1", "places": "places only F1", "strict": "strict F1", "sd": "strict with diagnosis F1",
             "mcc": "MCC over places", "inter": "intermediate F1"}


def by_speaker(k, m):
    a, b = SPK_OF[k]
    return [SPK_BY[a][sp][SPK_FIELD[m]] - SPK_BY[b][sp][SPK_FIELD[m]] for sp in SPK_LIST]


def consistent(k, m):
    ds = by_speaker(k, m)
    return all(d > 0 for d in ds) or all(d < 0 for d in ds)


def established(k, m):
    v = KD[KPAIRS[k]][KM[m]]
    return ex0(v) and consistent(k, m) and (v[0] > 0) == (by_speaker(k, m)[0] > 0)


KEYM = ("usual", "heard", "places", "strict", "sd", "mcc")
for k in SPK_OF:
    for m in KEYM:
        v = KD[KPAIRS[k]][KM[m]]
        put(f"k.{k}.{m}.vstar", (mcc_sgn(v[0]) if UNIT(m) else spc(v[0])) + (r"$^{*}$" if established(k, m) else r"\phantom{$^{*}$}"),
            f"f1-key.json, paired differences / {KPAIRS[k]} / {KM[m]} [0]; starred: interval excludes zero and f1-anatomy.json gives the same sign for six speakers")
        ds = by_speaker(k, m)
        put(f"k.{k}.{m}.same", str(max(sum(d > 0 for d in ds), sum(d < 0 for d in ds))), f"f1-anatomy.json, by speaker: speakers sharing the commoner sign, {k}, {m}")
print("established (95 % and six speakers):", sorted(f"{k}:{m}" for k in SPK_OF for m in KEYM if established(k, m)))
print("95 % only:", sorted(f"{k}:{m}" for k in SPK_OF for m in KEYM if ex0(KD[KPAIRS[k]][KM[m]]) and not established(k, m)))
TABLE_PAIRS = ("rand1-base", "rand4-base", "relpad-rel", "rel-text", "rel-prior", "base-text", "base-prior", "retr-rel", "rel-base")  # the rows of Table 4 (KROWS)
assert len(TABLE_PAIRS) * len(KEYM) == KY["family"]["m"]  # the same differences as the family of f1_key.py
put("est.n", str(sum(established(k, m) for k in TABLE_PAIRS for m in KEYM)), "count of established entries of the key table")
put("est.n95", str(sum(ex0(KD[KPAIRS[k]][KM[m]]) for k in TABLE_PAIRS for m in KEYM)), "count of key-table entries whose 95 % interval excludes zero")
put("est.m", str(len(TABLE_PAIRS) * len(KEYM)), "entries of the key table")
FAM = KY["family"]; KEYP = {v: k for k, v in KPAIRS.items()}
fam = [(KEYP[p], f) for p in FAM["pairs"] for f in FAM["measures"]]
put("fam.m", str(FAM["m"]), "f1-key.json, family / m"); put("draws.key", "10\\,000", "f1-key.json, draws")
put("fam.level", fixed(round(100 * FAM["Bonferroni level"], 6), 2), "f1-key.json, family / Bonferroni level (%)")
put("fam.n95", str(sum(ex0(KD[KPAIRS[k]][f]) for k, f in fam)), "f1-key.json: entries of the family whose 95 % interval excludes zero")
put("fam.nbf", str(sum(ex0(KB[KPAIRS[k]][f]) for k, f in fam)), "f1-key.json: entries of the family whose Bonferroni interval excludes zero")
# What the text says about each key difference (95 % interval; "bf": the Bonferroni interval); the build stops if the numbers no longer say it.
KCLAIMS = [("rand1-base", m, True) for m in ("usual", "places", "strict", "sd", "mcc")] + [("rand1-base", "heard", False), ("rand4-base", "heard", True),
           ("relpad-rel", "usual", True), ("relpad-rel", "strict", True), ("relpad-rel", "mcc", True), ("relpad-rel", "heard", False),
           ("rel-text", "usual", True), ("rel-text", "places", True), ("rel-text", "strict", False), ("rel-text", "sd", False), ("rel-text", "mcc", True),
           ("rel-text", "necb", False), ("rel-text", "nec2", True), ("rel-prior", "usual", True), ("rel-prior", "places", True), ("rel-prior", "mcc", True),
           ("rel-prior", "strict", False), ("rel-prior", "sd", False), ("rel-text", "heard", True), ("rel-prior", "heard", True), ("rel-prior", "usual", True),
           ("retr-rel", "usual", True), ("retr-rel", "heard", False), ("retr-rel", "places", True), ("retr-rel", "strict", True), ("retr-rel", "sd", True),
           ("retr-rel", "mcc", True), ("retr-rel", "necb", True), ("retr-rel", "nec2", True), ("rel-base", "places", True), ("rel-base", "strict", False),
           ("rel-base", "sd", True), ("rel-base", "mcc", True), ("retr-retrother", "usual", True), ("txb-tx", "usual", True), ("txb-tx", "strict", True),
           ("txb-tx", "mcc", False), ("rand1-base", "necb", True), ("rand1-base", "nec2", True), ("rel-prior", "necb", False), ("rel-prior", "nec2", True),
           ("rel-base", "necb", True), ("rel-base", "nec2", True), ("rel-base", "mcc", True)]
KCLAIMS += [(k, m, False) for k in ("base-text", "base-prior") for m in ("usual", "heard", "places", "strict", "sd", "mcc", "necb", "nec2")]
for k, m, ok in KCLAIMS:
    assert ex0(KD[KPAIRS[k]][KM[m]]) == ok, f"!! the text says {k}, {m} is {'' if ok else 'not '}established (10 000 draws)"
# What the text says is established (95 % interval and the same sign for six speakers); the build stops if the numbers no longer say it.
ECLAIMS = [(k, m, True) for k, ms in {"rand1-base": ("usual", "strict", "mcc", "places", "sd"), "relpad-rel": ("usual", "strict", "mcc"), "rel-base": ("mcc",),
                                      "retr-rel": ("mcc", "strict", "places", "sd"), "txb-tx": ("usual", "strict"), "rel-text": ("usual", "places", "mcc", "heard"),
                                      "rel-prior": ("usual", "mcc", "heard"), "retr-retrother": ("usual",)}.items() for m in ms]
ECLAIMS += [("retr-rel", "usual", False), ("retr-rel", "heard", False), ("rand4-base", "heard", False), ("rel-prior", "places", False), ("txb-tx", "mcc", False),
            ("rand1-base", "heard", False), ("relpad-rel", "heard", False)]
ECLAIMS += [(k, m, False) for k in ("base-text", "base-prior") for m in KEYM] + [(k, m, False) for k in ("rel-text", "rel-prior") for m in ("strict", "sd")]
for k, m, ok in ECLAIMS:
    assert established(k, m) == ok, f"!! the text says {k}, {m} is {'' if ok else 'not '}established"
# The text: TIMIT B - A is split three and three in MCC; released - base keeps its sign for six speakers in the usual F1 and MCC.
assert sum(d > 0 for d in by_speaker("txb-tx", "mcc")) == 3 and all(d > 0 for d in by_speaker("rel-base", "usual")) and all(d > 0 for d in by_speaker("rel-base", "mcc"))
assert all(d > 0 for d in by_speaker("retr-rel", "usual")) is False and sum(d > 0 for d in by_speaker("retr-rel", "usual")) == 5
# The oracle: every point it loses is lost through the alignment of the output with the canonical phones; MCC and the floors
assert KO[ORACLE]["phone error rate"][0] == 0

# ---- Tables ----------------------------------------------------------------------------------------------------------------------
COLS = ("usual", "inter", "strict", "places", "heard", "sd", "mcc", "der", "per")
row = lambda label, k: label + " & " + " & ".join(f"\\val{{o.{k}.{c}}}" for c in COLS) + r" \\"
(G / "tab-main.tex").write_text("\n".join([
    r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
    r" & \multicolumn{6}{c}{F1 (\%) under the rule} & & & \\", r"\cmidrule(lr){2-7}",
    r"Output & Usual & Interm. & Strict & Canon. & Usual+diag. & Str.+diag. & MCC & DER & PER \\", r"\midrule",
    r"\multicolumn{10}{@{}l}{\emph{No audio}} \\",
    row("Empty (rejects every phone)", "empty"), row("Canonical phones, copied", "copy"), row("All 39 phones at each place", "all"),
    row("Phone prior, no sentence", "prior"), row("Other learners' errors", "text"),
    r"\midrule", r"\multicolumn{10}{@{}l}{\emph{Base recognizer, never trained on learners}} \\",
    row("Its output", "base"), row("1 random phone added", "rand1"), row("2 random phones added", "rand2"), row("4 random phones added", "rand4"),
    r"\midrule", r"\multicolumn{10}{@{}l}{\emph{Retrieval (PER-MDD), re-implemented from its paper}} \\",
    row("As in its paper", "retr"), row("Other sentences only", "retrother"),
    r"\midrule", r"\multicolumn{10}{@{}l}{\emph{Released hypotheses (an acoustic model of Geng et al.)}} \\", row("As released", "rel"),
    r"\midrule", r"\multicolumn{10}{@{}l}{\emph{Annotators' transcription (oracle), degraded at random}} \\", row("As annotated", "oracle"),
    row("Phones substituted, rate 0.4", "dsub"), row("Phones inserted, rate 0.4", "dins"), row("Phones deleted, rate 0.4", "ddel"),
    r"\bottomrule", r"\end{tabular}", ""]), encoding="utf8")
V = lambda key: r"\val{" + key + "}"
(G / "tab-extra.tex").write_text("\n".join([  # two variants moved out of the main table (same columns)
    r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
    r"Output & Usual & Interm. & Strict & Canon. & Usual+diag. & Str.+diag. & MCC & DER & PER \\", r"\midrule",
    row("Base recognizer, second choice added", "second"), row(r"Other learners' errors, same first language $\times$\val{limit.l1.weight}", "textl1"),
    r"\bottomrule", r"\end{tabular}", ""]), encoding="utf8")
KROWS = [(r"\emph{T1: padding}", None), (r"Base $+$ 1 random phone $-$ base", "rand1-base"), (r"Base $+$ 4 random phones $-$ base", "rand4-base"),
         (r"Released $+$ 1 random phone $-$ released", "relpad-rel"), (r"\emph{T2: outputs without audio}", None),
         (r"Released $-$ other learners' errors", "rel-text"), (r"Released $-$ phone prior", "rel-prior"), (r"Base $-$ other learners' errors", "base-text"),
         (r"Base $-$ phone prior", "base-prior"), (r"\emph{Systems}", None), (r"Retrieval $-$ released", "retr-rel"), (r"Released $-$ base", "rel-base")]
KCOLS = ("mcc", "usual", "heard", "places", "strict", "sd")
(G / "tab-key.tex").write_text("\n".join([  # two lines per difference: the estimate (starred at the Bonferroni level), then its 95 % interval
    r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
    r" & MCC & \multicolumn{5}{c}{F1 (points) under the rule} \\", r"\cmidrule(l){3-7}",
    r"Paired difference & (primary) & Usual & Usual+diag. & Canonical & Strict & Str.+diag. \\", r"\midrule",
    *[(rf"\multicolumn{{7}}{{@{{}}l}}{{{lab}}} \\[1pt]" if k is None else lab + " & " + " & ".join(V(f"k.{k}.{c}.vstar") for c in KCOLS) + r" \\" + "\n"
       + r"\multicolumn{1}{l}{} & " + " & ".join(r"{\scriptsize " + V(f"k.{k}.{c}.ci") + r"\phantom{$^{*}$}}" for c in KCOLS) + r" \\[2pt]") for lab, k in KROWS],
    r"\bottomrule", r"\end{tabular}", ""]), encoding="utf8")
CROWS = [("Released hypotheses", "rel"), ("Retrieval, re-implemented", "retr"), ("Base recognizer", "base"), ("Other learners' errors", "text"),
         ("Phone prior", "prior"), ("Base, 1 random phone added", "rand1"), ("All 39 phones at each place", "all"), ("Empty output", "empty"), ("Oracle", "oracle")]
CDROWS = [(r"Base $+$ 1 random phone $-$ base", "rand1-base"), (r"Released $-$ other learners' errors", "rel-text"), (r"Released $-$ phone prior", "rel-prior"),
          (r"Released $-$ base", "rel-base"), (r"Retrieval $-$ released", "retr-rel")]
(G / "tab-cost.tex").write_text("\n".join([
    r"\begin{tabular}{@{}lllll@{}}", r"\toprule", r"Output & MCC (canonical phones) & NEC$_b$ & NEC$_2$ & Insertion rate (\%) \\", r"\midrule",
    *[f"{lab} & " + " & ".join(V(f"ko.{k}.{c}") for c in ("mcc", "necb", "nec2")) + f" & {V(f'ko.{k}.ins.v')}" + r" \\" for lab, k in CROWS],
    r"\midrule", r"\multicolumn{5}{@{}l}{\emph{Paired differences, same resamplings}} \\",
    *[f"{lab} & " + " & ".join(V(f"k.{k}.{c}") for c in ("mcc", "necb", "nec2")) + r" & \\" for lab, k in CDROWS],
    r"\bottomrule", r"\end{tabular}", ""]), encoding="utf8")
DLAB ={"usual": "Usual", "inter": "Intermediate", "strict": "Strict", "places": "Canonical only", "heard": "Usual+diag.", "sd": "Strict+diag.", "mcc": "MCC"}
(G / "tab-degrade.tex").write_text("\n".join([
    r"\begin{tabular}{@{}lrrrrrrrc@{}}", r"\toprule",
    r" & & \multicolumn{2}{c}{Substituted} & \multicolumn{2}{c}{Inserted} & \multicolumn{2}{c}{Deleted} & \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
    r"Rule & Oracle & 0.1 & 0.4 & 0.1 & 0.4 & 0.1 & 0.4 & Falls \\", r"\midrule",
    *[f"{DLAB[r]} & \\val{{dg.oracle.{r}}} & " + " & ".join(f"\\val{{dg.{k}.{x}.{r}}}" for k in ("sub", "ins", "del") for x in ("0.1", "0.4")) + f" & \\val{{dg.mono.{r}}}" + r" \\" for r in DLAB],
    r"\bottomrule", r"\end{tabular}", ""]), encoding="utf8")
CI3 = ("usual", "inter", "strict", "places", "heard")
WITH_CI = ("usual", "strict", "places")  # intervals shown for these three rules
orow = lambda label, k: " & ".join([label, *(V(f"{'i' if c in WITH_CI else 'o'}.{k}.{c}") for c in CI3), V(f"o.{k}.per"), V(f"{k}.pad.usual"), V(f"{k}.pad.strict")]) + r" \\"
odrow = lambda label, k: " & ".join([label, *(V(f"d.{k}-base.{c}" + ("" if c in WITH_CI else ".v")) for c in CI3), V(f"d.{k}-base.per.v"), "", ""]) + r" \\"
(G / "tab-others.tex").write_text("\n".join([
    r"\begin{tabular}{@{}llllllrrr@{}}", r"\toprule",
    r" & \multicolumn{5}{c}{F1 (\%) under the rule} & & \multicolumn{2}{c}{1 random phone per phone} \\", r"\cmidrule(lr){2-6}\cmidrule(l){8-9}",
    r"Recognizer & Usual & Interm. & Strict & Canon. & Usual+diag. & PER (\%) & Usual & Strict \\", r"\midrule",
    orow("Base recognizer", "base"), orow("TIMIT recognizer A", "tx"), orow("TIMIT recognizer B", "txb"), orow("HuPER", "hup"),
    r"\multicolumn{9}{@{}l}{\emph{Trained on L2-ARCTIC itself, split unknown (not ranked)}} \\", orow("Koel Labs", "koel"),
    r"\midrule", r"\multicolumn{9}{@{}l}{\emph{Paired differences from the base recognizer, same resamplings}} \\",
    odrow("TIMIT recognizer A", "tx"), odrow("TIMIT recognizer B", "txb"), odrow("HuPER", "hup"), odrow("Koel Labs (not ranked)", "koel"),
    r"\bottomrule", r"\end{tabular}", ""]), encoding="utf8")
PRROWS = [("Released hypotheses", "rel"), ("Retrieval, re-implemented", "retr"), ("Koel Labs (not ranked)", "koel"), ("Base recognizer", "base"),
          ("TIMIT recognizer A", "tx"), ("TIMIT recognizer B", "txb"), ("HuPER", "hup"), ("Other learners' errors", "text"), ("Phone prior", "prior"),
          ("Base, 1 random phone added", "rand1"), ("All 39 phones at each place", "all"), ("Empty output", "empty")]
(G / "tab-pr.tex").write_text("\n".join([
    r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule", r" & \multicolumn{3}{c}{Usual rule} & \multicolumn{3}{c}{Strict rule} \\", r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
    r"Output & Precision & Recall & F1 & Precision & Recall & F1 \\", r"\midrule",
    *[f"{lab} & " + " & ".join(V(f"o.{k}.{x}") for x in ("usual.p", "usual.r", "usual", "strict.p", "strict.r", "strict")) + r" \\" for lab, k in PRROWS],
    r"\bottomrule", r"\end{tabular}", ""]), encoding="utf8")
(G / "tab-padding.tex").write_text("\n".join([
    r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule", r"Output & Measure & " + " & ".join(f"$p={float(p):g}$" for p in PADS) + r" \\",
    *[(r"\midrule" + "\n" if i == 0 else "") + f"{lab if i == 0 else ''} & {mname} & " + " & ".join(f"\\val{{pad.{s}.{p}.{m}}}" for p in PADS) + r" \\"
      for s, lab in (("released", "Released hypotheses"), ("base", "Base recognizer"))
      for i, (m, mname) in enumerate((("usual", "usual F1"), ("inter", "intermediate F1"), ("strict", "strict F1"), ("places", "canonical-only F1"), ("heard", "usual F1 with diagnosis"), ("per", r"PER (\%)")))],
    r"\bottomrule", r"\end{tabular}", ""]), encoding="utf8")
VNAME = {"gap first, match 1": "gap first", "pair first, match 0": "edit dist., pair first", "gap first, match 0": "edit dist., gap first"}
VLABEL = {"rel": "Released hypotheses", "base": "Base recognizer", "second": r"\quad second choice added", "text": "Other learners' errors", "retr": "Retrieval, re-implemented", "retrother": r"\quad other sentences only"}
AAL = load("f1-anatomy.json")["alignments"]  # the padded base and all 39 phones under the same alignments (f1_anatomy.py)
AEXTRA = {"rand1": ("base, 1 random phone after each phone", r"\quad one random phone after each phone"), "all": ("all 39 phones at each place", "All 39 phones at each place")}
for k, (n, _) in AEXTRA.items():
    assert abs(AAL["pair first, match 1"][n] - O[OUT[k]]["usual"][0]) < 1.5e-6, k
    for i, v in enumerate(ANAMES):
        put(f"align.{k}.{i}", pc(AAL[v][n]), f"f1-anatomy.json, alignments / {v} / {n}")
assert min(AAL[v]["base, 1 random phone after each phone"] for v in AAL) > max([A[v]["base"] for v in ANAMES] + [O["base"]["usual"][0]]) + 0.15  # the caption: padding pays under every alignment
put("align.maxgap.pad", pc(max(abs(AAL[v][n] - AAL["pair first, match 1"][n]) for v in ANAMES for n, _ in AEXTRA.values())), "f1-anatomy.json, largest |usual F1 under another alignment - usual F1| of the padded base and all 39 phones")
(G / "tab-align.tex").write_text("\n".join([
    r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule", r"Output & pair first & " + " & ".join(VNAME[v] for v in ANAMES) + r" \\", r"\midrule",
    *[rf"{VLABEL[k]} & \val{{o.{k}.usual}} & " + " & ".join(rf"\val{{align.{k}.{i}}}" for i in range(len(ANAMES))) + r" \\" + ("\n" + rf"{AEXTRA['rand1'][1]} & \val{{o.rand1.usual}} & " + " & ".join(rf"\val{{align.rand1.{i}}}" for i in range(len(ANAMES))) + r" \\" if k == "base" else "") for k in ALIGN_OUT.values()],
    rf"{AEXTRA['all'][1]} & \val{{o.all.usual}} & " + " & ".join(rf"\val{{align.all.{i}}}" for i in range(len(ANAMES))) + r" \\",
    r"\bottomrule", r"\end{tabular}", ""]), encoding="utf8")
(G / "tab-check.tex").write_text("\n".join([
    r"\begin{tabular}{@{}lrr@{}}", r"\toprule", r"Scoring of the released file & Usual F1 & Strict F1 \\", r"\midrule",
    r"Printed at the head of the file & \val{check.pub.usual} & \val{check.pub.strict} \\",
    r"Ours, as in the paper (ties resolved by pairing) & \val{check.ours.usual} & \val{check.ours.strict} \\",
    r"\quad ties resolved by a gap & \val{cv.gap.usual} & \val{cv.gap.strict} \\",
    r"\quad plain edit distance, ties by pairing & \val{cv.ed.usual} & \val{cv.ed.strict} \\",
    r"\quad plain edit distance, ties by a gap & \val{cv.edgap.usual} & \val{cv.edgap.strict} \\",
    r"\quad the file's own reference pairs & \val{cv.theirs.usual} & \val{cv.theirs.strict} \\",
    r"\quad only the \val{cv.same.files} files whose references agree & \val{cv.same.usual} & \val{cv.same.strict} \\",
    r"\bottomrule", r"\end{tabular}", ""]), encoding="utf8")
SPK = load("f1-speakers.json")  # written by f1_speakers.py: the six test speakers one by one
SPAIRS = {"retr-rel": "retrieval - released", "txb-tx": "TIMIT B - TIMIT A", "rel-base": "released - base",
          "rand1-base": "base, 1 random phone after each phone - base", "relpad-rel": "released, 1 random phone after each phone - released"}
SU, SS = SPK["measures"].index("usual F1"), SPK["measures"].index("strict F1")
for k, name in SPAIRS.items():
    d = SPK["differences"][name]
    for sp, v in d["by speaker"].items():
        put(f"spk.{k}.{sp}.usual", spc(v[SU]), f"f1-speakers.json, differences / {name} / {sp} / usual F1")
        put(f"spk.{k}.{sp}.strict", spc(v[SS]), f"f1-speakers.json, differences / {name} / {sp} / strict F1")
    put(f"spk.{k}.upos", str(d["speakers with usual > 0"]), f"f1-speakers.json, differences / {name} / speakers with usual > 0")
    put(f"spk.{k}.spos", str(d["speakers with strict > 0"]), f"f1-speakers.json, differences / {name} / speakers with strict > 0")
    put(f"spk.{k}.flips", str(d["speakers whose sign differs between usual and strict"]), f"f1-speakers.json, differences / {name} / speakers whose sign differs")
from math import comb  # two-sided exact sign test over the six speakers, for 6 and 5 of 6 with the same sign
SIGN = lambda k, n=6: min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n)
put("sign.p6", fixed(SIGN(6), 2), "two-sided exact sign test, 6 of 6 speakers with the same sign")
put("sign.p5", fixed(SIGN(5), 2), "two-sided exact sign test, 5 of 6 speakers with the same sign")
L1 = {"NJS": "Spanish", "TLV": "Vietnamese", "TNI": "Hindi", "TXHC": "Mandarin", "YKWK": "Korean", "ZHAA": "Arabic"}  # the corpus's speaker list
(G / "tab-speakers.tex").write_text("\n".join([
    r"\begin{tabular}{@{}l" + "rr" * len(SPAIRS) + r"@{}}", r"\toprule",
    r"Test speaker & \multicolumn{2}{c}{Retrieval $-$ released} & \multicolumn{2}{c}{TIMIT B $-$ TIMIT A} & \multicolumn{2}{c}{Released $-$ base}"
    r" & \multicolumn{2}{c}{Base padded $-$ base} & \multicolumn{2}{c}{Released padded $-$ released} \\",
    "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(SPAIRS))),
    r" & " + " & ".join(["Usual & Strict"] * len(SPAIRS)) + r" \\", r"\midrule",
    *[f"{sp} ({L1[sp]}) & " + " & ".join(V(f"spk.{k}.{sp}.{r}") for k in SPAIRS for r in ("usual", "strict")) + r" \\" for sp in SPK["speakers"]],
    r"\midrule", r"Speakers with a positive difference & " + " & ".join(V(f"spk.{k}.{r}") for k in SPAIRS for r in ("upos", "spos")) + r" \\",
    r"\bottomrule", r"\end{tabular}", ""]), encoding="utf8")

# ---- The anatomy of the usual rule, the padding walk, the sweep and the speakers (f1-anatomy.json, f1_anatomy.py on the GPU) ------------
AN = load("f1-anatomy.json"); AF = AN["anatomy fields"]; AA = AN["anatomy"]
assert AN["corpus"]["substitutions"] == S_ and AN["corpus"]["deletions"] == D_ and AN["corpus"]["insertions"] == I_
ax_ = lambda n, f: AA[n][AF.index(f)]
whole = lambda x: f"{round(x):,}".replace(",", r"\,")
AOUT = {"base": "base", "rand1": "base, p=1", "rand4": "base, 4 phones", "rel": "released", "relpad": "released, p=1", "retr": "retrieval"}
for k, n in AOUT.items():
    src = f"f1-anatomy.json, anatomy / {n}"
    sub_tr = sum(ax_(n, f) for f in AF if f.startswith("substitution: TR"))
    put(f"an.{k}.sub.fa", whole(ax_(n, "substitution: FA")), src + " / substitution: FA")
    put(f"an.{k}.sub.tr", whole(sub_tr), src + ": substitution TRs, all reasons")
    put(f"an.{k}.sub.cd", whole(ax_(n, "substitution: TR, heard phone")), src + " / substitution: TR, heard phone")
    put(f"an.{k}.sub.added", whole(ax_(n, "substitution: TR, other phone, added by padding")), src + " / substitution: TR, other phone, added by padding")
    put(f"an.{k}.sub.wrong", whole(ax_(n, "substitution: TR, other phone, original") + ax_(n, "substitution: TR, other phone, added by padding")), src + ": substitution TRs through another phone")
    put(f"an.{k}.A", whole(ax_(n, "A: output phones aligned with no heard phone")), src + " / A")
    put(f"an.{k}.sub.det", pc(sub_tr / S_), src + ": substitution TRs / substitutions (%)")
    put(f"an.{k}.sub.addshare", pc(ax_(n, "substitution: TR, other phone, added by padding") / sub_tr), src + ": substitution TRs through an added phone / substitution TRs (%)")
WALK = AN["padding walk"]
for k, name in (("rand1", "base, p=1 - base"), ("relpad", "released, p=1 - released"), ("rand4", "base, 4 phones - base")):
    st = {s[0]: s for s in WALK[name]["steps"]}; src = f"f1-anatomy.json, padding walk / {name}"
    total = st["FR on correct phones"][1] - st["start"][1]
    put(f"walk.{k}.total", fixed(round(100 * total, 6)), src + ": padded usual F1 - unpadded (points)")
    put(f"walk.{k}.relgain", fixed(round(100 * total / st["start"][1], 6), 0), src + ": (padded usual F1 - unpadded) / unpadded (%)")
    # the conclusion says "about half" for the base and "about a quarter" for the released hypotheses
    assert (k != "rand1" or 0.45 < total / st["start"][1] < 0.6) and (k != "relpad" or 0.2 < total / st["start"][1] < 0.32), k
    for s, kk in (("TR on substitutions", "sub"), ("TR on deletions", "del"), ("TR on insertions", "ins"), ("FR on correct phones", "fr"), ("A counted as FR (intermediate)", "A")):
        put(f"walk.{k}.{kk}", spc(st[s][3]), src + f" / {s} [3] (points)")
    put(f"walk.{k}.subshare", fixed(round(100 * st["TR on substitutions"][3] / total, 6), 0), src + ": substitution step / total change (%)")
    put(f"walk.{k}.inter", pc(st["A counted as FR (intermediate)"][1]), src + " / A counted as FR [1]")
    # the text says nearly all of the gain is on substitutions, and that the other steps are small
    assert st["TR on substitutions"][3] > 0.9 * total and (k == "rand4" or all(abs(st[s][3]) < 0.1 * total for s in ("TR on deletions", "TR on insertions", "FR on correct phones"))), name
    if k in ("rand1", "relpad"):  # the text: the steps other than substitutions each move the usual F1 by less than one point
        assert all(abs(st[s][3]) < 0.01 for s in ("TR on deletions", "TR on insertions", "FR on correct phones")), name
put("an.heard", whole(CO["events"] - D_), "f1-public.json, corpus: phones heard")
SWP = AN["sweep"]
for s, k in (("base", "base"), ("released", "rel")):
    for p in ("0", "0.25", "0.5", "1"):
        for f, kk in (("MCC over places", "mcc"), ("insertion rate", "ins")):
            v = SWP[f"{s}, p={p}"][f]
            put(f"sw.{k}.{p}.{kk}", mcc_s(v) if kk == "mcc" else pc(v), f"f1-anatomy.json, sweep / {s}, p={p} / {f}")
    mccs = [SWP[f"{s}, p={p}"]["MCC over places"] for p in ("0", "0.25", "0.5", "1")]; us = [SWP[f"{s}, p={p}"]["usual F1"] for p in ("0", "0.25", "0.5", "1")]
    assert all(a > b for a, b in zip(mccs, mccs[1:])) and all(a < b for a, b in zip(us, us[1:])), s  # the text: MCC falls and the usual F1 rises at every step
BSP = AN["by speaker"]; SPKS = AN["speakers"]
SCOMP = {"rand1-base": ("base, p=1", "base"), "relpad-rel": ("released, p=1", "released"), "retr-rel": ("retrieval", "released"),
         "txb-tx": ("TIMIT B", "TIMIT A"), "rel-base": ("released", "base")}
for k, (a, b) in SCOMP.items():
    for f, kk in (("MCC over places", "mcc"), ("usual F1", "usual"), ("strict F1", "strict")):
        ds = [BSP[a][sp][f] - BSP[b][sp][f] for sp in SPKS]
        put(f"spk.{k}.{kk}.neg", str(sum(d < 0 for d in ds)), f"f1-anatomy.json, by speaker / {a} - {b} / {f}: speakers below zero")
        put(f"spk.{k}.{kk}.pos", str(sum(d > 0 for d in ds)), f"f1-anatomy.json, by speaker / {a} - {b} / {f}: speakers above zero")
for k, n in (("rel", "released"), ("base", "base"), ("retr", "retrieval"), ("text", "other learners' errors"), ("tx", "TIMIT A"), ("txb", "TIMIT B"), ("hup", "HuPER"), ("prior", "phone prior")):
    put(f"an.{k}.ins", pc(BSP[n]["pooled"]["insertion rate"]), f"f1-anatomy.json, by speaker / {n} / pooled / insertion rate")
    vals = [BSP[n][sp]["MCC over places"] for sp in SPKS]
    put(f"spk.{k}.mcc.min", mcc_s(min(vals)), f"f1-anatomy.json, by speaker / {n}: lowest MCC of a speaker")
    put(f"spk.{k}.mcc.max", mcc_s(max(vals)), f"f1-anatomy.json, by speaker / {n}: highest MCC of a speaker")
    assert abs(BSP[n]["pooled"]["usual F1"] - O[OUT[k] if k in OUT else n]["usual"][0]) < 1.5e-6, n
for k, kk, side in (("retr-rel", "mcc", "neg"), ("retr-rel", "strict", "neg"), ("rel-base", "mcc", "pos"), ("rand1-base", "usual", "pos"),
                    ("rand1-base", "strict", "neg"), ("relpad-rel", "usual", "pos"), ("relpad-rel", "strict", "neg"), ("txb-tx", "usual", "pos"), ("txb-tx", "strict", "neg")):
    assert VALUES[f"spk.{k}.{kk}.{side}"][0] == "6", (k, kk, side)  # the text: every speaker
assert all(BSP["base, p=1"][sp]["usual F1"] > BSP["base"][sp]["usual F1"] and BSP["base, p=1"][sp]["MCC over places"] < BSP["base"][sp]["MCC over places"] for sp in SPKS)

# ---- values.tex and NUMBERS.md --------------------------------------------------------------------------------------------------
tex = [re.sub(r"(?m)(?<!\\)%.*$", "", p.read_text(encoding="utf8")) for p in (paper / "main.tex", paper / "appendix.tex", *sorted(G.glob("tab-*.tex")))]
used = sorted({k for t in tex for k in re.findall(r"\\val\{([^}]*)\}", t)})
unknown = [k for k in used if k not in VALUES]
if unknown:
    print("!! cited but not computed:", unknown)
(G / "values.tex").write_text("% Written by make_tables.py; do not edit.\n" + "".join(f"\\expandafter\\def\\csname val@{k}\\endcsname{{{v[0]}}}\n" for k, v in VALUES.items()), encoding="utf8")
clean = lambda s: s.replace("$", "").replace(r"\textbf{", "").replace("}", "").replace("|", "/").replace("\\,", " ")
SETTINGS = """| Number typed in the text (a setting, not a result) | Source |
|---|---|
| 12 training, 6 validation, 6 test learners; 39 phones; 150 recordings per learner | the corpus copy (`l2arctic-manual/{train,validation,test}.parquet`); `f1_protocol.py`, PHONES |
| alignment scores (match 1, mismatch and gap -1, ties: the pair first) | `f1_protocol.py`, TIES, MATCH, align() |
| 1000 bootstrap draws of speakers and sentences together (10 000 for the key differences, `f1_key.py`, DRAWS; Bonferroni family: its KEY_PAIRS x KEY_MEASURES); 5 padding draws; padding probabilities 0, 0.25, 0.5, 1 | `f1_public.py`, DRAWS, REPEATS, PADDING |
| retrieval: 500 training files, middle frame, 10 neighbours, cosine 0.7, HuBERT-large fine-tuned on LibriSpeech 960 h | `per_mdd.py`, K, LIMIT, VARIANTS; Tu et al. §3.2 |
| text-only limits tried: shares 0.2 to 0.7, weights 1, 3, 10; phone prior: shares 0.1 to 0.7 | `f1_protocol.py`, main block; `f1_public.py`, phone prior grid |
| commits of the public scorers read (MDD-Metric 102d176, CTC-Attention-Mispronunciation 34b1568, IF-MDD cca150e) | `git rev-parse` of shallow clones, 2026-12-13 |
"""
(paper / "NUMBERS.md").write_text(
    "# Where every number of the paper comes from\n\nWritten by `make_tables.py`; do not edit. Result files copied into `paper_f1/results/` from the bench data folder\n"
    "(`precomputed/saa/f1-public.json`, rewritten on the CPU after review; `f1-protocol.json`, used only for the text-only limits).\n"
    "`results/f1-revision.json` is written by `paper_f1/f1_revision.py` (Docker, CPU) after the referee report: added phones at deleted places, further paired differences on the same resamplings.\n"
    "`results/f1-speakers.json` is written by `paper_f1/f1_speakers.py` (Docker, 2 CPUs): the key paired differences, speaker by speaker.\n"
    "`results/f1-controls.json` is written by `paper_f1/f1_controls.py` (run.sh, on the GPU, after the second review): the strict rule with diagnosis, MCC over canonical places, the annotation degraded by known amounts (METHODOLOGY.md §4.64).\n"
    "`results/f1-key.json` is written by `paper_f1/f1_key.py` (gpuq.sh, on the GPU, job q0117, after the third review): the key paired differences with 10 000 joint resamplings, Bonferroni intervals for their family, MCC, the insertion rate and two normalized expected costs over canonical places.\n"
    "`results/f1-anatomy.json` is written by `paper_f1/f1_anatomy.py` (gpuq.sh, on the GPU, job q0158, for the rewrite): the outcome the usual rule gives each kind of event, the padding walk, the padding sweep with MCC and the insertion rate, and every score per test speaker.\n"
    "`results/reported.json` holds only figures read in the papers cited. Values are rounded once, half up, from the six decimals of the result files.\n\n"
    "## Values\n\n| Key | Value | Source |\n|---|---|---|\n" + "\n".join(f"| `{k}` | {clean(VALUES[k][0])} | {VALUES[k][1].replace('|', '/')} |" for k in used if k in VALUES)
    + "\n\n## Generated tables\n\n| Table file (generated/) | Read from |\n|---|---|\n| `tab-main.tex` | f1-public.json, outputs |\n| `tab-key.tex` | f1-key.json, paired differences (starred: the Bonferroni interval excludes zero) |\n"
    "| `tab-cost.tex` | f1-key.json, outputs and paired differences (MCC, NEC, insertion rate) |\n| `tab-extra.tex` | f1-public.json and f1-controls.json, outputs (second choice, first-language weighting) |\n"
    "| `tab-others.tex` | f1-public.json, intervals, paired differences and padding of the other public recognizers |\n| `tab-check.tex` | f1-public.json, check |\n| `tab-speakers.tex` | f1-speakers.json, differences by speaker |\n| `tab-padding.tex` | f1-public.json, padding |\n| `tab-align.tex` | f1-public.json, alignments and outputs |\n| `tab-pr.tex` | f1-public.json, outputs (usual and strict precision, recall, F1), padding / base / 1.0 |\n\n"
    "## Figures\n\n| Figure | Drawn by | Read from |\n|---|---|---|\n"
    "| `figures/example.pdf` | `make_figures.py` | a constructed example (no result file) |\n"
    "| `figures/sweep.pdf` | `make_figures.py` | f1-anatomy.json, sweep (usual F1, strict F1, MCC over places) |\n"
    "| `figures/walk.pdf` | `make_figures.py` | f1-anatomy.json, padding walk |\n"
    "| `figures/degrade.pdf` | `make_figures.py` | f1-controls.json, outputs of the oracle and its degraded levels; degradation / rates |\n"
    "| `figures/rescore.pdf` | `make_figures.py` | f1-public.json, intervals (usual F1), outputs / empty output; f1-controls.json, outputs (MCC over places); f1-anatomy.json, by speaker / pooled (insertion rate) |\n"
    "| `figures/speakers.pdf` | `make_figures.py` | f1-anatomy.json, by speaker (usual F1, strict F1, MCC over places) |\n"
    "| `figures/plane.pdf` | `make_figures.py` | f1-public.json, outputs (usual and strict precision and recall), padding / base / 1.0; corpus (share of canonical phones in error) |\n"
    "| `figures/counts.pdf` | `make_figures.py` | f1-public.json, outputs (precision and recall under the five rules), padding / base / 1.0; corpus (E); counts checked against f1_public.judged |\n\n## Settings\n\n" + SETTINGS, encoding="utf8")
print(len(VALUES), "values,", len(used), "used | expectations failed:", sum(not v[0] for v in pred.values()), "| point estimate only:", sum(v[0] and not v[1] for v in pred.values()))
