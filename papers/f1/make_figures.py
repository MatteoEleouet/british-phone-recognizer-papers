"""The paper's figures, drawn from the result files in paper_f1/results (see make_tables.py). One style for all: vector PDF,
a sans-serif face, three categorical hues validated for colour-vision deficiency (blue, orange, aqua; every pair separated),
greys for context, thin marks, hairline grids, direct labels where they fit. Widths are the final printed widths, so the type is
printed at its own size. No number is typed here: every plotted value is read from a result file.

Usage: python make_figures.py <paper folder>
Writes figures/example.pdf, sweep.pdf, walk.pdf, degrade.pdf, rescore.pdf, speakers.pdf (body) and counts.pdf, plane.pdf (appendix).
"""
import json
import math
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch

paper = Path(sys.argv[1]); R, F = paper / "results", paper / "figures"
F.mkdir(exist_ok=True)
for old in F.glob("*.pdf"):
    old.unlink()
# Palette: the first three slots of the validated categorical order (all pairs pass the CVD and normal-vision floors), greys.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
LIGHT = "#cfcdc6"
FULL, HALF = 6.05, 4.0  # text width of the article (inches), and a narrower figure
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7.5, "axes.titlesize": 7.5,
                     "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 7, "lines.linewidth": 1.5,
                     "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "axes.titlelocation": "left", "axes.titlecolor": INK,
                     "axes.titlepad": 4})
load = lambda name: json.loads((R / name).read_text(encoding="utf8"))
Q, FC, KY, AN = load("f1-public.json"), load("f1-controls.json"), load("f1-key.json"), load("f1-anatomy.json")
CO = Q["corpus"]


def pc(x, digits=1):
    """A share as a percentage, rounded half up as make_tables.py rounds it."""
    return str(Decimal(repr(round(100 * x, 6))).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP))


def pts(x, digits=1):
    s = str(Decimal(repr(round(100 * abs(x), 6))).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP))
    return ("+" if x >= 0 else "−") + s


def dot(ax, x, y, color, size=4.6, marker="o", fill=None, z=4):
    """A marker with a thin ring in the surface colour, so it stays legible where it crosses a line."""
    ax.plot(x, y, marker=marker, ms=size, mfc=fill or color, mec="white" if fill is None else color, mew=0.9 if fill is None else 1.0,
            ls="none", zorder=z)


def key(ax, x, y, color, text, marker="o", ls="-", transform=None):
    """A direct label: the series' line and marker as a key, the words in text ink."""
    t = transform or ax.transData
    ax.plot([x, x + 0.045], [y, y], color=color, lw=1.5, ls=ls, transform=t, clip_on=False, solid_capstyle="butt")
    ax.plot([x + 0.0225], [y], marker=marker, ms=4, mfc=color, mec="white", mew=0.7, transform=t, clip_on=False)
    ax.text(x + 0.06, y, text, color=INK, va="center", ha="left", transform=t, fontsize=7)


# ---- Figure 1: the worked example. Canonical TH IH NG K, heard S IH NG K; three outputs and how two rules count the TH place. -------
fig, ax = plt.subplots(figsize=(FULL, 2.05))
ax.set_axis_off(); ax.set_xlim(0, 21.6); ax.set_ylim(0.15, 6.35)
W, Hb = 0.8, 0.62
YC, YH, YO, YU, YP = 5.0, 4.15, 2.75, 1.5, 0.65  # rows: canonical, heard, output, usual-rule verdict, canonical-places verdict


def token(x, y, s, face="white", edge=AXIS, color=INK, ls="-", bold=False):
    ax.add_patch(FancyBboxPatch((x - W / 2, y - Hb / 2), W, Hb, boxstyle="round,pad=0,rounding_size=0.12", fc=face, ec=edge, lw=0.8, ls=ls))
    ax.text(x, y, s, ha="center", va="center", fontsize=7.5, color=color, fontweight="bold" if bold else "normal")


for y, s in ((YC, "canonical"), (YH, "perceived"), (YO, "output"), (YU, "usual rule"), (YP, "canonical only")):
    ax.text(0.0, y, s, ha="left", va="center", color=INK2, fontsize=7)
ROWS = [("(a) writes TH", ["TH", "IH", "NG", "K"], 0, [], "missed (FA)", "missed (FA)"),
        ("(b) adds V after TH", ["TH", "V", "IH", "NG", "K"], 1, [0], "detected, wrong diagnosis", "missed (FA)"),
        ("(c) writes S", ["S", "IH", "NG", "K"], 0, [], "detected, right diagnosis", "detected (TR)")]
for r, (label, out, pair, lone, usual, places) in enumerate(ROWS):
    x0 = 3.7 + 6.1 * r
    ax.text(x0 - 0.45, 5.95, label, ha="left", va="center", color=INK, fontsize=7, fontweight="bold")
    xs = [x0 + 1.05 * (i + 1) for i in range(4)]  # canonical and heard phones
    shift = len(out) - 4  # a longer output starts further left, so that IH NG K line up
    xo = [x0 + 1.05 * (i + 1 - shift) for i in range(len(out))]
    for i, s in enumerate(["TH", "IH", "NG", "K"]):
        token(xs[i], YC, s, face="#f4f3ef", color=INK2, bold=i == 0)
    for i, s in enumerate(["S", "IH", "NG", "K"]):
        token(xs[i], YH, s, face="#f4f3ef", bold=i == 0)
    for i, s in enumerate(out):
        unpaired = i in lone
        token(xo[i], YO, s, ls=(0, (2, 1.5)) if unpaired else "-", edge=MUTED if unpaired else AXIS, color=MUTED if unpaired else INK,
              bold=i == pair and not unpaired)
    for i in range(4):  # the alignment of the heard phones with the output; the pair at the substitution in colour
        j = pair if i == 0 else i + shift
        crit = i == 0
        ax.plot([xs[i], xo[j]], [YH - Hb / 2, YO + Hb / 2], color=((ORANGE if out[j] == "TH" else BLUE) if crit else LIGHT),
                lw=1.6 if crit else 0.8, zorder=1)
    for i in lone:
        ax.text(xo[i], YO - 0.52, "no partner:\nnot counted", ha="center", va="top", color=INK2, fontsize=6.2, linespacing=1.05)
    for y, verdict in ((YU, usual), (YP, places)):
        good = verdict.startswith("detected")
        ax.plot([x0 - 0.25], [y], marker="o", ms=4.4, mfc=BLUE if good else ORANGE, mec="white", mew=0.7)
        ax.text(x0 + 0.05, y, verdict, ha="left", va="center", color=INK, fontsize=7)
fig.tight_layout(pad=0.1); fig.savefig(F / "example.pdf"); plt.close(fig)

# ---- Figure 2: padding sweep. Usual F1, strict F1 and MCC over places against the rate of random phones added. ------------------------
SW = AN["sweep"]; PS = [0, 0.25, 0.5, 1]
fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.85))
PANELS = [("usual F1", "Usual F1 (%)", 100, (0, 80)), ("strict F1", "Strict F1 (%)", 100, (0, 80)), ("MCC over places", "MCC over canonical phones", 1, (0, 0.5))]
SYS = [("released", "released hypotheses", BLUE, "o"), ("base", "base recognizer", ORANGE, "s")]
for ax, (field, title, scale, lim) in zip(axes, PANELS):
    for s, label, color, marker in SYS:
        ys = [scale * SW[f"{s}, p={p:g}"][field] for p in PS]
        ax.plot(PS, ys, color=color, zorder=3)
        for x, y in zip(PS, ys):
            dot(ax, x, y, color, marker=marker)
    ax.set_title(title); ax.set_xticks(PS, ["0", "0.25", "0.5", "1"]); ax.set_xlim(-0.05, 1.08); ax.set_ylim(*lim)
    ax.set_xlabel("random phones added per output phone" if field == "strict F1" else "")
    if scale == 1:
        ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
handles = [Line2D([], [], color=c, marker=m, mfc=c, mec="white", ms=4.6, label=lab) for _, lab, c, m in SYS]
fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), handlelength=1.8)
fig.tight_layout(pad=0.3, w_pad=1.2, rect=(0, 0, 1, 0.84)); fig.savefig(F / "sweep.pdf"); plt.close(fig)

# ---- Figure 3: where the padding's gain comes from. The usual F1 walked from an output to its padded version (one random phone
# after each phone), step by step, then the added phones counted as false rejections (the intermediate rule). ------------------------
WK = AN["padding walk"]
LABELS = {"TR on substitutions": "detections gained on substitutions", "TR on deletions": "detections gained on deletions",
          "TR on insertions": "detections gained on insertions", "FR on correct phones": "false rejections of correct phones",
          "A counted as FR (intermediate)": "its added phones counted as false rejections"}
fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.05), sharey=True)
for ax, (name, title) in zip(axes, (("base, p=1 - base", "Base recognizer"),
                                    ("released, p=1 - released", "Released hypotheses"))):
    steps = WK[name]["steps"]; walk, last = steps[1:-1], steps[-1]
    rows = [("unpadded output", "total", 100 * steps[0][1], None)]
    level = 100 * steps[0][1]
    for lab, f1v, d, df in walk:
        rows.append((LABELS[lab], "step", level, 100 * f1v)); level = 100 * f1v
    rows.append(("padded output, usual rule", "total", level, None))
    rows.append((LABELS[last[0]], "cost", level, 100 * last[1]))
    ys = list(range(len(rows)))[::-1]
    for (lab, kind, a, b), y in zip(rows, ys):
        if kind == "total":
            ax.barh(y, a, height=0.56, color=LIGHT, zorder=2); ax.text(a + 1, y, pc(a / 100), va="center", ha="left", color=INK, fontsize=7)
        else:
            lo, hi = min(a, b), max(a, b); up = b >= a
            ax.barh(y, max(hi - lo, 0.3), left=lo, height=0.56, color=(BLUE if up else ORANGE) if kind == "step" else ORANGE, zorder=2)
            if kind == "cost":  # the label inside the long bar, in white: there is no room beside it
                ax.text((lo + hi) / 2, y, f"{pts((b - a) / 100)}, to {pc(b / 100)}", va="center", ha="center", color="white", fontsize=7, fontweight="bold")
            else:
                ax.text(hi + 1, y, pts((b - a) / 100), va="center", ha="left", color=INK, fontsize=7)
    ax.set_yticks(ys, [r[0] for r in rows]); ax.tick_params(axis="y", length=0); ax.grid(axis="y", visible=False)
    ax.set_title(title); ax.set_xlim(0, 100); ax.set_xticks([0, 20, 40, 60, 80]); ax.set_xlabel("usual F1 (%)")
fig.tight_layout(pad=0.3, w_pad=1.0); fig.savefig(F / "walk.pdf"); plt.close(fig)

# ---- Figure 4: the annotation degraded at random. F1 under four rules against the rate, by kind of degradation. ---------------------
FO, DG = FC["outputs"], FC["degradation"]; ORACLE = "oracle (annotators' heard phones)"
lvl = lambda kind, r: ORACLE if r == 0 else f"oracle, {kind} {r:g}"
DR = [("usual F1", "usual", BLUE, "o", "-"), ("intermediate F1", "intermediate", AQUA, "D", "-"), ("strict F1", "strict", ORANGE, "s", "-"),
      ("places only F1", "canonical only", MUTED, "^", (0, (3, 1.5)))]
fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.8), sharey=True)
for ax, kind in zip(axes, ("substitutions", "insertions", "deletions")):
    rates = DG[kind]["rates"]
    for field, lab, color, marker, ls in DR:
        ys = [100 * FO[lvl(kind, r)][field][0] for r in rates]
        ax.plot(rates, ys, color=color, ls=ls, zorder=3)
        for x, y in zip(rates, ys):
            dot(ax, x, y, color, marker=marker, size=4)
    ax.set_title(f"phones {kind[:-1].replace('substitution', 'substitut').replace('insertion', 'insert').replace('deletion', 'delet')}ed at random")
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4]); ax.set_xlabel("rate"); ax.set_ylim(0, 102)
axes[0].set_ylabel("F1 (%)")
handles = [Line2D([], [], color=c, ls=ls, marker=m, mfc=c, mec="white", ms=4, label=lab) for _, lab, c, m, ls in DR]
fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), handlelength=2.2)
fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0, 1, 0.83)); fig.savefig(F / "degrade.pdf"); plt.close(fig)

# ---- Figure 5: re-scoring. Usual F1 and MCC over places with 95 % intervals, and the insertion rate, for the public outputs. ----------
I, BS = Q["intervals"], AN["by speaker"]
TA, TB, HUP = "vitouphy/wav2vec2-xls-r-300m-timit-phoneme", "jimregan/wav2vec2-xls-r-300m-phoneme-timit", "huper29/huper_recognizer"
ROWS5 = [("retrieval", "retrieval", "Retrieval, re-implemented", BLUE), ("released", "released", "Released hypotheses", BLUE),
         (TB, "TIMIT B", "TIMIT recognizer B", INK2), (TA, "TIMIT A", "TIMIT recognizer A", INK2), ("base", "base", "Base recognizer", INK2),
         (HUP, "HuPER", "HuPER", INK2), ("other learners' errors", "other learners' errors", "Other learners' errors (no audio)", ORANGE),
         ("phone prior", "phone prior", "Phone prior (no audio)", ORANGE)]
fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.25), sharey=True, gridspec_kw={"width_ratios": [1.15, 1.15, 0.8]})
ys = list(range(len(ROWS5)))[::-1]
for (name, an, label, color), y in zip(ROWS5, ys):
    v, lo, hi = I[name]["usual F1"]
    axes[0].plot([100 * lo, 100 * hi], [y, y], color=color, lw=1.2, solid_capstyle="butt", zorder=2); dot(axes[0], 100 * v, y, color)
    m, mlo, mhi = FO[name]["MCC over places"]
    axes[1].plot([mlo, mhi], [y, y], color=color, lw=1.2, solid_capstyle="butt", zorder=2); dot(axes[1], m, y, color)
    ins = 100 * BS[an]["pooled"]["insertion rate"]
    axes[2].barh(y, ins, height=0.45, color=color, zorder=2); axes[2].text(ins + 2, y, pc(ins / 100), va="center", ha="left", color=INK, fontsize=7)
floor = 100 * Q["outputs"]["empty output"]["usual"][0]
axes[0].axvline(floor, color=MUTED, lw=0.8, zorder=1); axes[0].text(floor + 0.8, ys[0] + 0.4, "empty output", color=INK2, fontsize=6.5, va="center")
axes[1].axvline(0, color=MUTED, lw=0.8, zorder=1)
axes[0].set_title("Usual F1 (%)"); axes[0].set_xlim(15, 80)
axes[1].set_title("MCC over canonical phones"); axes[1].set_xlim(-0.02, 0.6); axes[1].set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
axes[2].set_title("Insertion rate (%)"); axes[2].set_xlim(0, 130); axes[2].set_xticks([0, 50, 100])
axes[0].set_yticks(ys, [r[2] for r in ROWS5]); axes[0].set_ylim(-1.0, len(ROWS5) - 0.4)
for ax in axes:
    ax.tick_params(axis="y", length=0); ax.grid(axis="y", visible=False)
fig.tight_layout(pad=0.3, w_pad=0.9); fig.savefig(F / "rescore.pdf"); plt.close(fig)

# ---- Figure 6: the six test speakers. Paired differences per speaker under the usual F1, the strict F1 and MCC. ----------------------
SPK = AN["speakers"]
COMP = [("base, p=1", "base", "Base padded − base"), ("released, p=1", "released", "Released padded − released"),
        ("retrieval", "released", "Retrieval − released"), ("TIMIT B", "TIMIT A", "TIMIT B − TIMIT A"), ("released", "base", "Released − base")]
MEAS = [("usual F1", "Usual F1 (points)", 100), ("strict F1", "Strict F1 (points)", 100), ("MCC over places", "MCC (canonical phones)", 1)]
fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.0), sharey=True)
ys = list(range(len(COMP)))[::-1]
offs = [(-0.25 + 0.1 * i) for i in range(len(SPK))]
for ax, (field, title, scale) in zip(axes, MEAS):
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    for (a, b, lab), y in zip(COMP, ys):
        ds = [scale * (BS[a][sp][field] - BS[b][sp][field]) for sp in SPK]
        for dx, d in zip(offs, ds):
            dot(ax, d, y + dx, BLUE if d > 0 else ORANGE, size=3.6, z=3)
        pooled = scale * (BS[a]["pooled"][field] - BS[b]["pooled"][field])
        ax.plot([pooled, pooled], [y - 0.36, y + 0.36], color=INK, lw=1.4, zorder=4, solid_capstyle="butt")
    ax.set_title(title); ax.tick_params(axis="y", length=0); ax.grid(axis="y", visible=False)
axes[0].set_yticks(ys, [c[2] for c in COMP]); axes[0].set_ylim(-0.6, len(COMP) - 0.4)
axes[2].set_xlim(-0.32, 0.32)
handles = [Line2D([], [], marker="o", ls="none", mfc=BLUE, mec="white", ms=4.2, label="one speaker, difference > 0"),
           Line2D([], [], marker="o", ls="none", mfc=ORANGE, mec="white", ms=4.2, label="one speaker, difference < 0"),
           Line2D([], [], color=INK, lw=1.4, marker="|", ms=0, label="all six speakers pooled")]
fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=1.4)
fig.tight_layout(pad=0.3, w_pad=0.9, rect=(0, 0, 1, 0.85)); fig.savefig(F / "speakers.pdf"); plt.close(fig)

# ---- Appendix: the counts behind each F1. Under every rule TR + FA = E, so TR = R E, FA = E - TR and FR = TR (1/P - 1), from the
# stored precision and recall (make_tables.py checks that these are whole counts). A bar is 2TR + FA + FR; its first share is the F1.
O = {**Q["outputs"], "base, 1 random phones added": Q["padding"]["base"]["1.0"]}
RULES5 = [("usual", "Usual"), ("intermediate", "Interm."), ("strict", "Strict"), ("places only", "Canon."), ("heard phone", "Usual+d.")]
NAMES = {"released": "Released hypotheses", "retrieval": "Retrieval, re-implemented", "base": "Base recognizer", "empty output": "Empty output",
         "all 39 phones at each place": "All 39 phones at each place", "base, 1 random phones added": "Base + 1 random phone per phone",
         "other learners' errors": "Other learners' errors", "phone prior": "Phone prior", "KoelLabs/xlsr-english-01": "Koel Labs",
         TA: "TIMIT A", TB: "TIMIT B", HUP: "HuPER"}
E = {r: CO["substitutions"] + CO["deletions"] + (0 if r == "places only" else CO["insertions"]) for r, _ in RULES5}
SHOWN = ["base", "released", "retrieval", "base, 1 random phones added", "all 39 phones at each place", "empty output"]
SEG = [("2TR", "2 × true rejections", BLUE), ("FA", "false acceptances (errors missed)", ORANGE), ("FR", "false rejections", AQUA)]
fig, axes = plt.subplots(2, 3, figsize=(FULL, 2.9), sharex=True)
for ax, n in zip(axes.flat, SHOWN):
    for k, (r, lab) in enumerate(RULES5):
        f, p, rec = O[n][r]; tr = rec * E[r]; fa = E[r] - tr
        assert p or not tr, (n, r)
        fr = tr / p - tr if p else 0.0; tot = 2 * tr + fa + fr; y = len(RULES5) - 1 - k; x0 = 0
        for seg, _, color in SEG:
            v = {"2TR": 2 * tr, "FA": fa, "FR": fr}[seg] / tot
            ax.barh(y, v, left=x0, height=0.7, color=color, ec="white", lw=0.8); x0 += v
        ax.text(1.03, y, pc(f), fontsize=6.8, va="center", ha="left", color=INK, clip_on=False)
    ax.set_yticks(range(len(RULES5)), [lab for _, lab in RULES5][::-1]); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1], ["0", "", "1"]); ax.grid(False); ax.spines["left"].set_visible(False)
    ax.set_title(NAMES[n], fontsize=7)
fig.legend(handles=[Patch(color=c, label=lab) for _, lab, c in SEG], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=1.2)
fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=1.8, rect=(0, 0, 0.98, 0.93)); fig.savefig(F / "counts.pdf"); plt.close(fig)

# ---- Appendix: the precision-recall plane under the usual rule (filled) and the strict rule (open), with arrows between them. --------
fig, ax = plt.subplots(figsize=(HALF, 3.1))
r = [x / 400 for x in range(1, 401)]
for f in (0.2, 0.4, 0.6, 0.8):
    keep = [(100 * a, 100 * f * a / (2 * a - f)) for a in r if a > f / 2 + 1e-3 and f * a / (2 * a - f) <= 1.0]
    ax.plot(*zip(*keep), color=GRID, lw=0.8, zorder=0)
    ax.text(100 * f / (2 - f) - 1, 101.5, f"F1 = {int(100 * f)}", color=INK2, fontsize=6.3, ha="center", va="bottom", clip_on=False)
PI = (CO["substitutions"] + CO["deletions"]) / CO["canonical phones"]
ax.axhline(100 * PI, color=MUTED, lw=0.8, zorder=0)
ax.text(1.5, 100 * PI + 1.3, "rejecting canonical phones at random", color=INK2, fontsize=6.3, ha="left", va="bottom")
SHOW = [("released", BLUE, (2, 3.5), "left"), ("retrieval", BLUE, (2, 2.5), "left"), ("base", INK2, (2, -4), "left"),
        ("base, 1 random phones added", ORANGE, (-2.5, 3), "right"), ("all 39 phones at each place", ORANGE, (-2.5, -6.5), "right"),
        ("other learners' errors", AQUA, (2, -4.5), "left"), ("empty output", INK2, (-2.5, 0), "right")]
for n, color, (dx, dy), ha in SHOW:
    u, s = (100 * O[n]["usual"][2], 100 * O[n]["usual"][1]), (100 * O[n]["strict"][2], 100 * O[n]["strict"][1])
    if abs(u[0] - s[0]) + abs(u[1] - s[1]) > 1:
        ax.annotate("", xy=s, xytext=u, arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=color, lw=0.7, shrinkA=3.5, shrinkB=3.5), zorder=2)
    dot(ax, *u, color, size=5)
    ax.plot(*s, marker="o", ms=4.6, mfc="white", mec=color, mew=1.0, ls="none", zorder=4)
    ax.text(u[0] + dx, u[1] + dy, NAMES[n], color=INK, fontsize=6.6, ha=ha, va="center", zorder=5, bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85))
ax.legend(handles=[Line2D([], [], marker="o", ls="none", mfc=INK2, mec="white", ms=5, label="usual rule"),
                   Line2D([], [], marker="o", ls="none", mfc="white", mec=INK2, ms=4.6, label="strict rule")], loc="upper left", bbox_to_anchor=(0.0, 0.94))
ax.set_xlim(0, 101); ax.set_ylim(0, 101); ax.set_xticks(range(0, 101, 20)); ax.set_yticks(range(0, 101, 20))
ax.set_xlabel("recall (%): errors detected"); ax.set_ylabel("precision (%): rejections that are errors")
fig.tight_layout(pad=0.3); fig.savefig(F / "plane.pdf"); plt.close(fig)
print(sorted(p.name for p in F.glob("*.pdf")))
