# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""The merged paper's plotted figures (the overview is TikZ), drawn from results/ (see make_tables.py for where every file comes
from); nothing is computed here but means of stored numbers. One style for every figure: STIX (close to the text's Times), thin
marks, recessive grid, intervals as lines or bands, direct labels where they fit.

Colour follows the training labels, the same in every figure (palette checked for colour-vision deficiency with the dataviz
validator: worst pair ΔE 9.2 deutan): dictionary labels orange, hand labels (TIMIT, and the head distilled from it) blue,
contradictions aqua, the untouched base ink. Each series also has its own marker, so the figures read in greyscale.

Usage: python make_figures.py <paper folder>   Writes figures/*.pdf.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402  (matplotlib's own dependency)

paper = Path(sys.argv[1]); R, F, G = paper / "results", paper / "figures", paper / "generated"
F.mkdir(exist_ok=True)
INK, MUTED, GRID, PALE = "#191919", "#6b6a66", "#e3e2de", "#cfcdc8"
DICT, HAND, CONTRA = "#eb6834", "#2a78d6", "#1baf7a"
COL = 3.35  # one column, inches
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 7.5,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK,
                     "ytick.labelcolor": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                     "axes.axisbelow": True, "legend.frameon": False, "axes.titlesize": 7.5, "axes.titlecolor": INK, "hatch.linewidth": 0.5})
load = lambda name: json.loads((R / name).read_text(encoding="utf8"))
p1 = lambda name: load(f"p1/{name}")
mech = lambda name: load(f"mech/{name}")


def zero(ax, axis="x"):
    (ax.axvline if axis == "x" else ax.axhline)(0, color=MUTED, lw=0.7, ls=(0, (4, 3)), zorder=1)


def dot(ax, v, y, color, marker, ms=4.2, horizontal=True):
    """A point estimate with its 95 % interval; filled when the interval excludes zero."""
    strong = v[1] > 0 or v[2] < 0
    if horizontal:
        ax.plot([v[1], v[2]], [y, y], color=color, lw=1.1, solid_capstyle="butt", zorder=2)
        ax.plot(v[0], y, marker=marker, ms=ms, mfc=color if strong else "white", mec=color, mew=1.0, ls="none", zorder=3)
    else:
        ax.plot([y, y], [v[1], v[2]], color=color, lw=1.1, solid_capstyle="butt", zorder=2)
        ax.plot(y, v[0], marker=marker, ms=ms, mfc=color if strong else "white", mec=color, mew=1.0, ls="none", zorder=3)


def rows_axis(ax, labels):
    ax.set_yticks(range(len(labels)), labels); ax.invert_yaxis(); ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)


AN = load("analyses.json") if (R / "analyses.json").exists() else None

# ---- Figure: what each recognizer writes where a learner errs (analyses.json, written / all) --------------------------------------------
if AN:
    W = dict(AN["written"]["all"])
    if (R / "saa" / "timit-finetune.json").exists():  # the base fine-tuned on TIMIT (two seeds each), timit_finetune_eval.py's shares
        TW = load("saa/timit-finetune.json")["written"]
        for a, name in (("dictionary", "base on TIMIT, dictionary"), ("hand", "base on TIMIT, hand")):
            e, h = TW[a]["expected"]["value"], TW[a]["heard"]["value"]
            W[name] = {"dictionary phone": e, "phone heard": h, "something else": [1 - e[0] - h[0]] * 3}
    ROWS = [("base", "base (untouched)", INK), ("dictionary labels", "base fine-tuned, British, dictionary labels", DICT),
            ("contradictions", "base fine-tuned, British, contradictions", CONTRA),
            ("base on TIMIT, dictionary", "base fine-tuned on TIMIT, dictionary labels", DICT), ("base on TIMIT, hand", "base fine-tuned on TIMIT, hand labels", HAND),
            ("American control", "XLS-R trained, American, dictionary labels", DICT), ("TIMIT audio, dictionary labels", "XLS-R trained on TIMIT, dictionary labels", DICT),
            ("TIMIT audio, hand labels", "XLS-R trained on TIMIT, hand labels", HAND), ("TIMIT recognizer", "public TIMIT recognizer (XLS-R)", HAND)]
    ROWS = [r for r in ROWS if r[0] in W]
    fig, ax = plt.subplots(figsize=(COL, 2.75))
    for i, (a, label, color) in enumerate(ROWS):
        d, h, o = (100 * W[a][k][0] for k in ("dictionary phone", "phone heard", "something else"))
        ax.barh(i, d, height=0.62, color=color, edgecolor="white", lw=1.0)
        ax.barh(i, h, left=d, height=0.62, color="white", edgecolor=color, lw=1.0, hatch="//////")
        ax.barh(i, o, left=d + h, height=0.62, color=PALE, edgecolor="white", lw=1.0)
        lo, hi = (100 * W[a]["dictionary phone"][k] for k in (1, 2))
        ax.plot([lo, hi], [i, i], color=INK, lw=0.9, zorder=4)
        ax.text(d - 1.2, i, f"{d:.0f}", ha="right", va="center", fontsize=6.4, color="white" if color != INK else "white")
    rows_axis(ax, [r[1] for r in ROWS]); ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100])
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Share of the Archive learners' errors (%)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=MUTED, ec="white", label="dictionary phone"),
                       plt.Rectangle((0, 0), 1, 1, fc="white", ec=MUTED, hatch="//////", label="phone heard"),
                       plt.Rectangle((0, 0), 1, 1, fc=PALE, ec="white", label="something else")],
              loc="lower center", bbox_to_anchor=(0.3, 1.0), ncol=3, fontsize=6.6, handlelength=1.2, columnspacing=1.0, borderaxespad=0.2)
    fig.tight_layout(pad=0.3); fig.savefig(F / "written.pdf"); plt.close(fig)

# ---- Figure: the loss by phone class (analyses.json, classes) ---------------------------------------------------------------------------
if AN:
    CL = [("all", "all units"), ("θ", "/θ/"), ("ð", "/ð/"), ("h", "/h/"), ("ɹ", "/ɹ/"), ("other consonants", "other consonants"), ("vowels", "vowels")]
    SER = [("dictionary labels - base", "dictionary labels $-$ base", DICT, "o", -0.22), ("contradictions - dictionary labels", "contradictions $-$ dictionary labels", CONTRA, "^", 0.0),
           ("base + TIMIT recognizer - base", "base + TIMIT $-$ base", HAND, "s", 0.22)]
    fig, axes = plt.subplots(1, 2, figsize=(2 * COL, 2.25), sharex=True)
    for ax, (corpus, title) in zip(axes, (("new learners", "Archive learners (972)"), ("L2-ARCTIC", "L2-ARCTIC (24 learners, consonants)"))):
        C = AN["classes"][corpus]; rows = [(c, lab) for c, lab in CL if f"{c} | all errors" in C]
        for i, (c, _) in enumerate(rows):
            for key, _, color, marker, dy in SER:
                dot(ax, C[f"{c} | all errors"]["minus"][key], i + dy, color, marker)
        zero(ax); rows_axis(ax, [f"{lab} ({C[f'{c} | all errors']['errors']:,})".replace(",", " ") for c, lab in rows]); ax.set_title(title)
        ax.axhline(0.5, color=GRID, lw=0.8)
    axes[0].set_xlabel("Change in phone-stratified AUC"); axes[1].set_xlabel("Change in phone-stratified AUC")
    fig.legend(handles=[plt.Line2D([], [], color=c, marker=m, ms=4.2, mfc=c, lw=1.1, label=lab) for _, lab, c, m, _ in SER], loc="lower center", ncol=3,
               fontsize=6.8, bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=1.6)
    fig.tight_layout(pad=0.3, w_pad=1.0, rect=(0, 0.07, 1, 1)); fig.savefig(F / "classes.pdf"); plt.close(fig)

# ---- Figure: operating curves with thresholds set on natives (analyses.json, natives) --------------------------------------------------
if AN:
    NA = AN["natives"]; x = [100 * r for r in NA["rates (share of natives' correct productions flagged)"]]
    SER = [("base", "base", INK, "-", "o"), ("dictionary labels", "dictionary labels", DICT, "-", "o"), ("contradictions", "contradictions", CONTRA, (0, (4, 1.5)), "^"),
           ("base + TIMIT recognizer", "base + TIMIT", HAND, "-", "s"), ("base + head", "base + head", HAND, (0, (1.5, 1.2)), "v")]
    fig, axes = plt.subplots(1, 2, figsize=(2 * COL, 2.2))
    for ax, what, ylab in ((axes[0], "errors flagged", "Learners' errors flagged (%)"), (axes[1], "correct productions flagged", "Learners' correct productions flagged (%)")):
        for a, label, color, ls, marker in SER:
            v = np.array(NA[what][a]) * 100
            ax.fill_between(x, v[:, 1], v[:, 2], color=color, alpha=0.12, lw=0)
            ax.plot(x, v[:, 0], color=color, ls=ls, lw=1.3, marker=marker, ms=3.2, mfc="white", mec=color, mew=0.9, label=label)
        ax.set_xlim(0, x[-1] + 0.5); ax.set_xticks([0, 5, 10, 20, 30]); ax.set_ylim(0, None)
        ax.set_xlabel("Natives' correct productions flagged (%)"); ax.set_ylabel(ylab)
        ax.axvline(5, color=MUTED, lw=0.6, ls=":")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=6.8, bbox_to_anchor=(0.5, 0.0), handlelength=2.4, columnspacing=1.4)
    fig.tight_layout(pad=0.3, w_pad=1.2, rect=(0, 0.08, 1, 1)); fig.savefig(F / "natives.pdf"); plt.close(fig)

# ---- Figure: second opinions (second_opinion.json, referee.json, timit-labels.json) ----------------------------------------------------
SO, RF, TL = p1("second_opinion.json"), p1("referee.json"), p1("timit-labels.json")
held = lambda name: RF["held out (6), seed 0"][name]
ROWS = [("Fine-tuned, alone", None, None, None, None),
        ("dictionary labels", lambda: SO["minus"]["L2-ARCTIC, held out"]["with blank"]["neutral - base"], lambda: SO["minus"]["others, reliable"]["with blank"]["neutral - base"], DICT, "o"),
        ("contradictions", lambda: SO["minus"]["L2-ARCTIC, held out"]["with blank"]["synth - base"], lambda: SO["minus"]["others, reliable"]["with blank"]["synth - base"], CONTRA, "^"),
        ("Base + partner, dictionary labels", None, None, None, None),
        ("base fine-tuned, British", lambda: SO["minus"]["L2-ARCTIC, held out"]["with blank"]["base + neutral - base"], lambda: SO["minus"]["others, reliable"]["with blank"]["base + neutral - base"], DICT, "o"),
        ("XLS-R trained, British speech", lambda: SO["minus"]["L2-ARCTIC, held out"]["with blank"]["base + xlsr dictionary - base"], lambda: SO["minus"]["others, reliable"]["with blank"]["base + xlsr dictionary - base"], DICT, "D"),
        ("XLS-R trained, American speech", lambda: SO["minus"]["L2-ARCTIC, held out"]["with blank"]["base + xlsr american dictionary - base"], lambda: SO["minus"]["others, reliable"]["with blank"]["base + xlsr american dictionary - base"], DICT, "P"),
        ("XLS-R trained on TIMIT", lambda: held("base + dictionary - base"), lambda: TL["minus"]["972 learners"]["paper's score"]["base + dictionary - base"], DICT, "X"),
        ("Base + partner, hand labels", None, None, None, None),
        ("XLS-R trained on TIMIT", lambda: held("base + hand - base"), lambda: TL["minus"]["972 learners"]["paper's score"]["base + hand - base"], HAND, "X"),
        ("public TIMIT recognizer", lambda: SO["minus"]["L2-ARCTIC, held out"]["with blank"]["base + timit - base"], lambda: SO["minus"]["others, reliable"]["with blank"]["base + timit - base"], HAND, "s"),
        ("head distilled from it", lambda: SO["minus"]["L2-ARCTIC, held out, new sentences"]["with blank"]["base + head - base"], lambda: SO["minus"]["others, reliable"]["with blank"]["base + head - base"], HAND, "v")]
fig, axes = plt.subplots(1, 2, figsize=(2 * COL, 2.35), sharey=True)
for ax, col, title in ((axes[0], 1, "L2-ARCTIC, six held-out learners"), (axes[1], 2, "Archive learners (972)")):
    for i, row in enumerate(ROWS):
        if row[1] is None:
            continue
        dot(ax, row[col](), i, row[3], row[4])
    zero(ax); ax.set_title(title); ax.set_xlabel("Change in phone-stratified AUC from the base")
labels = [r[0] for r in ROWS]; rows_axis(axes[0], labels)
for t, r in zip(axes[0].get_yticklabels(), ROWS):
    if r[1] is None:
        t.set_fontweight("bold"); t.set_fontsize(6.8)
fig.tight_layout(pad=0.3, w_pad=1.0); fig.savefig(F / "opinions.pdf"); plt.close(fig)

# ---- Figure: activation patching, base into fine-tuned (saa/patching.json, METHODOLOGY.md §4.75) ----------------------------------------
PA = load("saa/patching.json")["patches"]
RDW = load("readings.json")["written at the 972 learners' errors (dictionary phone, phone heard)"] if (R / "readings.json").exists() else None
fig, axes = plt.subplots(1, 3 if RDW else 2, figsize=(2 * COL, 2.1), gridspec_kw={"width_ratios": [2.1, 1, 1.25] if RDW else [2.1, 1]})
axes[1].sharey(axes[0])
ax = axes[0]
for corpus, label, color, marker, ls in (("L2-ARCTIC", "L2-ARCTIC", INK, "o", "-"), ("new learners", "Archive", MUTED, "^", (0, (4, 1.5)))):
    L = list(range(1, 25)); v = np.array([PA[f"residual after layer {l}"][corpus]["R"] for l in L])
    ax.fill_between(L, v[:, 1], v[:, 2], color=color, alpha=0.12, lw=0)
    ax.plot(L, v[:, 0], color=color, ls=ls, lw=1.3, marker=marker, ms=3, mfc="white", mec=color, mew=0.8)
    ax.text(24.4, v[-1, 0] + (0.05 if corpus == "new learners" else -0.07), label, fontsize=6.4, va="center", color=INK)
ax.axhline(1, color=MUTED, lw=0.6, ls=":"); ax.axhline(0, color=MUTED, lw=0.6, ls=":")
ax.axvspan(8.5, 16.5, color=HAND, alpha=0.06, lw=0)
ax.text(12.5, 1.04, "layers 9–16", ha="center", fontsize=6.2, color=MUTED)
ax.set_xlim(0.5, 28); ax.set_xticks([1, 4, 8, 12, 16, 20, 24]); ax.set_xlabel("Residual stream patched after layer $\\ell$")
ax.set_ylabel("Share of the loss recovered, $R$"); ax.set_ylim(-0.1, 1.12)
ax = axes[1]
names = [str(l) for l in range(9, 17)] + ["9–16"]
for j, corpus, color, dx in ((0, "L2-ARCTIC", INK, -0.18), (1, "new learners", MUTED, 0.18)):
    for i, l in enumerate(list(range(9, 17)) + ["9-16"]):
        v = PA[f"attention {l}"][corpus]["R"]
        ax.plot([i + dx] * 2, v[1:], color=color, lw=1.0)
        ax.plot(i + dx, v[0], marker="o" if j == 0 else "^", ms=3.4, mfc=color if j == 0 else "white", mec=color, ls="none")
ax.axvline(7.5, color=GRID, lw=0.8)
ax.set_xticks(range(9), names, fontsize=6.2); ax.set_xlabel("Attention output patched, layer"); ax.axhline(0, color=MUTED, lw=0.6, ls=":")
ax.tick_params(labelleft=False)
if RDW:  # what the patched recognizer writes at the Archive learners' errors (readings.json)
    ax = axes[2]
    rows = [("fine-tuned", "fine-tuned"), ("residual after layer 4", "res. 4"), ("residual after layer 8", "res. 8"), ("residual after layer 12", "res. 12"),
            ("residual after layer 16", "res. 16"), ("residual after layer 24", "res. 24"), ("attention 9-16", "attn 9–16"), ("base", "base")]
    for i, (name, _) in enumerate(rows):
        v = [100 * x for x in RDW[name]["dictionary phone"]]
        color = DICT if name == "fine-tuned" else INK if name == "base" else MUTED
        ax.plot(v[1:], [i, i], color=color, lw=1.0); ax.plot(v[0], i, marker="o", ms=3.6, color=color, mfc=color, ls="none")
    rows_axis(ax, [r[1] for r in rows]); ax.tick_params(axis="y", labelsize=6.2)
    ax.set_xlabel("Dictionary phone at errors (%)", fontsize=6.8)
fig.tight_layout(pad=0.3, w_pad=0.8); fig.savefig(F / "patching.pdf"); plt.close(fig)

# ---- Figure: the attention window at inference (mech windows.json) --------------------------------------------------------------------
Wn = mech("windows.json")
SETN = [("3-1-8", "1–8"), ("3-9-16", "9–16"), ("3-17-24", "17–24"), ("3-1-24", "1–24"), ("12-1-8", "1–8"), ("12-9-16", "9–16"), ("12-17-24", "17–24"), ("12-1-24", "1–24")]
fig, ax = plt.subplots(figsize=(COL, 2.0))
for j, (corpus, color, marker, dx) in enumerate((("L2-ARCTIC", INK, "o", -0.16), ("new learners", MUTED, "^", 0.16))):
    for i, (s, _) in enumerate(SETN):
        v = Wn[s]["k-neutral-cl11-s0"][corpus]["gain of the limit, beyond the base's"]
        dot(ax, v, i + dx, color, marker, ms=3.8, horizontal=False)
    ax.plot([], [], marker=marker, color=color, mfc=color if j == 0 else "white", ls="none", ms=3.8, label={"L2-ARCTIC": "L2-ARCTIC", "new learners": "Archive learners (972)"}[corpus])
zero(ax, "y"); ax.axvline(3.5, color=GRID, lw=0.8)
ax.set_xticks(range(len(SETN)), [n for _, n in SETN], fontsize=6.4); ax.grid(axis="x", visible=False)
ax.text(1.5, 1.02, "$k=3$ ($\\pm$60 ms)", transform=ax.get_xaxis_transform(), ha="center", fontsize=6.6)
ax.text(5.5, 1.02, "$k=12$ ($\\pm$240 ms)", transform=ax.get_xaxis_transform(), ha="center", fontsize=6.6)
ax.set_xlabel("Layers whose attention is limited"); ax.set_ylabel("Gain beyond the base's, $G$")
ax.legend(loc="upper left", fontsize=6.4, handletextpad=0.2)
fig.tight_layout(pad=0.3); fig.savefig(F / "window.pdf"); plt.close(fig)

# ---- Appendix: output drift against detection lost (mech drift-kl.json) ---------------------------------------------------------------
K = mech("drift-kl.json")


def family(run):
    if "head" in run:
        return "head"
    if run.startswith("wise-"):
        return "wise"
    if run.startswith("l-asr"):
        return "asr"
    if "synth" in run or "wide" in run:
        return "synth"
    return "dict"


FAMS = [("head", "output layer alone", "o", INK), ("wise", "weight interpolations", "D", MUTED), ("dict", "dictionary labels, all layers", "s", DICT),
        ("synth", "contradictions", "^", CONTRA), ("asr", "English ASR encoder", "v", HAND)]
fig, ax = plt.subplots(figsize=(COL, 2.2))
for key, label, marker, color in FAMS:
    pts = [(v["learners"], v["auc lost"]) for r, v in K["recognizers"].items() if family(r) == key]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], ls="none", marker=marker, ms=4.2, mfc=color, mec="white", mew=0.5, label=f"{label} ({len(pts)})")
ax.set_xscale("log"); ax.set_xlim(0.018, 3); ax.set_ylim(0, 0.052)
ax.set_xticks([0.03, 0.1, 0.3, 1, 2], ["0.03", "0.1", "0.3", "1", "2"])
ax.set_xlabel(r"Mean frame KL$(p_{\mathrm{base}}\,\|\,p_{\mathrm{run}})$ on L2-ARCTIC (nats)"); ax.set_ylabel("AUC lost (base $-$ run)")
ax.text(0.02, 0.97, f"Spearman {K['spearman with the auc lost']['learners']:+.2f}", transform=ax.transAxes, va="top", fontsize=6.8)
ax.legend(loc="lower right", fontsize=5.8, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.25)
fig.tight_layout(pad=0.3); fig.savefig(F / "kl.pdf"); plt.close(fig)

# ---- Appendix: wrong against right, layer by layer (mech latent-errors.json) -------------------------------------------------------------
E = mech("latent-errors.json")
fig, ax = plt.subplots(figsize=(COL, 2.2))
for run, label, color, marker, ls in (("base", "base", INK, "o", "-"), ("k-neutral-cl11-s0", "dictionary labels", DICT, "s", "-"), ("k-synth-cl11-s0", "contradictions", CONTRA, "^", (0, (4, 2))),
                                      ("timit-xlsr", "TIMIT recognizer", HAND, "D", "-"), ("x-xlsr-us3-s0", "its encoder, dictionary labels", DICT, "v", (0, (1, 1.5)))):
    ax.plot(range(25), [v[0] for v in E[run]["oracle"]], color=color, ls=ls, lw=1.2, marker=marker, ms=3, markevery=4, mfc="white", mec=color, label=label)
ax.set_xlabel("Layer (0: encoder input)"); ax.set_ylabel("AUC, wrong against right"); ax.set_xlim(-0.5, 24.5); ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
ax.legend(loc="lower right", fontsize=6.2, handlelength=2.6)
fig.tight_layout(pad=0.3); fig.savefig(F / "layers.pdf"); plt.close(fig)

# ---- Appendix: silence probe (generated/silence.json, written by tables_mech.py) -----------------------------------------------------
SUM = json.loads((G / "silence.json").read_text(encoding="utf8"))
ORDER = [("base", "base", INK, "o"), ("dict", "dictionary labels", DICT, "o"), ("plain", "no splice", DICT, "s"), ("synth", "contradictions", CONTRA, "^"),
         ("mute", "contradictions with removals*", CONTRA, "v"), ("lim", "no splice, trained with the limit", DICT, "D"), ("cl", "contradictions and limit", CONTRA, "D"),
         ("timit", "TIMIT recognizer", HAND, "s"), ("us", "its encoder, American dictionary", DICT, "P"), ("uk", "its encoder, British dictionary", DICT, "X"),
         ("koel", "Koel Labs' recognizer", MUTED, "o"), ("koellim", "limit, from Koel Labs' encoder", MUTED, "D")]
fig, ax = plt.subplots(figsize=(COL, 2.3))
for i, (k, lab, color, marker) in enumerate(ORDER):
    v = SUM[k]["kept"]; ax.plot([v[1], v[2]], [i, i], color=color, lw=1.1); ax.plot(v[0], i, marker=marker, color=color, ms=4, mfc="white", mec=color, ls="none")
ax.axvline(SUM["base"]["kept"][0], color=MUTED, lw=0.6, ls=(0, (3, 2))); rows_axis(ax, [o[1] for o in ORDER]); ax.set_xlabel("Silenced sounds still written (share)")
fig.tight_layout(pad=0.3); fig.savefig(F / "silence.pdf"); plt.close(fig)

# ---- Appendix: training with the limit, every paired difference from the base (mech) --------------------------------------------------
AM, TM, T1M, HM, OM = (mech(f)["minus"] for f in ("attend.json", "two-readings.json", "two-readings-s1.json", "head-control.json", "other-encoder.json"))
ROWS = [("Single recognizers", None, None), ("no-splice control", AM, "free control - base"), ("output layer trained alone", HM, "output layer only - base"),
        ("trained with the limit", AM, "trained with the limit - base"), ("contradictions and limit", AM, "contradictions, trained with the limit - base"),
        ("Means of two scores", None, None), ("limited + free, seed 0", TM, "limited run + free run - base"), ("limited + free, seed 1", T1M, "limited run + free run - base"),
        ("limited run read twice", TM, "its two readings - base"), ("base + free", HM, "base + free run - base"), ("output layer alone + free", HM, "output layer only + free run - base"),
        ("two free seeds", TM, "two free seeds - base"), ("Second encoder (English ASR)", None, None), ("free run", OM, "free run - base"),
        ("trained with the limit", OM, "limited run - base"), ("limited + free", OM, "limited run + free run - base")]
fig, axes = plt.subplots(1, 2, figsize=(COL, 3.2), sharey=True)
for ax, corpus, title in ((axes[0], "L2-ARCTIC", "L2-ARCTIC"), (axes[1], "new learners", "Archive learners (972)")):
    for i, (label, src, key) in enumerate(ROWS):
        if src is not None:
            dot(ax, src[key][corpus], i, INK, "o", ms=3.6)
    zero(ax); ax.set_title(title); ax.tick_params(axis="x", labelsize=6)
rows_axis(axes[0], [r[0] for r in ROWS])
for t, r in zip(axes[0].get_yticklabels(), ROWS):
    t.set_fontsize(6.2)
    if r[1] is None:
        t.set_fontweight("bold")
fig.supxlabel("Difference of AUC from the base", fontsize=7)
fig.tight_layout(pad=0.3, w_pad=0.5); fig.savefig(F / "forest.pdf"); plt.close(fig)

# ---- Appendix: partner weight chosen in hindsight (p1 weights.json) --------------------------------------------------------------------
WT = p1("weights.json"); L = WT["lambdas"]
fig, axes = plt.subplots(1, 2, figsize=(COL, 1.9), sharey=True)
for ax, (test, title) in zip(axes, (("new learners", "Archive learners (972)"), ("L2-ARCTIC", "L2-ARCTIC (24)"))):
    for name, label, color, style, marker in (("TIMIT", "TIMIT recognizer", HAND, "-", "s"), ("British control", "British control", DICT, (0, (4, 1.5)), "D"), ("American control", "American control", DICT, "-", "P")):
        v = np.array(WT[test][name]["minus lambda 0"])
        ax.fill_between(L, v[:, 1], v[:, 2], color=color, alpha=0.12, lw=0)
        ax.plot(L, v[:, 0], color=color, ls=style, lw=1.2, marker=marker, markevery=[4, 10, 16], ms=3.6, mfc="white", mec=color, mew=0.9, label=label)
    zero(ax, "y"); ax.axvline(0.5, color=MUTED, lw=0.6, ls=":")
    ax.set_title(title, fontsize=7); ax.set_xticks([0, 0.5, 1], ["0", ".5", "1"]); ax.set_xlim(0, 1)
axes[0].set_ylabel("Change in AUC from the base", fontsize=7); fig.supxlabel(r"weight of the partner, $\lambda$", fontsize=7, y=0.02)
axes[1].legend(loc="lower left", fontsize=5.8, handlelength=2.2, labelspacing=0.25, borderaxespad=0.2)
fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0.04, 1, 1)); fig.savefig(F / "weights.pdf"); plt.close(fig)

# ---- Appendix: by first language (p1 extra.json) --------------------------------------------------------------------------------------
L1 = p1("extra.json")["by_first_language"]
fig, ax = plt.subplots(figsize=(COL, 2.2))
for i, (k, v) in enumerate(L1.items()):
    dot(ax, v["neutral - base"], i - 0.15, DICT, "o"); dot(ax, v["synth - neutral"], i + 0.15, CONTRA, "^")
zero(ax); rows_axis(ax, [f"{k.capitalize()} ({v['errors']})" for k, v in L1.items()]); ax.set_xlabel("Change in AUC, L2-ARCTIC")
fig.legend(handles=[plt.Line2D([], [], color=c, marker=m, ms=4, lw=1.1, label=t) for c, m, t in ((DICT, "o", "dictionary labels $-$ base"), (CONTRA, "^", "contradictions $-$ dictionary labels"))],
           loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=6, handlelength=1.6)
fig.tight_layout(pad=0.3, rect=(0, 0.09, 1, 1)); fig.savefig(F / "languages.pdf"); plt.close(fig)

# ---- Appendix: inside the score (p1 figure_data.json): posteriors, percentiles, points -------------------------------------------------
FD = p1("figure_data.json"); PAIRS = [(p["expected"], p["heard"]) for p in FD["pairs"]]
REC = [("base", "base"), ("fine-tuned", "fine-tuned,\ndictionary labels"), ("TIMIT", "TIMIT\nrecognizer")]
SHOW, HALF = 3, FD["half window, frames"]; cut = slice(HALF - SHOW, HALF + SHOW + 1)
fig, axes = plt.subplots(2, 3, figsize=(COL, 3.05), sharex=True, sharey=True)
for row, kind in enumerate(("errors", "correct")):
    for col, (name, title) in enumerate(REC):
        ax = axes[row, col]; M = []
        for c, h in PAIRS:
            v = np.array(FD["posteriors"][f"{c} {h}"][kind][name])[:, cut]; M += [v[0], v[1]]
        M = np.array(M)
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto", interpolation="nearest", extent=(-SHOW - 0.5, SHOW + 0.5, len(M) - 0.5, -0.5))
        for r, xv in enumerate(M[:, SHOW]):
            ax.text(0, r, f"{xv:.2f}".lstrip("0"), ha="center", va="center", fontsize=5, color="white" if xv > 0.55 else INK)
        for r in range(2, len(M), 2):
            ax.axhline(r - 0.5, color="white", lw=1.2)
        ax.grid(False); ax.tick_params(length=0, pad=1.5)
        for s in ax.spines.values():
            s.set_visible(False)
        if row == 0:
            ax.set_title(title, fontsize=6.6, linespacing=1.0)
    axes[row, 0].set_yticks(range(2 * len(PAIRS)), [lab for c, h in PAIRS for lab in (f"/{c}/", f"[{h}]")], fontsize=6.6)
    axes[row, 0].set_ylabel({"errors": "learners' errors\n/X/ heard as [Y]", "correct": "correct\nproductions of /X/"}[kind], fontsize=6.6, linespacing=1.0)
for ax in axes[1]:
    ax.set_xticks([-2, 0, 2], ["−40", "0", "+40"], fontsize=6)
axes[1, 1].set_xlabel("ms from the frame aligned with /X/", fontsize=6.6, labelpad=1)
cb = fig.colorbar(im, ax=axes, fraction=0.035, pad=0.02, ticks=[0, 0.5, 1]); cb.ax.tick_params(labelsize=6, length=2); cb.outline.set_visible(False)
cb.set_label("posterior", fontsize=6.6, labelpad=1)
fig.subplots_adjust(left=0.2, right=0.86, top=0.9, bottom=0.11, wspace=0.08, hspace=0.08); fig.savefig(F / "posteriors.pdf"); plt.close(fig)

P = FD["percentiles"]; PARTNERS = [("fine-tuned", "fine-tuned,\ndictionary labels"), ("American control", "American\ncontrol"), ("TIMIT", "TIMIT\nrecognizer")]
fig, axes = plt.subplots(1, 3, figsize=(COL, 1.62), sharey=True)
for ax, (name, title) in zip(axes, PARTNERS):
    Hm = np.array(P[name]["histogram (base rows, partner columns), weighted"]).reshape(10, 2, 10, 2).sum((1, 3))
    im = ax.imshow(Hm.T, origin="lower", extent=(0, 1, 0, 1), cmap="Blues", norm=matplotlib.colors.LogNorm(vmin=1e-3, vmax=0.3, clip=True), interpolation="nearest")
    ax.axvline(0.8, color=INK, lw=0.6, ls=(0, (3, 2))); ax.axhline(0.8, color=INK, lw=0.6, ls=(0, (3, 2)))
    xx = P[name]
    ax.text(0.4, 0.9, f"{100 * xx['errors in the top fifth of the partner, not of the base']:.1f} %", ha="center", va="center", fontsize=6, color=INK)
    ax.text(0.9, 0.4, f"{100 * xx['errors in the top fifth of the base, not of the partner']:.1f} %", ha="center", va="center", fontsize=6, color=INK, rotation=90)
    ax.set_title(f"{title}\n$\\rho$ = {xx['rank correlation over errors']:.2f}", fontsize=6.4, linespacing=1.0)
    ax.set_xticks([0, 0.5, 1], ["0", ".5", "1"], fontsize=6); ax.set_yticks([0, 0.5, 1], ["0", ".5", "1"], fontsize=6); ax.grid(False); ax.tick_params(length=2, pad=1)
axes[0].set_ylabel(r"$F_\varphi$, partner", fontsize=6.8, labelpad=1); axes[1].set_xlabel(r"$F_\varphi$, base", fontsize=6.8, labelpad=1)
cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02, ticks=[0.001, 0.01, 0.1]); cb.ax.set_yticklabels(["0.1 %", "1 %", "10 %"]); cb.ax.minorticks_off()
cb.ax.tick_params(labelsize=5.5, length=2); cb.outline.set_visible(False); cb.set_label("weighted share of errors", fontsize=6.2, labelpad=1)
fig.subplots_adjust(left=0.1, right=0.87, top=0.76, bottom=0.17, wspace=0.12); fig.savefig(F / "percentiles.pdf"); plt.close(fig)

fig, axes = plt.subplots(3, 4, figsize=(2 * COL + 0.25, 3.7))
for col, (c, h) in enumerate(PAIRS):
    Ept = FD["points"][f"{c} {h}"]
    for row, (name, title) in enumerate(REC):
        ax = axes[row, col]; xx = Ept[name]
        for kind, marker, face, edge, size, z in ((f"{h} heard {h}", "^", "none", DICT, 9, 2), (f"{c} heard {c}", "o", "none", HAND, 9, 2), (f"{c} heard {h}", "o", INK, INK, 4, 3)):
            pts = np.array(xx[kind]); ax.scatter(pts[:, 0], pts[:, 1], s=size, marker=marker, facecolors=face, edgecolors=edge, linewidths=0.45, alpha=0.75 if face == "none" else 0.6, zorder=z)
        for kind, marker, color in ((f"{h} heard {h}", "^", DICT), (f"{c} heard {c}", "o", HAND), (f"{c} heard {h}", "D", INK)):
            ax.plot(*np.mean(xx[kind], 0), marker=marker, ms=7, mfc="white", mec=color, mew=1.6, ls="none", zorder=5)
        t = xx["position of the errors, 0 = correct h, 1 = correct c"]
        ax.set_xlabel(f"position {t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]", fontsize=6.4, labelpad=1.5)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(True)
        if row == 0:
            ax.set_title(f"/{c}/ heard as [{h}] ({Ept['tokens'][f'{c} heard {h}']} errors)")
        if col == 0:
            ax.set_ylabel(title.replace("\n", " "), fontsize=7)
fig.legend(handles=[plt.Line2D([], [], ls="none", marker="o", ms=4, mfc="none", mec=HAND, label="/X/ heard as [X]"),
                    plt.Line2D([], [], ls="none", marker="^", ms=4, mfc="none", mec=DICT, label="/Y/ heard as [Y]"),
                    plt.Line2D([], [], ls="none", marker="o", ms=3, mfc=INK, mec=INK, label="/X/ heard as [Y] (error)"),
                    plt.Line2D([], [], ls="none", marker="D", ms=5.5, mfc="white", mec=INK, mew=1.4, label="means (large marks)")],
           loc="lower center", ncol=4, fontsize=6.6, bbox_to_anchor=(0.5, 0.0), handletextpad=0.2, columnspacing=1.0)
fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.5, rect=(0, 0.05, 1, 1)); fig.savefig(F / "points.pdf"); plt.close(fig)

# ---- Method: the splice, on one word --------------------------------------------------------------------------------------------------
PHONES = ["θ", "ɪ", "ŋ", "k"]; WIDTH = [1.5, 1.0, 1.2, 1.0]
fig, ax = plt.subplots(figsize=(COL, 1.95)); ax.axis("off"); ax.set_xlim(-2.35, 6.75); ax.set_ylim(-0.35, 6.2)
for y, title, piece, labels, predicts in ((4.5, "recording", None, PHONES, "yes"), (2.4, "dictionary labels", ("θ′", "#fbe0d4", DICT), PHONES, "yes"),
                                          (0.3, "contradiction", ("s", "#d3f1e5", CONTRA), ["s", *PHONES[1:]], "no")):
    x0 = 0; ax.text(-0.2, y + 0.45, title, ha="right", va="center"); ax.text(-0.2, y - 0.38, "label", ha="right", va="center", color=MUTED)
    for k, (sound, w) in enumerate(zip(PHONES, WIDTH)):
        own = piece and k == 0
        ax.add_patch(plt.Rectangle((x0 + 0.03, y), w - 0.06, 0.9, fc=piece[1] if own else "#eeeeee", ec=piece[2] if own else MUTED, lw=1.4 if own else 0.6))
        ax.text(x0 + w / 2, y + 0.45, piece[0] if own else sound, ha="center", va="center", fontsize=9)
        ax.text(x0 + w / 2, y - 0.38, labels[k], ha="center", va="center", fontsize=9, color=INK, fontweight="bold" if labels[k] != sound else None)
        x0 += w
    ax.text(5.75, y + 0.2, predicts, ha="center", va="center")
ax.text(2.35, 5.85, "“think”, one speaker", ha="center", va="center", color=INK); ax.text(5.75, 5.85, "word predicts\nthe label?", ha="center", va="center", color=MUTED, fontsize=6.8)
fig.tight_layout(pad=0.1); fig.savefig(F / "splice.pdf"); plt.close(fig)
# ---- Appendix: errors caught with oracle per-phone thresholds (p1 second_opinion.json, curve; no intervals) ------------------------------
curve = SO["curve"]; x = [100 * r for r in curve["right productions flagged"]]
fig, ax = plt.subplots(figsize=(COL, 2.2))
for arm, label, color, style, marker in (("base", "base", INK, "-", "o"), ("neutral", "fine-tuned, dictionary labels", DICT, "-", "o"),
                                         ("base + timit", "base + TIMIT", HAND, "-", "s"), ("base + head", "base + head", HAND, (0, (1.5, 1.2)), "v")):
    ax.plot(x, [100 * v for v in curve[arm]], color=color, ls=style, lw=1.3, marker=marker, ms=3.4, mfc="white", mec=color, mew=0.9, label=label)
ax.set_xlabel("Learners' correct productions flagged (%)"); ax.set_ylabel("Errors caught (%)"); ax.set_xlim(0, 30.5); ax.set_ylim(0, None)
ax.legend(loc="lower right", fontsize=6.4, handlelength=2.6, labelspacing=0.3)
fig.tight_layout(pad=0.3); fig.savefig(F / "caught.pdf"); plt.close(fig)
print(sorted(p.name for p in F.glob("*.pdf")))
