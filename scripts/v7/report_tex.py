"""Figures (PDF) and tables (.tex) for the LaTeX final report, from the same stats as the artifact.
-> docs/final/report_tex/figures/*.pdf|jpg, docs/final/report_tex/tables/*.tex
Run scripts/v7/artifact_stats.py first (and artifact_page.py once, for the frames in docs/final/artifact/site/img)."""
import json, os, shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "docs/final/report_tex"
FIG, TAB = f"{OUT}/figures", f"{OUT}/tables"
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
A = json.load(open("runs_v7/analysis/artifact_stats.json"))
S = json.load(open("runs_v7/analysis/report_stats.json"))
N, F = A["bal"], A["fair"]
R5 = "test_id+obj+phys+family+pos"
JC, DC, OC, GC, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#9a9a93", "#1f1f1f", "#6b6b6b"
t = lambda c, m: c[m]["top1"]
v2 = lambda x: f"{x:.2f}".replace("0.", ".", 1)

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                     "font.size": 9, "axes.edgecolor": "#888888", "axes.linewidth": .7, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 2.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
                     "grid.color": "#e6e6e6", "grid.linewidth": .6, "axes.axisbelow": True, "legend.frameon": False,
                     "hatch.color": "white", "hatch.linewidth": 1.0, "pdf.fonttype": 42})
w = .36


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight", pad_inches=.02); plt.close(fig)


def label_bars(ax, xs, vs, fs=6.8, stars=()):
    for k, (x, v) in enumerate(zip(xs, vs)):
        ax.text(x, v - .015, v2(v) + ("*" if k in stars else ""), ha="center", va="top", fontsize=fs, color="white", fontweight="bold")


# ---------------------------------------------------------------- images
IMG = "docs/final/artifact/site/img"
for f in sorted(os.listdir(IMG)):
    if f.endswith(".jpg"): shutil.copy(f"{IMG}/{f}", f"{FIG}/{f}")

# ---------------------------------------------------------------- Fig: headline bars per test set
SETS = [("test_id", "In\ndistribution"), ("test_obj", "New\nobjects"), ("test_phys", "New\nphysics"), ("test_family", "New scene\nfamily"),
        ("test_pos", "New\npositions"), ("test_lang", "New\nphrasings"), ("test_cam", "New\ncamera"), ("P5", "All scene\ntests")]
fig, ax = plt.subplots(figsize=(6.6, 2.35))
for i, (k, lab) in enumerate(SETS):
    c = N[f"{k}|all"]; x = i + (.45 if k == "P5" else 0)
    ax.bar(x - w / 2, t(c, "direct"), w, color=DC, label="Direct classifier" if i == 0 else None)
    ax.bar(x + w / 2, t(c, "ft"), w, color=JC, label="JEPA (ours)" if i == 0 else None)
    ax.plot([x - w, x + w], [t(c, "oracle")] * 2, color=OC, lw=1.6, label="Oracle (true end state)" if i == 0 else None)
    label_bars(ax, [x - w / 2, x + w / 2], [t(c, "direct"), t(c, "ft")], stars=(1,) if c["p"] < .05 else ())
ax.axvline(6.73, color="#bbbbbb", lw=.7, ls=(0, (3, 2)))
ax.axhline(N["P5|all"]["random"], color=GC, lw=.9, ls=(0, (1, 1.5)), label="Random pick")
ax.set_xticks([i + (.45 if k == "P5" else 0) for i, (k, _) in enumerate(SETS)]); ax.set_xticklabels([l for _, l in SETS], fontsize=7.6)
ax.set_ylim(0, .9); ax.set_yticks([0, .2, .4, .6, .8]); ax.set_ylabel("Selection success")
ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=4, fontsize=7.6, handlelength=1.4, columnspacing=1.4)
save(fig, "fig_main")

# ---------------------------------------------------------------- Fig: encoders
EN = [("v7_dinov2_s_seed0", "DINOv2-S\n22M, image"), ("v7_dinov3_b", "DINOv3-B\n86M, image"),
      ("v7_vjepa2_l", "V-JEPA 2-L\n300M, video"), ("v7_vjepa21_g", "V-JEPA 2.1-G\n1.8B, video")]
g1 = lambda run, m, g: S["runs"][run][m][f"{g}|all"]["top1"]
pr = lambda r, g, st="all": S["paired"][r][f"{g}|{st}"]
fig, ax = plt.subplots(figsize=(3.6, 2.2))
for i, (r, lab) in enumerate(EN):
    d, j, o = g1(r, "direct", R5), g1(r, "ft", R5), g1(r, "oracle", R5)
    ax.bar(i - w / 2, d, w, color=DC, label="Direct classifier" if i == 0 else None)
    ax.bar(i + w / 2, j, w, color=JC, label="JEPA (ours)" if i == 0 else None)
    ax.plot([i - w, i + w], [o, o], color=OC, lw=1.6, label="Oracle" if i == 0 else None)
    label_bars(ax, [i - w / 2, i + w / 2], [d, j], fs=6.3, stars=(1,) if pr(r, R5)["p"] < .05 else ())
ax.set_xticks(range(len(EN))); ax.set_xticklabels([l for _, l in EN], fontsize=6.8)
ax.set_ylim(0, .8); ax.set_yticks([0, .2, .4, .6]); ax.set_ylabel("Selection success")
ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=3, fontsize=7, handlelength=1.3, columnspacing=1)
save(fig, "fig_encoders")

# ---------------------------------------------------------------- Fig: does it use the scene?
fig, ax = plt.subplots(figsize=(3.6, 2.2))
bw = .19
for i, pool in enumerate(("own", "scene")):
    c = F[f"bal|{pool}|P5|all"]
    bars = [(c["direct"], DC, False, "Direct, correct image"), (c["wrong_direct"], DC, True, "Direct, another scene's image"),
            (c["jepa"], JC, False, "JEPA, correct image"), (c["wrong_jepa"], JC, True, "JEPA, another scene's image")]
    for j, (v, col, hatch, lb) in enumerate(bars):
        x = i + (j - 1.5) * (bw + .02)
        ax.bar(x, v, bw, color=col, alpha=.38 if hatch else 1, hatch="////" if hatch else None, edgecolor=col, lw=.6, label=lb if i == 0 else None)
        ax.text(x, v + .012, v2(v), ha="center", va="bottom", fontsize=6.5)
    ax.plot([i - .48, i + .48], [c["random"]] * 2, color=GC, lw=.9, ls=(0, (1, 1.5)), label="Random pick" if i == 0 else None)
ax.set_xticks([0, 1]); ax.set_xticklabels(["64 candidates\n(standard)", "256 candidates\n(all in the scene)"], fontsize=7.4)
ax.set_ylim(0, .8); ax.set_yticks([0, .2, .4, .6]); ax.set_ylabel("Selection success")
ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2, fontsize=6.8, handlelength=1.3, columnspacing=1)
save(fig, "fig_shortcut")


# ---------------------------------------------------------------- Table: main results (booktabs)
def pair(c):
    d, j, sig = t(c, "direct"), t(c, "ft"), c["p"] < .05
    D, J = v2(d), v2(j)
    if j > d: J = f"\\textbf{{{J}}}" + ("$^{*}$" if sig else "")
    elif d > j: D = f"\\textbf{{{D}}}" + ("$^{*}$" if sig else "")
    return D, J


SUB = ("test_obj", "test_phys", "test_family", "test_pos", "test_lang", "test_cam")
ROWS = [("val", "Validation"), None, ("test_id", "In distribution"), "Scene changes", ("test_obj", "New objects"), ("test_phys", "New physics"),
        ("test_family", "New scene family"), ("test_pos", "New positions"), "Input changes", ("test_lang", "New phrasings"), ("test_cam", "New camera"), None,
        ("P5", "All scene tests"), ("all", "All seven test sets")]
L = ["\\begin{tabular}{@{}l r c c c c c c c c@{}}", "\\toprule",
     " & & & & \\multicolumn{2}{c}{All instructions} & \\multicolumn{2}{c}{One-step} & \\multicolumn{2}{c}{Two-step} \\\\",
     "\\cmidrule(lr){5-6} \\cmidrule(lr){7-8} \\cmidrule(l){9-10}",
     "Test set & $n$ & Random & Oracle & Direct & JEPA & Direct & JEPA & Direct & JEPA \\\\", "\\midrule"]
for r in ROWS:
    if r is None: L.append("\\midrule"); continue
    if isinstance(r, str): L.append(f"\\multicolumn{{10}}{{@{{}}l}}{{\\textit{{{r}}}}} \\\\"); continue
    k, name = r; c, o, tw = N[f"{k}|all"], N[f"{k}|one"], N[f"{k}|two"]
    L.append(" & ".join([("\\quad " if k in SUB else "") + name, str(c["n"]), v2(c["random"]), v2(t(c, "oracle")), *pair(c), *pair(o), *pair(tw)]) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{TAB}/tab_main.tex", "w").write("\n".join(L) + "\n")
print("ok", sorted(x for x in os.listdir(FIG) if x.endswith(".pdf")), sorted(os.listdir(TAB)))
