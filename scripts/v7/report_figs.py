"""Figures for the final report, from runs_v7/analysis/report_stats.json and docs/final/examples.
    .venv/bin/python scripts/v7/report_figs.py   ->  docs/final/figs/*.png
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

S = json.load(open("runs_v7/analysis/report_stats.json"))
OUT = "docs/final/figs"; os.makedirs(OUT, exist_ok=True)
EX = "docs/final/examples"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
MAIN = "v7b_dinov2_s"
COL = {"oracle": "#9e9e9e", "pred": "#9ecae1", "ft": "#2171b5", "direct": "#e6550d"}
LAB = {"oracle": "Oracle (true end frame)", "pred": "JEPA, frozen scorer", "ft": "JEPA, fine-tuned scorer", "direct": "Direct classifier"}
SPL = ["test_id", "test_obj", "test_phys", "test_family", "test_pos", "test_lang", "test_cam"]
SPN = {"val": "val", "test_id": "In-dist.", "test_obj": "New\nobjects", "test_phys": "New\nphysics", "test_family": "New\nfamily",
       "test_pos": "New\npositions", "test_lang": "New\nphrasings", "test_cam": "New\ncamera"}


def fig_examples():
    meta = json.load(open(f"{EX}/examples.json"))
    keys = ["tower", "drawer", "compound"]
    fig, axs = plt.subplots(len(keys), 3, figsize=(5.0, 1.95 * len(keys)), gridspec_kw=dict(hspace=0.42, wspace=0.05))
    for r, k in enumerate(keys):
        m = meta[k]
        for c, (f, t) in enumerate([("start", "start frame"), ("mid", f"after step 1 ({m['acts'][0]})"), ("final", f"after step 2 ({m['acts'][1]})")]):
            ax = axs[r, c]; ax.imshow(plt.imread(f"{EX}/{k}_{f}.jpg")); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values(): sp.set_visible(False)
            ax.set_xlabel(t, fontsize=7.5, labelpad=2)
        axs[r, 1].set_title(f"“{m['text']}”", fontsize=8, pad=4, style="italic")
    fig.savefig(f"{OUT}/fig1_examples.png", bbox_inches="tight"); plt.close(fig)


def box(ax, x, y, w, h, text, fc, ec="#333", fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, dashed=False):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333", ls="--" if dashed else "-",
                                                         shrinkA=0, shrinkB=0, mutation_scale=8))


def fig_arch():
    FZ, TR, FT = "#eeeeee", "#c6dbef", "#ffffff"
    fig, ax = plt.subplots(figsize=(6.6, 3.1)); ax.set_xlim(-0.2, 16.9); ax.set_ylim(0, 7.6); ax.axis("off")
    fs = 6.5
    def b(x, y, w, t, fc, bold=False, h=0.9): box(ax, x, y, w, h, t, fc, fs=fs, bold=bold)
    # inputs
    b(0.0, 5.0, 1.9, "start\nframe", FT); b(2.4, 5.0, 1.9, "DINOv2-S\nfrozen", FZ, True)
    b(4.8, 5.0, 1.7, "z₀\n256 × 384", FT); arrow(ax, 1.9, 5.45, 2.4, 5.45); arrow(ax, 4.3, 5.45, 4.8, 5.45)
    b(0.0, 0.4, 1.9, "instruction", FT); b(2.4, 0.4, 1.9, "T5-base\nfrozen", FZ, True)
    b(4.8, 0.4, 1.7, "text\n≤64 × 768", FT); arrow(ax, 1.9, 0.85, 2.4, 0.85); arrow(ax, 4.3, 0.85, 4.8, 0.85)
    # JEPA
    ax.text(7.2, 7.1, "JEPA (ours): predict the outcome, then score it", fontsize=8, weight="bold")
    b(7.2, 5.0, 1.8, "Predictor\n5.1M", TR, True); b(9.4, 5.0, 0.9, "ẑ₁", FT)
    b(10.7, 5.0, 1.8, "Predictor\nsame", TR, True); b(12.9, 5.0, 0.9, "ẑ₂", FT)
    b(14.2, 5.0, 2.1, "Scorer\n3.5M", TR, True)
    for x0, x1 in [(6.5, 7.2), (9.0, 9.4), (10.3, 10.7), (12.5, 12.9), (13.8, 14.2)]: arrow(ax, x0, 5.45, x1, 5.45)
    for x, t in [(8.1, "a₁"), (11.6, "a₂")]:
        ax.text(x, 6.45, t, ha="center", fontsize=8); arrow(ax, x, 6.35, x, 5.9)
    arrow(ax, 14.65, 5.0, 14.65, 4.6); ax.text(14.65, 4.2, "p(success)", ha="center", fontsize=fs)
    ax.text(10.5, 4.45, "trained with MSE to the true z₁, z₂ ",
            ha="center", fontsize=6.5, style="italic", color="#444")
    ax.text(15.25, 6.25, "reads [CLS, text, z₀, ẑ₂]\nBCE; oracle = true z₂", ha="center", fontsize=6.5, color="#444")
    # Direct
    ax.text(7.2, 3.3, "Direct classifier: no outcome prediction", fontsize=8, weight="bold")
    b(9.4, 1.6, 3.1, "Direct classifier\n8.4M", "#fdd0a2", True)
    ax.text(12.05, 1.15, "reads [CLS, a₁, a₂ or none, text, z₀] · BCE", ha="center", fontsize=6.5, color="#444")
    ax.plot([5.65, 5.65], [5.0, 2.15], color="#333", lw=0.8); arrow(ax, 5.65, 2.15, 9.4, 2.15)
    ax.plot([6.5, 15.9, 15.9], [0.6, 0.6, 4.6], color="#333", lw=0.8); arrow(ax, 15.9, 4.6, 15.9, 5.0)
    ax.text(12.6, 0.2, "text also feeds the scorer", ha="center", fontsize=6, style="italic", color="#444")
    ax.plot([6.5, 8.6, 8.6], [0.85, 0.85, 1.85], color="#333", lw=0.8); arrow(ax, 8.6, 1.85, 9.4, 1.85)
    ax.text(7.6, 2.45, "a₁, a₂", ha="center", fontsize=8); arrow(ax, 8.15, 2.5, 9.4, 2.5)
    arrow(ax, 12.5, 2.05, 13.1, 2.05); ax.text(13.2, 2.05, "p(success)", va="center", fontsize=fs)
    # legend
    box(ax, 0.0, 3.1, 0.6, 0.4, "", FZ); ax.text(0.75, 3.3, "frozen, pretrained", va="center", fontsize=fs)
    box(ax, 0.0, 2.45, 0.6, 0.4, "", TR); ax.text(0.75, 2.65, "trained from scratch", va="center", fontsize=fs)
    fig.savefig(f"{OUT}/fig2_arch.png", bbox_inches="tight"); plt.close(fig)


def fig_main(run, name, title_seeds):
    R = S["runs"][run]
    models = ["oracle", "pred", "ft", "direct"]
    xs = np.arange(len(SPL)); w = 0.2
    fig, ax = plt.subplots(figsize=(6.6, 2.7))
    for i, m in enumerate(models):
        v = np.array([R[m][f"{s}|all"]["top1"] for s in SPL])
        lo = v - np.array([R[m][f"{s}|all"]["ci"][0] for s in SPL]); hi = np.array([R[m][f"{s}|all"]["ci"][1] for s in SPL]) - v
        ax.bar(xs + (i - 1.5) * w, v, w * 0.92, color=COL[m], label=LAB[m], yerr=[lo, hi], error_kw=dict(lw=0.6, capsize=1.5, ecolor="#555"))
    for j, s in enumerate(SPL):
        b = S["baselines"][f"{s}|all"]
        ax.plot([j - 2 * w, j + 2 * w], [b["proposal"]] * 2, color="#333", lw=0.8, ls="--")
        ax.plot([j - 2 * w, j + 2 * w], [b["random"]] * 2, color="#333", lw=0.8, ls=":")
    ax.plot([], [], color="#333", lw=0.8, ls="--", label="Proposal (random aimed candidate)")
    ax.plot([], [], color="#333", lw=0.8, ls=":", label="Random pick")
    ax.set_xticks(xs); ax.set_xticklabels([SPN[s] for s in SPL]); ax.set_ylabel("Selection success (top-1)"); ax.set_ylim(0, 0.9)
    ax.legend(ncol=3, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight"); plt.close(fig)


def fig_paired(runs, name):
    groups = SPL + ["test_id+obj+phys+family+pos"]
    gl = ["In-dist.", "Objects", "Physics", "Family", "Position", "Phrasing", "Camera", "Pooled (5)"]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True)
    for ax, steps, t in zip(axs, ("one", "two"), ("One-step instructions", "Two-step instructions")):
        for k, (run, lab, c, off) in enumerate(runs):
            P = S["paired"][run]
            d = np.array([P[f"{g}|{steps}"]["diff"] for g in groups])
            lo = d - np.array([P[f"{g}|{steps}"]["ci"][0] for g in groups]); hi = np.array([P[f"{g}|{steps}"]["ci"][1] for g in groups]) - d
            p = np.array([P[f"{g}|{steps}"]["p"] for g in groups])
            xs = np.arange(len(groups)) + off
            for x, dv, l, h, pv in zip(xs, d, lo, hi, p):
                ax.errorbar(x, dv, yerr=[[l], [h]], fmt="o", ms=4, color=c, mfc=c if pv < 0.05 else "white", lw=0.8, capsize=1.5)
            ax.plot([], [], "o", color=c, label=lab)
        ax.axhline(0, color="#333", lw=0.6); ax.axvline(len(SPL) - 0.5, color="#bbb", lw=0.6)
        ax.set_xticks(range(len(groups))); ax.set_xticklabels(gl, fontsize=7, rotation=40, ha="right"); ax.set_title(t, fontsize=9)
    axs[0].set_ylabel("JEPA (ft) − direct, top-1")
    axs[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight"); plt.close(fig)


def fig_fair():
    P5 = "test_id+obj+phys+family+pos"
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.3), sharey=True)
    for ax, pool, t in zip(axs, ("own", "scene"), ("Original test (64 candidates)", "Scene-wide test (256 candidates)")):
        D = S["fair"][f"bal|{pool}"]
        for j, st in enumerate(("one", "two")):
            d = D[f"{P5}|{st}"]
            vals = [(d["a"], COL["ft"], None), (d["wrong_jepa"], COL["ft"], "wrong"), (d["b"], COL["direct"], None), (d["wrong_direct"], COL["direct"], "wrong")]
            for k, (v, c, w) in enumerate(vals):
                x = j + (k - 1.5) * 0.2
                ax.bar(x, v, 0.185, color=c if not w else "white", edgecolor=c, hatch="////" if w else None, lw=0.9)
                ax.text(x, v + 0.012, f"{v:.2f}".lstrip("0"), ha="center", fontsize=6.5)
            ax.plot([j - 0.42, j + 0.42], [d["random"]] * 2, color="#333", lw=0.8, ls=":")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["One-step", "Two-step"]); ax.set_title(t, fontsize=9); ax.set_ylim(0, 0.82)
    axs[0].set_ylabel("Selection success")
    h = [plt.Rectangle((0, 0), 1, 1, fc=COL["ft"], ec=COL["ft"]), plt.Rectangle((0, 0), 1, 1, fc="white", ec=COL["ft"], hatch="////"),
         plt.Rectangle((0, 0), 1, 1, fc=COL["direct"], ec=COL["direct"]), plt.Rectangle((0, 0), 1, 1, fc="white", ec=COL["direct"], hatch="////"), plt.Line2D([], [], color="#333", lw=0.8, ls=":")]
    fig.tight_layout()
    fig.legend(h, ["JEPA", "JEPA, wrong image", "Direct", "Direct, wrong image", "Random pick"], ncol=5, fontsize=6.8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.99))
    fig.savefig(f"{OUT}/fig_fair.png", bbox_inches="tight"); plt.close(fig)


def fig_scaling():
    small, big = S["runs"]["v7_dinov2_s_seed0"], S["runs"]["v7x_dinov2_s"]
    groups = [("val|all", "val"), ("test_id|all", "In-dist. test"), ("test_id+obj+phys+family+pos|all", "Pooled 5 splits"),
              ("test_lang|all", "New phrasings"), ("test_cam|all", "New camera")]
    models = [m for m in ["oracle", "ft", "direct"] if m in big]
    fig, axs = plt.subplots(1, len(groups), figsize=(6.6, 2.1), sharey=True)
    for ax, (g, t) in zip(axs, groups):
        for m in models:
            a, b = small[m][g]["top1"], big[m][g]["top1"]
            ax.plot([348, 706], [a, b], "-o", color=COL[m], ms=3.5, lw=1.2, label=LAB[m])
        ax.set_title(t, fontsize=8); ax.set_xticks([348, 706]); ax.set_xlim(250, 800); ax.tick_params(labelsize=7)
    axs[0].set_ylabel("top-1"); fig.supxlabel("training scenes", fontsize=8)
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(); fig.legend(h, l, fontsize=7, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0)); fig.savefig(f"{OUT}/fig5_scaling.png", bbox_inches="tight"); plt.close(fig)


fig_examples(); fig_arch()
fig_main("v7_dinov2_s", "fig_main348", 3)
if MAIN:
    fig_main(MAIN, "fig3_main", 1)
    fig_fair()
    fig_paired([("v7b_dinov2_s", "balanced training", COL["ft"], -0.12), ("v7x_dinov2_s", "original training mix", "#7f7f7f", 0.12)], "fig4_paired")
    fig_scaling()
else:
    fig_paired([("v7_dinov2_s", "348 scenes, 3 seeds", COL["ft"], 0.0)], "fig4_paired")
print("figures:", sorted(os.listdir(OUT)), "main:", MAIN)
