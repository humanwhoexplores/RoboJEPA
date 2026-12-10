"""Slide figures for the v7 dataset. Run from the repository root: python docs/dataset_v7/make_figs.py"""
import json, glob, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
OUT = "docs/dataset_v7/figs"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
BLUE, GREY, GREEN, ORANGE = "#2a78d6", "#a9a9a2", "#1baf7a", "#eb6834"
# 1. candidate pool
fig, ax = plt.subplots(figsize=(11, 4.2)); ax.axis("off"); ax.set_xlim(0, 22); ax.set_ylim(-0.3, 8.2)
def grid(x0, aimed, t, sub):
    ax.text(x0, 7.6, t, fontsize=15, weight="bold"); ax.text(x0, 6.9, sub, fontsize=11, color="#555")
    for i in range(32):
        r, c = divmod(i, 8); ax.add_patch(Rectangle((x0 + c * 1.15, 5.2 - r * 1.15), 1, 1, fc=BLUE if aimed(r, c) else GREY, ec="white"))
grid(0, lambda r, c: r * 8 + c < 16, "32 single actions", "two-step instruction: 16 aimed + 16 random")
grid(12, lambda r, c: c < 6, "32 two-step plans", "4 first steps (rows) × 8 second steps: 6 aimed + 2 random")
ax.add_patch(Rectangle((0, 0.2), .6, .6, fc=BLUE)); ax.text(.8, .5, "aimed at the instruction", va="center")
ax.add_patch(Rectangle((7, 0.2), .6, .6, fc=GREY)); ax.text(7.8, .5, "random", va="center")
fig.savefig(f"{OUT}/1_candidate_pool.png", dpi=160, bbox_inches="tight"); plt.close(fig)
# 2. success and solvability per decision kind
R = {}
fams = {}
for f in sorted(glob.glob("data/v7x/scenes/*.json")):
    m = json.load(open(f)); z = np.load(f[:-5] + ".npz"); gid = [str(x) for x in z["goal_ids"]]
    fams.setdefault(m["family"], []).append(f)
    for k, d in enumerate(m["decisions"]):
        y = z[f"d{k}_default"][:, gid.index(d["goal_id"])] > 0
        R.setdefault(d["kind"], []).append((y.any(), y[z[f"d{k}_two"]].mean(), y[~z[f"d{k}_two"]].mean()))
K = ["one", "compound", "tower", "clear", "drawer", "lid"]; N = ["one-step", "compound\nA, then B", "tower", "clear the top,\nthen stack", "open drawer,\nput in", "open lid,\nput in"]
fig, ax = plt.subplots(figsize=(11, 4.4)); x = np.arange(len(K)); w = .27
for j, (nm, c, fn) in enumerate((("decisions with a working candidate", GREY, lambda a: a[:, 0]), ("plans that succeed", BLUE, lambda a: a[:, 1]), ("single actions that succeed", ORANGE, lambda a: a[:, 2]))):
    v = [100 * fn(np.array(R[k], float)).mean() for k in K]
    b = ax.bar(x + (j - 1) * w, v, w * .93, color=c, label=nm)
    for q, vv in zip(b, v): ax.text(q.get_x() + q.get_width() / 2, vv + 1, f"{vv:.0f}", ha="center", fontsize=10)
ax.set_xticks(x); ax.set_xticklabels([f"{n}\n({len(R[k]):,})" for n, k in zip(N, K)], fontsize=10.5); ax.set_ylabel("%"); ax.legend(frameon=False, fontsize=10.5, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.15))
fig.savefig(f"{OUT}/2_success_by_kind.png", dpi=160, bbox_inches="tight"); plt.close(fig)
# 3. training mix
fig, ax = plt.subplots(figsize=(9, 2.2)); b = ax.barh(["Balanced", "Original"], [50, .9], color=[BLUE, GREY], height=.6)
for y_, v in zip((0, 1), (50, .9)): ax.text(v + .8, y_, f"{v}%", va="center", weight="bold")
ax.set_xlim(0, 60); ax.set_xlabel("two-step share of positive training examples (%)"); fig.savefig(f"{OUT}/3_training_mix.png", dpi=160, bbox_inches="tight"); plt.close(fig)
# 4. one start frame per family
F = ["blocks", "stacking", "containers", "rolling", "chain", "tools"]
fig, axs = plt.subplots(2, 3, figsize=(9, 6.5))
for a, k in zip(axs.flat, F):
    p = next(f for f in fams[k] if json.load(open(f))["split"] == "train"); a.imshow(np.load(p[:-5] + ".npz")["start"]); a.set_title(f"{k} ({len(fams[k])} scenes)", fontsize=12); a.axis("off")
fig.tight_layout(); fig.savefig(f"{OUT}/4_scene_families.png", dpi=130); plt.close(fig)
