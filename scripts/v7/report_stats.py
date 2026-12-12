"""Every number in the final report, from the per-decision result files (CPU only).

For each run set (base dir + seeds) and model: top-1 per split and per one-/two-step pool, with a 95% bootstrap
interval over decisions (per-decision top-1 averaged over seeds first), and the seed spread. Paired JEPA (scorer
fine-tuned) minus direct per split and pool: mean, bootstrap interval, Wilcoxon signed-rank p. Data scaling: the
706-scene run against the 348-scene runs on the same test decisions.
    PYTHONPATH=. .venv/bin/python scripts/v7/report_stats.py   ->  runs_v7/analysis/report_stats.{json,txt}
"""
import json, os
import numpy as np
from scipy.stats import wilcoxon

SPLITS = ["val", "test_id", "test_obj", "test_phys", "test_family", "test_pos", "test_lang", "test_cam"]
POOLS = {"test_id+obj+phys+family+pos": ["test_id", "test_obj", "test_phys", "test_family", "test_pos"],
         "all test": [s for s in SPLITS if s != "val"]}
MODELS = ["oracle", "pred", "ft", "direct"]
RUNS = {  # name -> (base dir, seeds available)
    "v7b_dinov2_s": ("runs_v7b/dinov2_s", [0]),  # 706 scenes, balanced sampler (the main run)
    "v7x_dinov2_s": ("runs_v7x/dinov2_s", [0]),
    "v7_dinov2_s": ("runs_v7/dinov2_s", [0, 1, 2]),
    "v7_dinov2_s_seed0": ("runs_v7/dinov2_s", [0]),
    "v7_vjepa2_l": ("runs_v7/vjepa2_l", [0]),
    "v7_vjepa21_g": ("runs_v7/vjepa21_g", [0]),
    "v7_dinov3_b": ("runs_v7/dinov3_b", [0]),
}
B = 10000
rng = np.random.default_rng(0)


def load(base, model, seeds):
    out = []
    for s in seeds:
        p = f"{base}/{model}/per_decision.json" if s == 0 else f"{base}/seed{s}/{model}/per_decision.json"
        if not os.path.exists(p):
            return None
        out.append(json.load(open(p)))
    return out


def select(runs, splits, steps):
    """Per-decision arrays [seeds, n] of top1 (and the random / proposal baselines) over solvable decisions."""
    t, rnd, prop = [], [], []
    for sp in splits:
        ref = runs[0][sp]
        for i, r in enumerate(ref):
            if not r["solvable"] or (steps == "one" and r["kind"] != "one") or (steps == "two" and r["kind"] == "one"):
                continue
            for s in runs:  # same decision order in every seed's file
                assert s[sp][i]["scene"] == r["scene"] and s[sp][i]["decision"] == r["decision"]
            t.append([s[sp][i]["top1"] for s in runs]); rnd.append(r["random"]); prop.append(r["proposal"])
    return np.array(t, float).T, np.array(rnd), np.array(prop)


def boot_ci(x):
    idx = rng.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summary(x):  # x: [seeds, n]
    per_dec = x.mean(0)
    seed_means = x.mean(1)
    return {"n": int(x.shape[1]), "top1": float(per_dec.mean()), "ci": boot_ci(per_dec),
            "seed_sd": float(seed_means.std(ddof=1)) if len(seed_means) > 1 else None,
            "seeds": [float(v) for v in seed_means]}


def paired(xa, xb):
    d = xa.mean(0) - xb.mean(0)
    p = float(wilcoxon(d).pvalue) if np.any(d) else 1.0
    return {"n": int(len(d)), "a": float(xa.mean()), "b": float(xb.mean()), "diff": float(d.mean()),
            "ci": boot_ci(d), "p": p}


GROUPS = [(sp, [sp]) for sp in SPLITS] + list(POOLS.items())
out = {"runs": {}, "paired": {}, "baselines": {}, "scaling": {}}
for name, (base, seeds) in RUNS.items():
    res = {}
    data = {m: load(base, m, seeds) for m in MODELS}
    for m, runs in data.items():
        if runs is None:
            continue
        res[m] = {}
        for g, sps in GROUPS:
            for steps in ("all", "one", "two"):
                x, rnd, prop = select(runs, sps, steps)
                res[m][f"{g}|{steps}"] = summary(x)
                if name == "v7_dinov2_s" and m == "oracle":
                    out["baselines"][f"{g}|{steps}"] = {"random": float(rnd.mean()), "proposal": float(prop.mean())}
    out["runs"][name] = res
    if data["ft"] and data["direct"]:
        pr = {}
        for g, sps in GROUPS:
            for steps in ("all", "one", "two"):
                pr[f"{g}|{steps}"] = paired(select(data["ft"], sps, steps)[0], select(data["direct"], sps, steps)[0])
        if data["pred"]:
            for g, sps in GROUPS:
                pr[f"pred-direct {g}|all"] = paired(select(data["pred"], sps, "all")[0], select(data["direct"], sps, "all")[0])
        out["paired"][name] = pr

# data scaling: 706 scenes (seed 0) vs 348 scenes (seed 0, and the 3-seed mean), same decisions
for m in MODELS:
    big = load("runs_v7x/dinov2_s", m, [0])
    if big is None:
        continue
    for ref in ("v7_dinov2_s_seed0", "v7_dinov2_s"):
        small = load(RUNS[ref][0], m, RUNS[ref][1])
        out["scaling"][f"{m} vs {ref}"] = {f"{g}|{st}": paired(select(big, sps, st)[0], select(small, sps, st)[0])
                                            for g, sps in GROUPS for st in ("all", "one", "two")}

# how often each model picks a plan; top-1 when the choice is restricted to the 32 plans; difference to the proposal baseline
out["plans"] = {}
for name in ("v7b_dinov2_s", "v7x_dinov2_s", "v7_dinov2_s"):
    data = {m: load(*[RUNS[name][0], m, RUNS[name][1]]) for m in MODELS}
    if any(v is None for v in data.values()):
        continue
    o = out["plans"][name] = {}
    for g, sps in GROUPS:
        for st in ("all", "one", "two"):
            ids = [(sp, i) for sp in sps for i, r in enumerate(data["ft"][0][sp])
                   if r["solvable"] and (st == "all" or (r["kind"] == "one") == (st == "one"))]
            ps = [(sp, i) for sp, i in ids if data["ft"][0][sp][i]["plans_solvable"]]
            get = lambda m, k, ii: np.array([[r[sp][i][k] for sp, i in ii] for r in data[m]], float)
            prop = np.array([data["ft"][0][sp][i]["proposal"] for sp, i in ids])
            o[f"{g}|{st}"] = {"pick_plan": {m: float(get(m, "pick_plan", ids).mean()) for m in MODELS},
                              "within": paired(get("ft", "plans_top1", ps), get("direct", "plans_top1", ps)),
                              "vs_prop": {m: {"diff": float((get(m, "top1", ids).mean(0) - prop).mean()),
                                              "ci": boot_ci(get(m, "top1", ids).mean(0) - prop)} for m in MODELS}}

# scene-wide pools and wrong-start-image tests (scripts/v7/fair_eval.py)
if os.path.exists("runs_v7/analysis/fair_eval.json"):
    FR = [r for r in json.load(open("runs_v7/analysis/fair_eval.json")) if r["solvable"]]
    out["fair"] = {}
    for sam in ("orig", "bal"):
        for pool in ("own", "scene"):
            o = out["fair"][f"{sam}|{pool}"] = {}
            for g, sps in GROUPS:
                for st in ("all", "one", "two"):
                    rr = [r for r in FR if r["split"] in sps and (st == "all" or r["kind"] == st)]
                    x = lambda m, i="right": np.array([[r[f"{sam}/{m}|{pool}|{i}"] for r in rr]], float)
                    o[f"{g}|{st}"] = {**paired(x("jepa"), x("direct")), "oracle": float(x("oracle").mean()),
                                      "random": float(np.mean([r[f"rand_{pool}"] for r in rr])),
                                      "wrong_jepa": float(x("jepa", "wrong").mean()), "wrong_direct": float(x("direct", "wrong").mean())}
            # is the JEPA's lead larger on two-step than on one-step instructions? (bootstrap of the difference)
            d = {st: np.array([r[f"{sam}/jepa|{pool}|right"] - r[f"{sam}/direct|{pool}|right"] for r in FR
                               if r["split"] in POOLS["test_id+obj+phys+family+pos"] and r["kind"] == st], float) for st in ("one", "two")}
            bs = {st: v[rng.integers(0, len(v), (B, len(v)))].mean(1) for st, v in d.items()}
            o["interaction"] = {"diff": float(d["two"].mean() - d["one"].mean()),
                                "ci": [float(q) for q in np.percentile(bs["two"] - bs["one"], [2.5, 97.5])]}

# balanced minus original sampler, same decisions
out["sampler"] = {}
for m in MODELS:
    new, old = load(*[RUNS["v7b_dinov2_s"][0], m, [0]]), load(*[RUNS["v7x_dinov2_s"][0], m, [0]])
    out["sampler"][m] = {f"{g}|{st}": paired(select(new, sps, st)[0], select(old, sps, st)[0]) for g, sps in GROUPS for st in ("all", "one", "two")}

os.makedirs("runs_v7/analysis", exist_ok=True)
json.dump(out, open("runs_v7/analysis/report_stats.json", "w"), indent=1)

# readable digest
L = []
for name, res in out["runs"].items():
    L.append(f"\n== {name} ({len(RUNS[name][1])} seed(s))  top-1 [95% CI]")
    for g, _ in GROUPS:
        row = []
        for m in MODELS:
            if m in res:
                s = res[m][f"{g}|all"]
                row.append(f"{m} {s['top1']:.3f} [{s['ci'][0]:.2f},{s['ci'][1]:.2f}]")
        L.append(f"  {g:28s} n={res[MODELS[0]][f'{g}|all']['n'] if MODELS[0] in res else '?':>3}  " + "  ".join(row))
for name, pr in out["paired"].items():
    L.append(f"\n== {name}: JEPA ft - direct (paired)")
    for k, v in pr.items():
        if "|" in k and not k.startswith("pred"):
            L.append(f"  {k:36s} n={v['n']:3d} {v['a']:.3f} vs {v['b']:.3f}  {v['diff']:+.3f} [{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}]  p={v['p']:.3f}")
for k, pr in out["scaling"].items():
    L.append(f"\n== scaling {k} (706 minus 348 scenes)")
    for g in ["val|all", "test_id|all", "test_id+obj+phys+family+pos|all", "test_id+obj+phys+family+pos|two", "all test|all"]:
        v = pr[g]
        L.append(f"  {g:36s} n={v['n']:3d} {v['a']:.3f} vs {v['b']:.3f}  {v['diff']:+.3f} [{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}]  p={v['p']:.3f}")
open("runs_v7/analysis/report_stats.txt", "w").write("\n".join(L) + "\n")
print("\n".join(L))
