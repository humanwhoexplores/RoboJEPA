"""Two-seed statistics for the results artifact (CPU only) -> runs_v7/analysis/artifact_stats.json
Balanced training, 706 scenes, seeds 0 and 1: per-decision success averaged over the seeds, then paired tests.
Adds scene-clustered bootstrap intervals (four decisions share a scene), per-kind, per-goal-type and per-family scores."""
import json
import numpy as np
from scipy.stats import wilcoxon
SPL = ["val", "test_id", "test_obj", "test_phys", "test_family", "test_pos", "test_lang", "test_cam"]
P5 = ["test_id", "test_obj", "test_phys", "test_family", "test_pos"]
GR = {**{s: [s] for s in SPL}, "P5": P5, "all": SPL[1:]}
M = ["oracle", "pred", "ft", "direct"]
rng = np.random.default_rng(0)
B = 10000
base = {"bal": ["runs_v7b/dinov2_s", "runs_v7b/dinov2_s/seed1"], "orig": ["runs_v7x/dinov2_s"],
        "s348": ["runs_v7/dinov2_s", "runs_v7/dinov2_s/seed1", "runs_v7/dinov2_s/seed2"]}
meta = {s: np.load(f"features_v7x/dinov2_s/{s}_meta.npz") for s in SPL}
load = lambda p: json.load(open(p))
D = {k: {m: [load(f"{b}/{m}/per_decision.json") for b in bs] for m in M} for k, bs in base.items()}


def rows(sps):
    return [(s, i, r) for s in sps for i, r in enumerate(D["bal"]["ft"][0][s]) if r["solvable"]]


def boot(d, cl):
    a = np.percentile(d[rng.integers(0, len(d), (B, len(d)))].mean(1), [2.5, 97.5])
    u, inv = np.unique(cl, return_inverse=True)
    S, N = np.bincount(inv, d), np.bincount(inv)
    idx = rng.integers(0, len(u), (B, len(u)))
    c = S[idx].sum(1) / N[idx].sum(1)
    return a.tolist(), np.percentile(c, [2.5, 97.5]).tolist(), len(u)


def arr(run, m, rr, key="top1"):
    for s, i, r in rr:
        for q in D[run][m]:
            assert (q[s][i]["scene"], q[s][i]["decision"]) == (r["scene"], r["decision"])
    return np.array([[q[s][i][key] for s, i, r in rr] for q in D[run][m]], float)


def cell(rr, run="bal"):
    if not rr:
        return None
    x = {m: arr(run, m, rr) for m in M}
    cl = np.array([f"{s}/{r['scene']}" for s, i, r in rr])
    d = x["ft"].mean(0) - x["direct"].mean(0)
    ci, cc, ns = boot(d, cl)
    f = lambda k: float(np.mean([r[k] for _, _, r in rr]))
    o = {"n": len(rr), "scenes": ns, "random": f("random"), "proposal": f("proposal"), "diff": float(d.mean()), "ci": ci, "ci_scene": cc,
         "p": float(wilcoxon(d).pvalue) if d.any() else 1.0}
    for m in M:
        pd = x[m].mean(0)
        o[m] = {"top1": float(pd.mean()), "seeds": x[m].mean(1).tolist(), "ci": boot(pd, cl)[0],
                "pick_plan": float(arr(run, m, rr, "pick_plan").mean()), "top3": float(arr(run, m, rr, "top3").mean()),
                "auc": float(np.nanmean(arr(run, m, rr, "auc")))}
    pr = np.array([r["proposal"] for _, _, r in rr])
    dp = x["ft"].mean(0) - pr
    o["vs_prop"] = {"diff": float(dp.mean()), "ci": boot(dp, cl)[0]}
    df = x["ft"].mean(0) - x["pred"].mean(0)
    o["ft_gain"] = {"diff": float(df.mean()), "ci": boot(df, cl)[0], "p": float(wilcoxon(df).pvalue) if df.any() else 1.0}
    o["seed_p"] = []
    for j in range(len(x["ft"])):
        e = x["ft"][j] - x["direct"][j]
        o["seed_p"].append([float(e.mean()), float(wilcoxon(e).pvalue) if e.any() else 1.0])
    return o


is_ = {"all": lambda r: True, "one": lambda r: r["kind"] == "one", "two": lambda r: r["kind"] != "one"}
out = {}
for run in D:
    out[run] = {f"{g}|{st}": cell([t for t in rows(sp) if f(t[2])], run) for g, sp in GR.items() for st, f in is_.items()}
R5, RA = rows(P5), rows(SPL[1:])
out["kind"] = {k: cell([t for t in RA if t[2]["kind"] == k]) for k in ("one", "compound", "tower", "clear", "drawer", "lid")}
ty = lambda t: str(meta[t[0]]["d_type"][t[2]["scene"], t[2]["decision"]])
out["type"] = {k: cell([t for t in RA if t[2]["kind"] == "one" and ty(t) == k]) for k in sorted({ty(t) for t in RA if t[2]["kind"] == "one"})}
fam = lambda t: str(meta[t[0]]["family"][t[2]["scene"]])
out["family"] = {k: cell([t for t in RA if fam(t) == k]) for k in sorted({fam(t) for t in RA})}
# both right / only one right / both wrong, per seed then averaged
for g, rr in (("P5", R5), ("all", RA)):
    a, b = arr("bal", "ft", rr), arr("bal", "direct", rr)
    out[f"agree|{g}"] = {"both": float((a * b).mean()), "jepa": float((a * (1 - b)).mean()), "direct": float(((1 - a) * b).mean()), "none": float(((1 - a) * (1 - b)).mean())}
# extra tests
F0 = {(r["split"], r["scene"], r["dec"]): r for r in load("runs_v7/analysis/fair_eval.json")}
F1 = {(r["split"], r["scene"], r["dec"]): r for r in load("runs_v7/analysis/fair_eval_seed1.json")}
assert F0.keys() == F1.keys()
out["fair"] = {}
for sam, fs in (("bal", [F0, F1]), ("orig", [F0])):
    for pool in ("own", "scene"):
        for g, sp in GR.items():
            for st in ("all", "one", "two"):
                ks = [k for k, r in F0.items() if k[0] in sp and r["solvable"] and (st == "all" or r["kind"] == st)]
                x = lambda m, im="right": np.array([[f[k][f"{sam}/{m}|{pool}|{im}"] for k in ks] for f in fs], float)
                a, b = x("jepa"), x("direct"); d = a.mean(0) - b.mean(0)
                ci, cc, _ = boot(d, np.array([f"{k[0]}/{k[1]}" for k in ks]))
                out["fair"][f"{sam}|{pool}|{g}|{st}"] = {"n": len(ks), "jepa": float(a.mean()), "direct": float(b.mean()), "oracle": float(x("oracle").mean()),
                    "wrong_jepa": float(x("jepa", "wrong").mean()), "wrong_direct": float(x("direct", "wrong").mean()), "random": float(np.mean([F0[k][f"rand_{pool}"] for k in ks])),
                    "diff": float(d.mean()), "ci": ci, "ci_scene": cc, "p": float(wilcoxon(d).pvalue) if d.any() else 1.0,
                    "seeds": [[float(u), float(v)] for u, v in zip(a.mean(1), b.mean(1))]}
        d = {st: np.mean([[f[k][f"{sam}/jepa|{pool}|right"] - f[k][f"{sam}/direct|{pool}|right"] for k, r in F0.items() if k[0] in P5 and r["solvable"] and r["kind"] == st] for f in fs], 0) for st in ("one", "two")}
        bs = {st: v[rng.integers(0, len(v), (B, len(v)))].mean(1) for st, v in d.items()}
        out["fair"][f"{sam}|{pool}|inter"] = {"diff": float(d["two"].mean() - d["one"].mean()), "ci": np.percentile(bs["two"] - bs["one"], [2.5, 97.5]).tolist()}
# text encoders and scorer variants (oracle, 348 scenes, seed 0)
out["orc"] = {n: {s: load(f"runs_v7/dinov2_s/{p}/results.json").get(s) for s in SPL} for n, p in
              (("base", "oracle"), ("big", "oracle_big"), ("list", "oracle_list"), ("harrier", "oracle_harrier_06b"), ("q06", "oracle_qwen3emb_06b"), ("q4", "oracle_qwen3emb_4b"))}
json.dump(out, open("runs_v7/analysis/artifact_stats.json", "w"))
def sh(k, c):
    if c: print(f"{k:22s} n={c['n']:3d} rnd {c['random']:.2f} prop {c['proposal']:.2f} dir {c['direct']['top1']:.3f} pred {c['pred']['top1']:.3f} ft {c['ft']['top1']:.3f} orc {c['oracle']['top1']:.3f} d {c['diff']:+.3f} ci {np.round(c['ci'],2)} scene {np.round(c['ci_scene'],2)} p {c['p']:.3f} seeds {np.round(c['ft']['seeds'],2)} {np.round(c['direct']['seeds'],2)} vsprop {c['vs_prop']['diff']:+.2f} {np.round(c['vs_prop']['ci'],2)}")
for run in ("bal",): [sh(k, c) for k, c in out[run].items()]
for g in ("kind", "type", "family"): print(g); [sh(k, c) for k, c in out[g].items()]
print(out["agree|P5"], out["agree|all"])
for k, v in out["fair"].items():
    if "P5|" in k or "inter" in k or "bal|scene|test" in k and k.endswith("all") or "|all|" in k or 'own|test' in k and k.endswith('all'): print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
