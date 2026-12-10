"""Paired JEPA (fine-tuned scorer) vs direct on one-step and two-step instructions, pooled over test splits.
Per decision: top-1 averaged over the available seeds; Wilcoxon signed-rank on the paired differences."""
import json, os, sys
import numpy as np
from scipy.stats import wilcoxon

POOLS = {"test_id": ["test_id"],
         "test_id+obj+phys+family+pos": ["test_id", "test_obj", "test_phys", "test_family", "test_pos"],
         "all 8 test splits": ["test_id", "test_obj", "test_phys", "test_family", "test_pos", "test_lang", "test_cam"]}
POOLS["all test splits"] = POOLS.pop("all 8 test splits")

def load(enc, model):
    base = f"runs_v7/{enc}"
    dirs = [f"{base}/{model}"] + [f"{base}/seed{s}/{model}" for s in (1, 2) if os.path.exists(f"{base}/seed{s}/{model}/per_decision.json")]
    return [json.load(open(f"{d}/per_decision.json")) for d in dirs if os.path.exists(f"{d}/per_decision.json")]

def table(enc, a="ft", b="direct"):
    A, B = load(enc, a), load(enc, b)
    if not A or not B:
        print(f"{enc}: missing per_decision.json"); return
    print(f"\n{enc}: {a} vs {b}, {min(len(A), len(B))} seed(s)")
    print(f"{'pool':32s}{'steps':6s}{'n':>5s}{a:>8s}{b:>8s}{'diff':>8s}{'p':>8s}")
    for name, splits in POOLS.items():
        for two in (False, True):
            xa, xb = [], []
            for sp in splits:
                for i, r in enumerate(A[0][sp]):
                    if not r["solvable"] or (r["kind"] != "one") != two: continue
                    xa.append(np.mean([s[sp][i]["top1"] for s in A])); xb.append(np.mean([s[sp][i]["top1"] for s in B]))
            xa, xb = np.array(xa), np.array(xb); d = xa - xb
            p = wilcoxon(d).pvalue if np.any(d) else 1.0
            print(f"{name:32s}{'two' if two else 'one':6s}{len(d):5d}{xa.mean():8.3f}{xb.mean():8.3f}{d.mean():+8.3f}{p:8.3f}")

for enc in sys.argv[1:] or ["dinov2_s", "vjepa2_l", "vjepa21_g", "dinov3_b"]:
    table(enc)
