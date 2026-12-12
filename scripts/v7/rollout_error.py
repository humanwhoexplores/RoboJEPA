"""How much does the predictor's error grow when it chains? DINOv2-small predictors (3 seeds), test_id, on CPU.
Error = MSE to the true frame / MSE of the "nothing moves" guess (the input frame), so 1.0 = no better than copying."""
import numpy as np, torch
from robojepa.models import Predictor
from robojepa.v7.exp import Split
torch.set_num_threads(3)
feat, split, n = "features_v7/dinov2_s", "test_id", 1500
sp = Split(feat, split, "cpu", on_gpu=False)
rng = np.random.default_rng(0)
one = np.argwhere(sp.valid & ~sp.two); two = np.argwhere(sp.valid & sp.two)
one, two = one[rng.choice(len(one), n, replace=False)], two[rng.choice(len(two), n, replace=False)]
def rel(p, t, base): return (((p - t) ** 2).mean((1, 2)) / ((base - t) ** 2).mean((1, 2))).numpy()
rows = []
for d in ["runs_v7/dinov2_s/pred", "runs_v7/dinov2_s/seed1/pred", "runs_v7/dinov2_s/seed2/pred"]:
    pred = Predictor(feat_dim=sp.dim, act_dim=sp.a1.shape[-1], act_scale=1.0)
    pred.load_state_dict(torch.load(f"{d}/model.pt", map_location="cpu")); pred.eval()
    r = {k: [] for k in ["single", "plan step 1", "plan step 2 (true mid)", "plan end (rollout)", "plan end (copy start)"]}
    with torch.no_grad():
        for i in range(0, n, 100):
            s, c = one[i:i + 100].T; a1, _, _ = sp.actions(s, c); z0, zf = sp.start(s), sp.end(s, c)
            r["single"] += list(rel(pred(z0, a1), zf, z0))
            s, c = two[i:i + 100].T; a1, a2, _ = sp.actions(s, c)
            z0, zm, zf = sp.start(s), sp.mid(s, c), sp.end(s, c)
            p1 = pred(z0, a1)
            r["plan step 1"] += list(rel(p1, zm, z0))
            r["plan step 2 (true mid)"] += list(rel(pred(zm, a2), zf, zm))
            r["plan end (rollout)"] += list(rel(pred(p1, a2), zf, z0))
    rows.append({k: float(np.median(v)) for k, v in r.items() if v})
    print(d, {k: round(v, 3) for k, v in rows[-1].items()}, flush=True)
print("\nmedian relative error (1.0 = copying the input frame), mean over 3 seeds")
for k in rows[0]: print(f"  {k:28s}{np.mean([r[k] for r in rows]):.3f} ± {np.std([r[k] for r in rows]):.3f}")
