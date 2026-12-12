"""Original-pool, scene-pool (all 256 candidates of the scene) and wrong-start-image evaluation of the 706-scene
models trained with the original and the balanced sampler. -> runs_v7/analysis/fair_eval.json (per decision)."""
import json
import numpy as np, torch
from robojepa.v7.exp import *
dev = "cuda"; feat = "features_v7x/dinov2_s"
text = TokenText(TEXT["t5"], dev)
d0 = dict(feat_dim=384, act_dim=27, act_scale=1.0)
ld = lambda m, p: (m.load_state_dict(torch.load(p)), m.to(dev).eval())[1]
ts = lambda p: ld(TokenScorer(text.dim, d=256, layers=4, two_frame=True, feat_dim=384), p)
dc = lambda p: ld(DirectChainClassifier(text.dim, d=256, layers=10, **d0), p)
pred = ld(Predictor(**d0), "runs_v7x/dinov2_s/pred/model.pt")
O, B = "runs_v7x/dinov2_s", "runs_v7b/dinov2_s"
MODELS = {f"{k}/{n}": (kind, f) for k, r in (("orig", O), ("bal", B)) for n, kind, f in
          (("oracle", "oracle", ts(r + "/oracle/scorer.pt")), ("jepa", "jepa", ts(r + "/ft/model.pt")), ("direct", "direct", dc(r + "/direct/model.pt")))}
out = []
for spn in ["val", "test_id", "test_obj", "test_phys", "test_family", "test_pos", "test_lang", "test_cam"]:
    sp = Split(feat, spn, dev); dec = sp.decisions(); n = len(sp.meta["scene_ids"])
    o_start = sp.start
    sh = int(np.random.default_rng(1).integers(1, n))
    R = []
    for s, k, g in zip(*dec):
        own = np.arange(256) // 64 == k; v, l, t = sp.valid[s], sp.lab[g].astype(bool), sp.two[s]
        R.append(dict(split=spn, scene=int(s), dec=int(k), kind="one" if sp.meta["d_kind"][s, k] == "one" else "two",
                      solvable=bool((l & v & own).any()), rand_own=float(l[v & own].mean()), rand_scene=float(l[v].mean())))
    for nm, (kind, m) in MODELS.items():
        for img in ("right", "wrong"):
            if img == "wrong" and kind == "oracle":
                continue
            sp.start = o_start if img == "right" else (lambda s: o_start((np.asarray(s) + sh) % n))
            for r, s, k, g in zip(R, *dec):
                kw = {"model": m} if kind == "direct" else {"scorer": m, "pred": pred}
                full = np.full(256, -np.inf)
                for kk in range(4):
                    if sp.valid[s, kk * 64:(kk + 1) * 64].any():
                        full[kk * 64:(kk + 1) * 64] = score(kind, sp, text, ([s], [kk], [g]), **kw)[0]
                own = full[k * 64:(k + 1) * 64]
                j = int(np.argmax(full))
                r[f"{nm}|own|{img}"] = int(sp.lab[g, k * 64 + int(np.argmax(own))])
                r[f"{nm}|scene|{img}"] = int(sp.lab[g, j])
                if img == "right":
                    r[f"{nm}|plan"] = int(sp.two[s, k * 64 + int(np.argmax(own))])
    out += R; print(spn, flush=True)
json.dump(out, open("runs_v7/analysis/fair_eval.json", "w"))
