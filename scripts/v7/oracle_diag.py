"""Why is the oracle (scorer on TRUE end frames) only ~.57-.73 top-1? DINOv2-small, seed-0 oracle.
 1. Overfitting: top-1 on training decisions vs val / test_id.
 2. Near-misses: when the oracle picks a failing candidate, how close is its true end frame to the nearest
    successful end frame in the same pool (relative to the pool's typical spread)?
 3. Label boundary: pairs of candidates in one pool whose end frames are nearly identical but labels differ."""
import numpy as np, torch
from robojepa.models import TokenScorer
from robojepa.v4.oracle import TokenText
from robojepa.v7.exp import Split, score, evaluate, T5, NC
dev, feat = "cuda", "features_v7/dinov2_s"
text = TokenText(T5, dev)
sc = None
rng = np.random.default_rng(0)
for split in ["train", "val", "test_id"]:
    sp = Split(feat, split, dev, on_gpu=split != "train")
    if sc is None:
        sc = TokenScorer(text.dim, d=256, layers=4, two_frame=True, feat_dim=sp.dim).to(dev)
        sc.load_state_dict(torch.load("runs_v7/dinov2_s/oracle/scorer.pt")); sc.eval()
    dec = sp.decisions()
    if split == "train":
        keep = rng.choice(len(dec[0]), 300, replace=False); dec = tuple(x[keep] for x in dec)
    with torch.no_grad():
        S = score("oracle", sp, text, dec, scorer=sc)
    rows = evaluate(S, sp, dec)
    ok = [r for r in rows if r["solvable"]]
    print(f"\n{split}: {len(ok)} solvable, top1 {np.mean([r['top1'] for r in ok]):.3f}, top3 {np.mean([r['top3'] for r in ok]):.3f}, "
          f"auc {np.nanmean([r['auc'] for r in ok]):.3f}, positives/pool {np.mean([r['random'] for r in ok]):.2f}")
    if split == "train":
        continue
    near, spread, flips, pairs = [], [], 0, 0
    with torch.no_grad():
        for sc_, r, s, k, g in zip(S, rows, *dec):
            if not r["solvable"]:
                continue
            slots = k * NC + np.arange(NC)
            v, lab = sp.valid[s, slots], sp.lab[g, slots].astype(bool)
            z = sp.end(np.full(NC, s), slots).flatten(1)
            D = torch.cdist(z, z).cpu().numpy() / np.sqrt(z.shape[1])
            vv = np.where(v)[0]
            med = np.median(D[np.ix_(vv, vv)][np.triu_indices(len(vv), 1)])
            # label boundary: near-identical end frames (< 10% of the pool's median distance) with different labels
            for i in vv:
                for j in vv:
                    if i < j and D[i, j] < 0.1 * med:
                        pairs += 1; flips += lab[i] != lab[j]
            if not r["top1"]:
                pick = int(np.argmax(sc_))
                pos = np.where(v & lab)[0]
                near.append(D[pick, pos].min() / med)
    near = np.array(near)
    print(f"  wrong picks: {len(near)}; distance from the picked (failing) end frame to the nearest success, / pool median:")
    print(f"    median {np.median(near):.2f}; < 0.25: {np.mean(near < .25):.0%}; < 0.5: {np.mean(near < .5):.0%}")
    print(f"  near-identical end-frame pairs (< 0.1 x median) in pools: {pairs}, with different labels: {flips} ({flips / max(pairs, 1):.0%})")
