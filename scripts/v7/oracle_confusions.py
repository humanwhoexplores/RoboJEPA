"""Oracle wrong picks: does the picked (failing) outcome satisfy a DIFFERENT instruction of the same scene?
Prints the rate vs a random failing candidate, and examples."""
import numpy as np, torch
from robojepa.models import TokenScorer
from robojepa.v4.oracle import TokenText
from robojepa.v7.exp import Split, score, evaluate, T5, NC
dev, feat = "cuda", "features_v7/dinov2_s"
text = TokenText(T5, dev); rng = np.random.default_rng(0)
for split in ["val", "test_id"]:
    sp = Split(feat, split, dev)
    sc = TokenScorer(text.dim, d=256, layers=4, two_frame=True, feat_dim=sp.dim).to(dev)
    sc.load_state_dict(torch.load("runs_v7/dinov2_s/oracle/scorer.pt")); sc.eval()
    dec = sp.decisions()
    with torch.no_grad(): S = score("oracle", sp, text, dec, scorer=sc)
    rows = evaluate(S, sp, dec)
    hit, base, ex, n = 0, [], [], 0
    for sc_, r, s, k, g in zip(S, rows, *dec):
        if not r["solvable"] or r["top1"]: continue
        slots = k * NC + np.arange(NC); v = sp.valid[s, slots]; lab = sp.lab[g, slots].astype(bool)
        others = [g2 for g2 in np.where(sp.scene == s)[0] if g2 != g]
        sat = lambda c: [g2 for g2 in others if sp.lab[g2, slots[c]]]
        pick = int(np.argmax(sc_)); n += 1
        o = sat(pick); hit += bool(o)
        fails = np.where(v & ~lab)[0]; base.append(np.mean([bool(sat(c)) for c in fails]))
        if len(ex) < 12: ex.append((str(sp.strings[g, 0]), bool(sp.two[s, slots[pick]]), [str(sp.strings[x, 0]) for x in o[:2]]))
    print(f"\n{split}: {n} wrong picks; picked outcome satisfies another instruction of the scene: {hit / n:.0%} "
          f"(a random failing candidate: {np.mean(base):.0%})")
    for t, two, o in ex: print(f"  asked: {t!r:70.70s} | picked {'plan' if two else 'single'}; it does: {o[0] if o else '-'!r:.70}")
