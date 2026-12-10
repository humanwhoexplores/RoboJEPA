"""Balanced training pairs for v7 (training split only; validation and test are untouched).

The original sampler draws from all ~194 goals of a scene, so two-step instructions are 0.9% of the positives. This
module (1) relabels existing rollouts with extra two-step instructions: a compound "A, then B" (or tower) is true
exactly when both parts are, which the stored labels give; (2) samples batches as 50% two-step instructions, 25%
one-step instructions of the evaluated types, 25% the original mix. Outside that last quarter each positive is paired
with a negative for the SAME instruction, so neither the instruction nor (one-step) the number of steps gives the label
away. Two-step negatives: half are half-right (exactly one part holds), the rest a failed plan of the same pool or a
failed single action. Every model uses the same sampler.

    python -m robojepa.v7.balanced --feat features_v7x/dinov2_s --data data/v7
"""
import argparse
import json
import zlib

import numpy as np

ND, NC, K_TRAIN, PER_SCENE = 4, 64, 4, 24


def build(feat, data):
    from gen_v6.decisions import COMPOUND_TYPES, _objects
    from gen_v6.goals import goal_id
    from gen_v6.language import instruction
    m = dict(np.load(f"{feat}/train_meta.npz"))
    two = m["c_two"].reshape(len(m["scene_ids"]), -1)
    valid = m["c_valid"].reshape(len(m["scene_ids"]), -1)
    scene, lab, texts, half, kinds = [], [], [], [], []
    order = np.argsort(m["g_scene"], kind="stable")
    bounds = np.searchsorted(m["g_scene"][order], np.arange(len(m["scene_ids"]) + 1))
    for i, sid in enumerate(m["scene_ids"]):
        meta = json.load(open(f"{data}/scenes/{sid}.json"))
        assert meta["split"] == "train"
        pos = np.asarray(meta["init_state"]["pos"])
        rows = order[bounds[i]:bounds[i + 1]]
        by = {str(m["g_id"][r]): m["g_lab"][r].astype(bool) & valid[i] for r in rows}
        G = [g for g in meta["goals"] if g["type"] in COMPOUND_TYPES and g.get("in_view") and g["goal_id"] in by
             and by[g["goal_id"]].any()]
        rng = np.random.default_rng([i, 91])
        pairs = [(a, b, "compound") for a in G for b in G if a is not b and not (_objects(a) & _objects(b))
                 and a["goal_id"] < b["goal_id"]]
        pairs = [(b, a, k) if rng.random() < 0.5 else (a, b, k) for a, b, k in pairs]
        on = {(g["a"], g["b"]): g for g in G if g["type"] == "on_top"}
        pairs += [(on[(b, c)], on[(a, b)], "tower") for (b, c) in on for (a, b2) in on if b2 == b and a != c]
        out = []
        for a, b, k in pairs:
            la, lb = by[a["goal_id"]], by[b["goal_id"]]
            y = la & lb
            if not (y & two[i]).any() or (y & ~two[i]).any():  # needs two steps: some plan works, no single action does
                continue
            g = {"type": "and", "parts": [a, b]}
            if goal_id(g) in by or goal_id({"type": "and", "parts": [b, a]}) in by:  # already an instruction
                continue
            out.append((g, y, la ^ lb, k))
        tw = [o for o in out if o[3] == "tower"]
        co = [o for o in out if o[3] != "tower"]
        out = [co[j] for j in rng.permutation(len(co))]
        out = (tw[: PER_SCENE // 2] + out)[:PER_SCENE]
        for g, y, h, k in out:
            tt = []
            trng = np.random.default_rng([i, zlib.crc32(goal_id(g).encode())])
            for _ in range(80):
                t, _ = instruction(g, meta["spec"], "train", trng, pos)
                if t is None or len(tt) == K_TRAIN:
                    break
                if t not in tt:
                    tt.append(t)
            if not tt:
                continue
            scene.append(i), lab.append(y), half.append(h), kinds.append(k)
            texts.append(tt + [tt[-1]] * (K_TRAIN - len(tt)))
    # half-right slots of the original compound instructions
    oh = {}
    for r in np.nonzero((m["g_type"] == "and") & (m["g_dec"] >= 0))[0]:
        gid = str(m["g_id"][r])
        meta = json.load(open(f"{data}/scenes/{m['scene_ids'][m['g_scene'][r]]}.json"))
        g = next(x for x in meta["goals"] if x["goal_id"] == gid)
        rr = order[bounds[m["g_scene"][r]]:bounds[m["g_scene"][r] + 1]]
        col = {str(m["g_id"][q]): q for q in rr}
        c = [col.get(p["goal_id"]) for p in g["parts"]]
        if None not in c:
            oh[r] = m["g_lab"][c[0]].astype(bool) ^ m["g_lab"][c[1]].astype(bool)
    np.savez_compressed(f"{feat}/train_extra.npz", scene=np.array(scene), lab=np.array(lab, np.int8), half=np.array(half),
                        kind=np.array(kinds), texts=np.array(texts), orig_rows=np.array(list(oh), int),
                        orig_half=np.array(list(oh.values())))
    u, n = np.unique(kinds, return_counts=True)
    print(f"extra two-step instructions: {len(scene)} in {len(set(scene))} scenes {dict(zip(u, n))}, "
          f"{int(np.sum(lab))} positive pairs, half-right slots per instruction {np.mean(np.sum(half, 1)):.1f}")


class Balanced:
    """Extends a training Split with the extra instructions and samples balanced batches."""

    def __init__(self, sp, feat):
        from gen_v6.decisions import DECISION_MIX
        from gen_v7.generate import AIM_ACTIONS
        e, M = dict(np.load(f"{feat}/train_extra.npz")), sp.meta
        self.n0 = len(sp.scene)
        sp.scene = np.concatenate([sp.scene, e["scene"]])
        sp.lab = np.concatenate([sp.lab, e["lab"]])
        sp.strings = np.concatenate([sp.strings, e["texts"]])
        self.sp = sp
        self.half = {self.n0 + j: h for j, h in enumerate(e["half"])}
        self.half.update({int(r): h for r, h in zip(e["orig_rows"], e["orig_half"])})
        ok = np.array([(sp.lab[r] * sp.valid[sp.scene[r]]).any() for r in range(len(sp.scene))])
        dec = M["g_dec"]
        kind = np.where(dec >= 0, M["d_kind"][M["g_scene"], np.maximum(dec, 0)], "")
        orig2 = np.nonzero((dec >= 0) & (kind != "one") & ok[: self.n0])[0]
        extra = np.arange(self.n0, len(sp.scene))
        self.two_goals = (orig2, extra)
        self.types = [t for t in DECISION_MIX if t in AIM_ACTIONS]
        self.one_rows = {t: np.nonzero((M["g_type"] == t) & ok[: self.n0] & ~np.isin(kind, ("lid", "drawer", "clear")))[0]
                         for t in self.types}
        self.types = [t for t in self.types if len(self.one_rows[t])]
        p = np.array([DECISION_MIX[t] for t in self.types], float)
        self.tp = p / p.sum()
        self.pos0 = np.nonzero(sp.lab[: self.n0] * sp.valid[sp.scene[: self.n0]])
        print(f"balanced sampler: {len(orig2)} original + {len(extra)} extra two-step instructions, "
              f"{sum(map(len, self.one_rows.values()))} one-step instructions of {len(self.types)} types", flush=True)

    @staticmethod
    def _pick(mask, rng):
        c = np.flatnonzero(mask)
        return int(c[rng.integers(len(c))]) if len(c) else None

    def pair(self, g, rng, two_goal):
        sp, s = self.sp, self.sp.scene[g]
        v, y, two = sp.valid[s], sp.lab[g].astype(bool), sp.two[s]
        pos = v & y
        want = rng.random() < 0.5  # one-step: plans and single actions equally often
        p = self._pick(pos & (two == want), rng) if not two_goal else self._pick(pos, rng)
        p = self._pick(pos, rng) if p is None else p
        neg, pool = v & ~y, np.arange(ND * NC) // NC == p // NC
        n, u = None, rng.random()
        if two_goal:
            if u < 0.5 and g in self.half:
                n = self._pick(neg & self.half[g], rng)
            elif u > 0.85:
                n = self._pick(neg & ~two, rng)
            if n is None:
                n = self._pick(neg & two & pool, rng)
        else:
            n = self._pick(neg & (two == two[p]) & pool, rng)
            if n is None:
                n = self._pick(neg & (two == two[p]), rng)
        n = self._pick(neg, rng) if n is None else n
        return p, n

    def batch(self, bs, rng, base):
        g, c, y = [], [], []
        for i in range(3 * bs // 8):
            if i < bs // 4:
                src = self.two_goals[int(rng.random() < 0.5)]
                r = int(src[rng.integers(len(src))])
            else:
                rows = self.one_rows[self.types[rng.choice(len(self.types), p=self.tp)]]
                r = int(rows[rng.integers(len(rows))])
            p, n = self.pair(r, rng, i < bs // 4)
            g.append(r), c.append(p), y.append(1)
            if n is not None:
                g.append(r), c.append(n), y.append(0)
        k = bs - len(g)
        pi = rng.integers(len(self.pos0[0]), size=k // 2)
        go = np.concatenate([self.pos0[0][pi], rng.integers(self.n0, size=k - k // 2)])
        co = np.concatenate([self.pos0[1][pi], base(self.sp, go[k // 2:], rng)])
        g, c = np.concatenate([np.array(g), go]), np.concatenate([np.array(c), co])
        lab = self.sp.lab[g, c]
        assert (lab[: len(y)] == np.array(y)).all()
        q = rng.permutation(bs)
        return g[q], c[q], lab[q]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default="features_v7x/dinov2_s")
    ap.add_argument("--data", default="data/v7x")
    a = ap.parse_args()
    build(a.feat, a.data)
