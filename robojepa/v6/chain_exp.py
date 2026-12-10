"""Two-step chain experiments on v6, the midterm's two-push test on the new data.

Each decision ranks 128 candidates from the start frame: the scene's 64 single actions and its 64 two-action plans
(data/v6_chains from gen_v6.chains: 8 first steps x 8 second steps). Decisions are the scene's evaluated
instructions plus its two-part instructions ("A, then B"; towers), which need two actions.

  oracle     two-frame TokenScorer on the TRUE end frames (start + end + instruction): the JEPA's ceiling
  predictor  Predictor trained on single transitions, second-step transitions (true mid frame -> end) and the
             two-step rollout (its own prediction fed back in); JEPA = predictor applied once for a single action
             and twice for a plan, then the frozen oracle scorer
  scorer_ft  the oracle scorer fine-tuned on the predictor's predicted end frames (predictor frozen)
  direct     DirectChainClassifier: start frame + one or two actions + instruction -> success, no prediction
All models are the v5/v6 sizes (predictor 5.07M, scorer 3.54M, direct 8.35M).

    python -m robojepa.v6.chain_exp build     --encoder dinov2_s
    python -m robojepa.v6.chain_exp oracle    --encoder dinov2_s --out runs_v6/dinov2_s/c_oracle
    python -m robojepa.v6.chain_exp predictor --encoder dinov2_s --scorer runs_v6/dinov2_s/c_oracle/scorer.pt --out runs_v6/dinov2_s/c_pred
    python -m robojepa.v6.chain_exp scorer_ft --encoder dinov2_s --scorer .../c_oracle/scorer.pt --predictor .../c_pred/model.pt --out .../c_ft
    python -m robojepa.v6.chain_exp direct    --encoder dinov2_s --out runs_v6/dinov2_s/c_direct
"""
import argparse
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from robojepa.models import DirectChainClassifier, Predictor, TokenScorer
from robojepa.train import auc
from robojepa.v4.features import quantize
from robojepa.v4.oracle import GPU_BYTES, TokenText, V4Split

N1, N2 = 64, 64  # single actions, two-action plans
NC = N1 + N2
T5 = "google-t5/t5-base"


# ------------------------------------------------------------------------------------------------ build

def raw_vec(v):
    from robojepa.v6.features import N_TYPES
    oh = np.zeros(N_TYPES, np.float32)
    oh[int(v[0])] = 1
    x0, y0, z0, x1, y1, z1, yaw0, yaw1, opening, speed, tilt = v[1:]
    return oh, np.array([x0, y0, z0, x1, y1, z1, np.sin(yaw0), np.cos(yaw0), np.sin(yaw1), np.cos(yaw1), opening,
                         speed, tilt], np.float32)


def build(data, chains, feat, name, device):
    from gen_v6 import splits as gsplits
    from gen_v6.language import instruction
    from gen_v6.sampler import ACTIONS
    from robojepa.v6.features import Encoder
    st = np.load(f"{feat}/action_stats.npz")
    mu, sd = st["mean"], st["std"]
    cs = np.load(f"{feat}/chan_stats.npz")
    cmu, csd = (torch.from_numpy(cs[k]).to(device) for k in ("mean", "std"))
    enc = None
    for split in json.load(open(f"{feat}/splits.json")):
        if os.path.exists(f"{feat}/chains_{split}_done"):
            print(f"{split}: done", flush=True)
            continue
        m = {k: v for k, v in np.load(f"{feat}/{split}_meta.npz").items()}
        texts = [list(t) for t in np.load(f"{feat}/{split}_texts.npy")]
        sids = [str(s) for s in m["scene_ids"]]
        n = len(sids)
        c_step1, c_a2, c_valid = np.zeros((n, N2), np.int64), np.zeros((n, N2, m["actions"].shape[-1]), np.float32), np.zeros((n, N2), bool)
        c_type2 = np.zeros((n, N2), np.int64)
        c_lab = np.zeros((len(m["g_scene"]), N2), np.int8)
        new = defaultdict(list)
        for i, sid in enumerate(sids):
            z = np.load(f"{chains}/chains/{sid}.npz")
            k2 = z["valid"].shape[1]
            c_step1[i] = np.repeat(z["step1"], k2)
            valid = z["valid"].reshape(-1)
            c_valid[i] = valid
            for j, v in enumerate(z["vec2"].reshape(-1, 12)):
                if valid[j]:
                    oh, x = raw_vec(v)
                    c_a2[i, j], c_type2[i, j] = np.concatenate([oh, (x - mu) / sd]), int(v[0])
            col = {str(g): k for k, g in enumerate(z["goal_ids"])}
            D = z["default"].reshape(N2, -1) * valid[:, None]
            for r in np.flatnonzero(m["g_scene"] == i):
                c_lab[r] = D[:, col[str(m["g_id"][r])]]
            sc = json.load(open(f"{data}/scenes/{sid}.json"))
            ng, multi = int(z["n_scene_goals"]), {g["goal_id"]: g for g in sc["multi_step"]}
            pos = np.asarray(sc["init_state"]["pos"])
            for q, gid in enumerate(z["goal_ids"][ng:]):
                gid = str(gid)
                text = sc["instructions"].get(gid)
                if not text:
                    continue
                g = multi[gid]
                new["g_scene"].append(i), new["g_id"].append(gid), new["g_type"].append(g["source"])
                new["g_lab"].append(z["single_multi"][:, q].astype(np.int8))
                new["g_mask"].append(np.zeros(N1, bool)), new["g_eval"].append(True)
                new["g_source"].append(g["source"]), new["g_rule"].append(-1), new["c_lab"].append(D[:, col[gid]])
                tt, K = [text], len(texts[0]) if texts else 1  # as many phrasings as the split's other goals
                if split == "train" and K > 1:
                    rng = np.random.default_rng([i, len(texts), 37])
                    for _ in range(20 * K):
                        if len(tt) == K:
                            break
                        t, _ = instruction(g, sc["spec"], "train", rng, pos)
                        if t is not None and t not in tt:
                            tt.append(t)
                    tt += [tt[-1]] * (K - len(tt))
                texts.append(tt)
        n0 = len(m["g_scene"])
        out = {"scene_ids": m["scene_ids"], "camera": m["camera"], "actions": m["actions"], "c_step1": c_step1,
               "c_a2": c_a2, "c_valid": c_valid}
        for k in ("g_scene", "g_id", "g_type", "g_lab", "g_mask", "g_eval", "g_source", "g_rule"):
            out[k] = np.concatenate([m[k], np.array(new[k], dtype=m[k].dtype if k not in ("g_id", "g_type", "g_source") else object)]) \
                if new[k] else m[k]
        for k in ("g_id", "g_type", "g_source"):
            out[k] = out[k].astype(str)
        out["g_multi"] = np.r_[np.zeros(n0, bool), np.ones(len(new["g_scene"]), bool)]
        out["c_lab"] = np.concatenate([c_lab, np.array(new["c_lab"], np.int8).reshape(-1, N2)])
        # test_act: a plan whose first or second action is held out for the goal type is no evidence in train / val
        t1 = np.take_along_axis(m["actions"][:, :, :14].argmax(-1), c_step1, 1)  # first action type of each plan
        c_mask = np.zeros_like(out["c_lab"], bool)
        for act, gt in gsplits.HELD_ACT:
            r = np.flatnonzero((out["g_type"] == gt) & ~out["g_multi"])
            k = ACTIONS.index(act)
            c_mask[r] = (t1[out["g_scene"][r]] == k) | (c_type2[out["g_scene"][r]] == k)
        out["c_mask"] = c_mask
        np.savez(f"{feat}/chains_{split}_meta.npz", **out)
        np.save(f"{feat}/chains_{split}_texts.npy", np.array(texts))
        print(f"{split}: {n} scenes, {n0} + {len(new['g_scene'])} two-part goals, valid plans {c_valid.mean():.3f}", flush=True)

        if enc is None:
            enc = Encoder(name, device)
        codes = scales = None
        load = lambda sid: np.load(f"{chains}/chains/{sid}.npz")["final"].reshape(-1, 256, 256, 3)
        with ThreadPoolExecutor(2) as pool:
            ahead = [pool.submit(load, s) for s in sids[:4]]
            for i in range(n):
                imgs = ahead.pop(0).result()
                if i + 4 < n:
                    ahead.append(pool.submit(load, sids[i + 4]))
                q, s = quantize((enc(imgs) - cmu) / csd)
                if codes is None:
                    codes = np.lib.format.open_memmap(f"{feat}/chains_{split}_z.npy", "w+", np.int8, (n * N2, 256, q.shape[-1]))
                    scales = np.zeros((n * N2, 256), np.float16)
                codes[i * N2:(i + 1) * N2], scales[i * N2:(i + 1) * N2] = q, s
                if i % 100 == 0:
                    print(f"{split}: frames {i}/{n}", flush=True)
        codes.flush()
        np.save(f"{feat}/chains_{split}_scale.npy", scales)
        open(f"{feat}/chains_{split}_done", "w").write("ok")
    print("CHAINS_BUILD_DONE", flush=True)


# ------------------------------------------------------------------------------------------------ data

class CSplit:
    """Start frames and single-action end frames from the v6 cache, two-action end frames from the chain cache;
    the chain goal table (scene goals + two-part goals) with labels over all 128 candidates."""

    def __init__(self, feat, split, device, on_gpu=None):
        self.base = V4Split(feat, split, device, on_gpu)
        m = np.load(f"{feat}/chains_{split}_meta.npz", allow_pickle=False)
        self.meta = {k: m[k] for k in m.files}
        path = f"{feat}/chains_{split}_z.npy"
        z = np.load(path, mmap_mode="r")
        on_gpu = self.base.on_gpu if on_gpu is None else on_gpu
        self.cz = torch.from_numpy(np.ascontiguousarray(z)).to(device) if on_gpu and z.nbytes < GPU_BYTES else z
        self.cs = torch.from_numpy(np.load(f"{feat}/chains_{split}_scale.npy")).to(device)
        self.scene = self.meta["g_scene"]
        self.lab = np.concatenate([self.meta["g_lab"], self.meta["c_lab"]], 1).astype(np.int8)
        self.mask = np.concatenate([self.meta["g_mask"], self.meta["c_mask"]], 1)
        if split in ("train", "val"):
            self.lab = np.where(self.mask, 0, self.lab).astype(np.int8)
        self.valid = np.concatenate([np.ones((len(self.meta["scene_ids"]), N1), bool), self.meta["c_valid"]], 1)
        self.strings = np.load(f"{feat}/chains_{split}_texts.npy")
        self.acts = torch.from_numpy(self.meta["actions"]).to(device)
        self.a2 = torch.from_numpy(self.meta["c_a2"]).to(device)
        self.step1 = self.meta["c_step1"]
        self.device, self.name, self.dim = device, split, self.base.dim

    def start(self, s):
        return self.base.frames(np.asarray(s), np.full(len(s), -1))

    def end(self, s, c):
        """True end frames of candidates c (0..63 single, 64..127 plans) in scenes s."""
        s, c = np.asarray(s), np.asarray(c)
        out = torch.empty(len(s), 256, self.dim, device=self.device)
        one = c < N1
        if one.any():
            out[torch.from_numpy(one).to(self.device)] = self.base.frames(s[one], c[one])
        if (~one).any():
            rows = s[~one] * N2 + c[~one] - N1
            z = self.cz[torch.from_numpy(rows).to(self.device)] if torch.is_tensor(self.cz) else torch.from_numpy(self.cz[rows]).to(self.device)
            out[torch.from_numpy(~one).to(self.device)] = z.float() * self.cs[torch.from_numpy(rows).to(self.device)].float().unsqueeze(-1)
        return out

    def actions(self, s, c):
        """(a1, a2, has2) of candidates c in scenes s."""
        s, c = np.asarray(s), np.asarray(c)
        two = c >= N1
        j = np.where(two, c - N1, 0)
        k1 = np.where(two, self.step1[s, j], np.minimum(c, N1 - 1))
        st = torch.from_numpy(s).to(self.device)
        a1 = self.acts[st, torch.from_numpy(k1).to(self.device)]
        a2 = self.a2[st, torch.from_numpy(j).to(self.device)]
        return a1, a2, torch.from_numpy(two).to(self.device)

    def mid(self, s, c):
        """True end frame of the plan's first action (c >= 64)."""
        s, c = np.asarray(s), np.asarray(c)
        return self.base.frames(s, self.step1[s, c - N1])


def positives(sp):
    lab = sp.lab * sp.valid[sp.scene] * ~sp.mask
    return np.nonzero(lab)


def random_cands(sp, g, rng):
    c = rng.integers(NC, size=len(g))
    for _ in range(16):
        bad = ~sp.valid[sp.scene[g], c] | sp.mask[g, c]
        if not bad.any():
            break
        c[bad] = rng.integers(NC, size=int(bad.sum()))
    return c


def batch(sp, pos, bs, rng):
    pi = rng.integers(len(pos[0]), size=bs // 2)
    g = np.concatenate([pos[0][pi], rng.integers(len(sp.scene), size=bs - bs // 2)])
    c = np.concatenate([pos[1][pi], random_cands(sp, g[bs // 2:], rng)])
    return g, c, torch.from_numpy(sp.lab[g, c]).float().to(sp.device)


# ------------------------------------------------------------------------------------------------ scoring

@torch.no_grad()
def predict_all(pred, sp, s):
    """Predicted end frames of all 128 candidates of scene s: once for a single action, twice for a plan."""
    a1, a2, _ = sp.actions(np.full(NC, s), np.arange(NC))
    z0 = sp.start([s] * N1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        one = pred(z0, a1[:N1]).float()
        two = pred(one[torch.from_numpy(sp.step1[s]).to(sp.device)], a2[N1:]).float()
    return torch.cat([one, two])


@torch.no_grad()
def score(kind, sp, text, goals, scorer=None, pred=None, model=None):
    """(len(goals), 128) scores; invalid plans get -inf."""
    for x in (scorer, pred, model):
        if x is not None:
            x.eval()
    out, cache = [], {}
    for g in goals:
        s = int(sp.scene[g])
        if s not in cache:
            cache.clear()
            z0 = sp.start([s] * NC)
            if kind == "oracle":
                cache[s] = (z0, sp.end(np.full(NC, s), np.arange(NC)))
            elif kind == "jepa":
                cache[s] = (z0, predict_all(pred, sp, s))
            else:
                cache[s] = (z0, sp.actions(np.full(NC, s), np.arange(NC)))
        z0, x = cache[s]
        t = [y.expand(NC, *y.shape[1:]) for y in text(sp, g)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sc = (model(z0, *x, *t) if kind == "direct" else scorer(x, *t, z0=z0)).float()
        sc[~torch.from_numpy(sp.valid[s]).to(sp.device)] = -float("inf")
        out.append(sc)
    for x in (scorer, pred, model):
        if x is not None:
            x.train()
    return torch.stack(out).cpu().numpy()


def evaluate(scores, sp, goals):
    rows = []
    for sc, g in zip(scores, goals):
        s, lab = sp.scene[g], sp.lab[g]
        v = sp.valid[s]
        order = np.argsort(-sc)
        r = {"solvable": bool(lab[v].any()), "multi": bool(sp.meta["g_multi"][g]), "top1": int(lab[order[0]]),
             "top3": int(lab[order[:3]].any()), "random": float(lab[v].mean()), "pick_plan": int(order[0] >= N1),
             "only_plan": bool(not lab[:N1].any() and lab[N1:].any()), "type": str(sp.meta["g_type"][g]),
             "auc": auc(np.where(v, sc, -1e9)[v], lab[v]) if 0 < lab[v].sum() < v.sum() else float("nan")}
        for name, sl in (("plans", slice(N1, NC)), ("singles", slice(0, N1))):  # ranking within one pool
            l2, s2, v2 = lab[sl], sc[sl], v[sl]
            r[f"{name}_solvable"] = bool(l2[v2].any())
            r[f"{name}_top1"] = int(l2[np.argmax(np.where(v2, s2, -np.inf))]) if l2[v2].any() else 0
            r[f"{name}_random"] = float(l2[v2].mean()) if v2.any() else 0.0
        rows.append(r)
    return rows


def summarize(rows):
    def s(rr, k="top1", rk="random", need="solvable"):
        rr = [r for r in rr if r[need]]
        m = lambda key: round(float(np.mean([r[key] for r in rr])), 3) if rr else None
        return {"n": len(rr), "top1": m(k), "random": m(rk), "top3": m("top3") if k == "top1" else None,
                "auc": round(float(np.nanmean([r["auc"] for r in rr])), 3) if rr and k == "top1" else None,
                "pick_plan": m("pick_plan") if k == "top1" else None}
    one = [r for r in rows if not r["multi"]]
    return {"all": s(rows), "one_part": s(one), "two_part": s([r for r in rows if r["multi"]]),
            "only_by_plan": s([r for r in rows if r["only_plan"]]),
            "within_plans": s(one, "plans_top1", "plans_random", "plans_solvable"),
            "within_singles": s(one, "singles_top1", "singles_random", "singles_solvable")}


def report(split, summ):
    for sub, v in summ.items():
        if v["n"]:
            extra = f"   top3 {v['top3']:.3f}  auc {v['auc']:.3f}  picks a plan {v['pick_plan']:.2f}" if v["top3"] is not None else ""
            print(f"{split} / {sub:16s} {v['n']:5d}  top1 {v['top1']:.3f}  random {v['random']:.3f}{extra}", flush=True)


# ------------------------------------------------------------------------------------------------ train

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "oracle", "predictor", "scorer_ft", "direct"])
    ap.add_argument("--encoder", default="dinov2_s")
    ap.add_argument("--data", default="data/v6")
    ap.add_argument("--chains", default="data/v6_chains")
    ap.add_argument("--out", default=None)
    ap.add_argument("--scorer", default=None)
    ap.add_argument("--predictor", default=None)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=None, help="default: predictor 64, others 256")
    ap.add_argument("--feat", default=None, help="feature cache (default features_v6/<encoder>)")
    a = ap.parse_args()
    dev = "cuda"
    feat = a.feat or f"features_v6/{a.encoder}"
    if a.mode == "build":
        return build(a.data, a.chains, feat, a.encoder, dev)

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    text = TokenText(T5, dev)
    train, val = CSplit(feat, "train", dev), CSplit(feat, "val", dev)
    pos = positives(train)
    val_goals = np.flatnonzero(val.meta["g_eval"])
    dims = dict(feat_dim=train.dim, act_dim=train.acts.shape[-1], act_scale=1.0)
    scorer = TokenScorer(text.dim, layers=4, two_frame=True, feat_dim=train.dim).to(dev)
    pred = model = None
    if a.scorer:
        scorer.load_state_dict(torch.load(a.scorer))
    if a.mode in ("predictor", "scorer_ft"):
        pred = Predictor(**dims).to(dev)
        if a.mode == "scorer_ft":
            pred.load_state_dict(torch.load(a.predictor))
            pred.requires_grad_(False)
    if a.mode == "direct":
        model = DirectChainClassifier(text.dim, layers=10, **dims).to(dev)
    if a.mode == "predictor":
        scorer.requires_grad_(False)
    train_mod = {"oracle": scorer, "predictor": pred, "scorer_ft": scorer, "direct": model}[a.mode]
    steps = 5000 if a.mode == "scorer_ft" and a.steps == 20000 else a.steps
    every = 500 if a.mode == "scorer_ft" and a.eval_every == 1000 else a.eval_every
    lr = a.lr or (1e-4 if a.mode == "scorer_ft" else 3e-4)
    bs = a.bs or (64 if a.mode == "predictor" else 256)
    opt = torch.optim.AdamW(train_mod.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    kind = {"oracle": "oracle", "predictor": "jepa", "scorer_ft": "jepa", "direct": "direct"}[a.mode]
    print(f"{a.mode}: {sum(p.numel() for p in train_mod.parameters()) / 1e6:.2f}M params, {len(train.meta['scene_ids'])} "
          f"train scenes, {len(pos[0])} positive pairs, {len(val_goals)} val decisions "
          f"({int(val.meta['g_multi'][val_goals].sum())} two-part), {steps} steps", flush=True)
    tr_scenes = np.arange(len(train.meta["scene_ids"]))
    best, log, t0, tot = -1.0, [], time.time(), 0.0
    save = lambda: torch.save(train_mod.state_dict(), f"{a.out}/{'scorer' if a.mode == 'oracle' else 'model'}.pt")
    for step in range(1, steps + 1):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if a.mode == "predictor":  # single transitions, second-step transitions and the two-step rollout
                h = bs // 2
                s1, c1 = rng.choice(tr_scenes, h), rng.integers(N1, size=h)
                a1, _, _ = train.actions(s1, c1)
                l1 = F.mse_loss(pred(train.start(s1), a1).float(), train.end(s1, c1))
                s2 = rng.choice(tr_scenes, h)
                c2 = N1 + rng.integers(N2, size=h)
                ok = train.valid[s2, c2]
                s2, c2 = s2[ok], c2[ok]
                a1, a2, _ = train.actions(s2, c2)
                tgt = train.end(s2, c2)
                l2 = F.mse_loss(pred(train.mid(s2, c2), a2).float(), tgt)
                l3 = F.mse_loss(pred(pred(train.start(s2), a1), a2).float(), tgt)
                loss = (l1 + l2 + l3) / 3
            else:
                g, c, y = batch(train, pos, bs, rng)
                s = train.scene[g]
                z0 = train.start(s)
                if a.mode == "oracle":
                    logit = scorer(train.end(s, c), *text(train, g, rng), z0=z0)
                elif a.mode == "scorer_ft":
                    a1, a2, two = train.actions(s, c)
                    with torch.no_grad():
                        zp = pred(z0, a1)
                        zp = torch.where(two.view(-1, 1, 1), pred(zp, a2), zp)
                    logit = scorer(zp.float(), *text(train, g, rng), z0=z0)
                else:
                    logit = model(z0, *train.actions(s, c), *text(train, g, rng))
                loss = F.binary_cross_entropy_with_logits(logit.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_mod.parameters(), 1.0)
        opt.step(), sched.step()
        tot += loss.item()
        if step % every == 0 or step == steps:
            v = summarize(evaluate(score(kind, val, text, val_goals, scorer, pred, model), val, val_goals))
            log.append({"step": step, "train_loss": tot / every, **{f"val_{k}": x for k, x in v.items()}})
            print(f"step {step:6d}  train {tot / every:.4f}  val top1 {v['all']['top1']:.3f}  two-part "
                  f"{v['two_part']['top1']}  within plans {v['within_plans']['top1']}  {time.time() - t0:.0f}s", flush=True)
            tot = 0.0
            if v["all"]["top1"] > best:
                best = v["all"]["top1"]
                save()
    json.dump(log, open(f"{a.out}/log.json", "w"), indent=1)
    del train
    torch.cuda.empty_cache()
    train_mod.load_state_dict(torch.load(f"{a.out}/{'scorer' if a.mode == 'oracle' else 'model'}.pt"))
    results = {}
    print("selection success over 128 candidates (64 single actions + 64 two-action plans), solvable decisions", flush=True)
    for split in json.load(open(f"{feat}/splits.json"))[1:]:
        sp = CSplit(feat, split, dev)
        goals = np.flatnonzero(sp.meta["g_eval"])
        results[split] = summarize(evaluate(score(kind, sp, text, goals, scorer, pred, model), sp, goals))
        report(split, results[split])
    json.dump(results, open(f"{a.out}/results.json", "w"), indent=1)
    print("=== CHAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
