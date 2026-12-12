"""JEPA vs direct on v7 (gen_v7: per-decision pools of 32 single actions and 32 two-step plans).

Each decision ranks its own 64 candidates from the start frame. Every candidate is also labelled against all other
goals of its scene, so training sees the same outcome as a positive for one instruction and a negative for others.

  oracle     two-frame TokenScorer on the TRUE end frames: the JEPA's ceiling with this scorer
  predictor  Predictor trained on single transitions, first steps (start -> mid), second steps (true mid -> end) and
             the two-step rollout (its own prediction fed back); JEPA = predictor once for a single action, twice
             for a plan, then the frozen oracle scorer
  scorer_ft  the oracle scorer fine-tuned on predicted end frames (predictor frozen)
  direct     DirectChainClassifier: start frame + one or two actions + instruction -> success
Sizes as in v5/v6 (predictor 5.07M, scorer 3.54M, direct 8.35M).

    python -m robojepa.v7.exp build     --encoder dinov2_s
    python -m robojepa.v7.exp oracle    --encoder dinov2_s --out runs_v7/dinov2_s/oracle
    python -m robojepa.v7.exp direct    --encoder dinov2_s --out runs_v7/dinov2_s/direct
    python -m robojepa.v7.exp predictor --encoder dinov2_s --scorer runs_v7/dinov2_s/oracle/scorer.pt --out runs_v7/dinov2_s/pred
    python -m robojepa.v7.exp scorer_ft --encoder dinov2_s --scorer .../oracle/scorer.pt --predictor .../pred/model.pt --out .../ft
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
from robojepa.v4.oracle import GPU_BYTES, TokenText

SPLITS = ("train", "val", "test_id", "test_lang", "test_cam", "test_pos", "test_obj", "test_phys", "test_family")
NC, ND = 64, 4  # candidates per decision, decision slots per scene
T5 = "google-t5/t5-base"
TEXT = {"t5": T5,  # frozen instruction encoders (per-token last-layer features); decoders are embedding-trained
        "qwen3emb_06b": "Qwen/Qwen3-Embedding-0.6B", "qwen3emb_4b": "Qwen/Qwen3-Embedding-4B",
        "harrier_06b": "microsoft/harrier-oss-v1-0.6b"}
K_TRAIN = 4


# ------------------------------------------------------------------------------------------------ build

def act27(v, mu, sd):
    from robojepa.v6.chain_exp import raw_vec
    if not np.any(v):
        return np.zeros(14 + len(mu), np.float32)
    oh, x = raw_vec(v)
    return np.concatenate([oh, (x - mu) / sd])


def build(data, feat, name, device, stats_from):
    from gen_v6.language import instruction
    from robojepa.v6.features import Encoder
    os.makedirs(feat, exist_ok=True)
    st = np.load(f"{stats_from}/action_stats.npz") if os.path.exists(f"{stats_from}/action_stats.npz") else \
        np.load("features_v6/meta/action_stats.npz")
    mu, sd = st["mean"], st["std"]
    cs_path = f"{stats_from}/chan_stats.npz"
    if not os.path.exists(cs_path):  # an encoder without v6 features (DINOv3): statistics from v7 train frames
        cs_path = f"{feat}/chan_stats.npz"
        if not os.path.exists(cs_path):
            tr = sorted(p[:-5] for p in os.listdir(f"{data}/scenes") if p.endswith(".json")
                        and json.load(open(f"{data}/scenes/{p}"))["split"] == "train")
            e = Encoder(name, device)
            n, s1, s2 = 0, 0.0, 0.0
            for sid in tr[::max(1, len(tr) // 24)][:24]:
                z = np.load(f"{data}/scenes/{sid}.npz")
                imgs = np.concatenate([z["start"][None]] + [z[k][::4] for k in z.files if k.endswith(("_mid", "_final"))])
                h = e(imgs).flatten(0, 1).double()
                n, s1, s2 = n + len(h), s1 + h.sum(0), s2 + (h ** 2).sum(0)
            mean = s1 / n
            std = (s2 / n - mean ** 2).clamp_min(1e-6).sqrt().clamp_min(1e-3)
            np.savez(cs_path, mean=mean.float().cpu().numpy(), std=std.float().cpu().numpy())
            del e
            torch.cuda.empty_cache()
    cs = np.load(cs_path)
    cmu, csd = (torch.from_numpy(cs[k]).to(device) for k in ("mean", "std"))
    sids = sorted(p[:-5] for p in os.listdir(f"{data}/scenes") if p.endswith(".json"))
    by = defaultdict(list)
    for s in sids:
        by[json.load(open(f"{data}/scenes/{s}.json"))["split"]].append(s)
    splits = [sp for sp in SPLITS if by[sp]]
    json.dump(splits, open(f"{feat}/splits.json", "w"))
    enc = None
    for split in splits:
        if os.path.exists(f"{feat}/{split}_done"):
            print(f"{split}: done", flush=True)
            continue
        ss = by[split]
        n = len(ss)
        rows, r = [], 0  # frame rows: per scene the start, then per decision its mids, then its finals
        s_row = np.zeros(n, np.int64)
        d_mid_row, d_fin_row = np.full((n, ND), -1), np.full((n, ND), -1)
        c_valid = np.zeros((n, ND, NC), bool)
        c_two, c_aim1, c_aim2 = (np.zeros((n, ND, NC), bool) for _ in range(3))
        c_first = np.full((n, ND, NC), -1)
        c_a1, c_a2 = np.zeros((n, ND, NC, 14 + len(mu)), np.float32), np.zeros((n, ND, NC, 14 + len(mu)), np.float32)
        d_goal, d_kind, d_type = np.full((n, ND), -1), np.full((n, ND), "", object), np.full((n, ND), "", object)
        G = defaultdict(list)
        texts, cams, fams = [], [], []
        for i, sid in enumerate(ss):
            m = json.load(open(f"{data}/scenes/{sid}.json"))
            z = np.load(f"{data}/scenes/{sid}.npz")
            cams.append(m["camera"]), fams.append(m["family"])
            s_row[i] = r
            r += 1
            for k, d in enumerate(m["decisions"][:ND]):
                nm, nf = len(z[f"d{k}_mid"]), len(z[f"d{k}_final"])
                d_mid_row[i, k], d_fin_row[i, k] = r, r + nm
                r += nm + nf
                c_valid[i, k, :nf] = True
                c_two[i, k, :nf], c_first[i, k, :nf] = z[f"d{k}_two"], z[f"d{k}_first"]
                c_aim1[i, k, :nf], c_aim2[i, k, :nf] = z[f"d{k}_aim1"], z[f"d{k}_aim2"]
                for j in range(nf):
                    c_a1[i, k, j] = act27(z[f"d{k}_a1"][j], mu, sd)
                    c_a2[i, k, j] = act27(z[f"d{k}_a2"][j], mu, sd)
                d_kind[i, k], d_type[i, k] = d["kind"], d["type"]
            gid = [str(g) for g in z["goal_ids"]]
            dec_of = {d["goal_id"]: k for k, d in enumerate(m["decisions"][:ND])}
            goals = {g["goal_id"]: g for g in m["goals"]}
            pos = np.asarray(m["init_state"]["pos"])
            for col, g in enumerate(gid):
                text = m["texts"].get(g)
                if not text:
                    continue
                lab = np.zeros(ND * NC, np.int8)
                for k in range(len(m["decisions"][:ND])):
                    y = z[f"d{k}_default"][:, col]
                    lab[k * NC:k * NC + len(y)] = y
                if g in dec_of:
                    d_goal[i, dec_of[g]] = len(G["g_scene"])
                G["g_scene"].append(i), G["g_id"].append(g), G["g_type"].append(goals.get(g, {}).get("type", "and"))
                G["g_lab"].append(lab), G["g_dec"].append(dec_of.get(g, -1))
                tt = [text]
                if split == "train":
                    rng = np.random.default_rng([i, col, 81])
                    for _ in range(20 * K_TRAIN):
                        if len(tt) == K_TRAIN or g not in goals:
                            break
                        t, _ = instruction(goals[g], m["spec"], "train", rng, pos)
                        if t is not None and t not in tt:
                            tt.append(t)
                    tt += [tt[-1]] * (K_TRAIN - len(tt))
                texts.append(tt)
            rows.append(sid)
        np.savez(f"{feat}/{split}_meta.npz", scene_ids=np.array(ss), camera=np.array(cams), family=np.array(fams),
                 s_row=s_row, d_mid_row=d_mid_row, d_fin_row=d_fin_row, c_valid=c_valid, c_two=c_two, c_first=c_first,
                 c_aim1=c_aim1, c_aim2=c_aim2, c_a1=c_a1, c_a2=c_a2, d_goal=d_goal, d_kind=d_kind.astype(str),
                 d_type=d_type.astype(str), g_scene=np.array(G["g_scene"]), g_id=np.array(G["g_id"]),
                 g_type=np.array(G["g_type"]), g_lab=np.stack(G["g_lab"]), g_dec=np.array(G["g_dec"]), n_rows=r)
        np.save(f"{feat}/{split}_texts.npy", np.array(texts))
        nd = int((d_goal >= 0).sum())
        print(f"{split}: {n} scenes, {nd} decisions, {len(texts)} goals, {r} frames", flush=True)

        if enc is None:
            enc = Encoder(name, device)
        codes = scales = None

        def load(sid):
            m = json.load(open(f"{data}/scenes/{sid}.json"))
            z = np.load(f"{data}/scenes/{sid}.npz")
            parts = [z["start"][None]]
            for k in range(len(m["decisions"][:ND])):
                parts += [z[f"d{k}_mid"], z[f"d{k}_final"]]
            return np.concatenate(parts)

        with ThreadPoolExecutor(2) as pool:
            ahead = [pool.submit(load, s) for s in ss[:3]]
            for i in range(n):
                imgs = ahead.pop(0).result()
                if i + 3 < n:
                    ahead.append(pool.submit(load, ss[i + 3]))
                zz = torch.cat([enc(imgs[b:b + 64]) for b in range(0, len(imgs), 64)])
                q, s = quantize((zz - cmu) / csd)
                if codes is None:
                    codes = np.lib.format.open_memmap(f"{feat}/{split}_z.npy", "w+", np.int8, (r, 256, q.shape[-1]))
                    scales = np.zeros((r, 256), np.float16)
                a = s_row[i]
                codes[a:a + len(q)], scales[a:a + len(q)] = q, s
                if i % 50 == 0:
                    print(f"{split}: frames {i}/{n}", flush=True)
        codes.flush()
        np.save(f"{feat}/{split}_scale.npy", scales)
        open(f"{feat}/{split}_done", "w").write("ok")
    print("V7_BUILD_DONE", flush=True)


# ------------------------------------------------------------------------------------------------ data

class Split:
    """Frames and the goal table of one v7 split. A candidate is addressed by (scene, slot), slot = decision * 64
    + index in that decision's pool."""

    def __init__(self, feat, split, device, on_gpu=None):
        m = np.load(f"{feat}/{split}_meta.npz")
        self.meta = {k: m[k] for k in m.files}
        z = np.load(f"{feat}/{split}_z.npy", mmap_mode="r")
        on_gpu = z.nbytes < GPU_BYTES if on_gpu is None else on_gpu
        self.z = torch.from_numpy(np.ascontiguousarray(z)).to(device) if on_gpu else z
        self.s = torch.from_numpy(np.load(f"{feat}/{split}_scale.npy")).to(device)
        self.dim, self.device, self.name = z.shape[-1], device, split
        M = self.meta
        self.scene, self.lab = M["g_scene"], M["g_lab"]
        n = len(M["scene_ids"])
        self.valid = M["c_valid"].reshape(n, ND * NC)
        self.two = M["c_two"].reshape(n, ND * NC)
        self.first = M["c_first"].reshape(n, ND * NC)
        self.aimed = np.where(M["c_two"], M["c_aim2"], M["c_aim1"]).reshape(n, ND * NC)  # the last action was aimed
        self.a1 = torch.from_numpy(M["c_a1"].reshape(n, ND * NC, -1)).to(device)
        self.a2 = torch.from_numpy(M["c_a2"].reshape(n, ND * NC, -1)).to(device)
        self.strings = np.load(f"{feat}/{split}_texts.npy")

    def _rows(self, rows):
        rows = np.asarray(rows)
        t = torch.from_numpy(rows).to(self.device)
        z = self.z[t] if torch.is_tensor(self.z) else torch.from_numpy(self.z[rows]).to(self.device)
        return z.float() * self.s[t].float().unsqueeze(-1)

    def start(self, s):
        return self._rows(self.meta["s_row"][np.asarray(s)])

    def end(self, s, slot):
        s, slot = np.asarray(s), np.asarray(slot)
        return self._rows(self.meta["d_fin_row"][s, slot // NC] + slot % NC)

    def mid(self, s, slot):
        s, slot = np.asarray(s), np.asarray(slot)
        return self._rows(self.meta["d_mid_row"][s, slot // NC] + self.first[s, slot])

    def actions(self, s, slot):
        s, slot = np.asarray(s), np.asarray(slot)
        st, sl = torch.from_numpy(s).to(self.device), torch.from_numpy(slot).to(self.device)
        return self.a1[st, sl], self.a2[st, sl], torch.from_numpy(self.two[s, slot]).to(self.device)

    def decisions(self):
        """(scene, decision, goal row) of every decision."""
        s, k = np.nonzero(self.meta["d_goal"] >= 0)
        return s, k, self.meta["d_goal"][s, k]


def positives(sp):
    lab = sp.lab * sp.valid[sp.scene]
    return np.nonzero(lab)


def random_slots(sp, g, rng):
    c = rng.integers(ND * NC, size=len(g))
    for _ in range(32):
        bad = ~sp.valid[sp.scene[g], c]
        if not bad.any():
            break
        c[bad] = rng.integers(ND * NC, size=int(bad.sum()))
    return c


def batch(sp, pos, bs, rng):
    pi = rng.integers(len(pos[0]), size=bs // 2)
    g = np.concatenate([pos[0][pi], rng.integers(len(sp.scene), size=bs - bs // 2)])
    c = np.concatenate([pos[1][pi], random_slots(sp, g[bs // 2:], rng)])
    return g, c, torch.from_numpy(sp.lab[g, c]).float().to(sp.device)


# ------------------------------------------------------------------------------------------------ scoring

@torch.no_grad()
def predict_pool(pred, sp, s, k):
    """Predicted end frames of decision k's 64 candidates: once for a single action, twice for a plan."""
    slots = k * NC + np.arange(NC)
    a1, a2, two = sp.actions(np.full(NC, s), slots)
    z0 = sp.start([s] * NC)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        p1 = pred(z0, a1).float()
        p2 = pred(p1, a2).float()
    return torch.where(two.view(-1, 1, 1), p2, p1)


@torch.no_grad()
def score(kind, sp, text, dec, scorer=None, pred=None, model=None):
    """(n_decisions, 64) scores; invalid candidates -inf."""
    for x in (scorer, pred, model):
        if x is not None:
            x.eval()
    out = []
    for s, k, g in zip(*dec):
        slots = k * NC + np.arange(NC)
        z0 = sp.start([s] * NC)
        t = [y.expand(NC, *y.shape[1:]) for y in text(sp, g)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if kind == "oracle":
                sc = scorer(sp.end(np.full(NC, s), slots), *t, z0=z0)
            elif kind == "jepa":
                sc = scorer(predict_pool(pred, sp, s, k), *t, z0=z0)
            else:
                sc = model(z0, *sp.actions(np.full(NC, s), slots), *t)
        sc = sc.float()
        sc[~torch.from_numpy(sp.valid[s, slots]).to(sp.device)] = -float("inf")
        out.append(sc)
    for x in (scorer, pred, model):
        if x is not None:
            x.train()
    return torch.stack(out).cpu().numpy()


def evaluate(scores, sp, dec):
    rows = []
    for sc, s, k, g in zip(scores, *dec):
        slots = k * NC + np.arange(NC)
        lab, v, two, aim = sp.lab[g, slots], sp.valid[s, slots], sp.two[s, slots], sp.aimed[s, slots]
        o = np.argsort(-sc)
        r = {"solvable": bool(lab[v].any()), "kind": str(sp.meta["d_kind"][s, k]), "top1": int(lab[o[0]]),
             "top3": int(lab[o[:3]].any()), "random": float(lab[v].mean()),
             "proposal": float(lab[v & aim].mean()) if (v & aim).any() else float(lab[v].mean()),
             "pick_plan": int(two[o[0]]),
             "auc": auc(sc[v], lab[v]) if 0 < lab[v].sum() < v.sum() else float("nan")}
        for name, m in (("plans", v & two), ("singles", v & ~two)):
            r[f"{name}_solvable"] = bool(lab[m].any())
            r[f"{name}_top1"] = int(lab[np.argmax(np.where(m, sc, -np.inf))]) if lab[m].any() else 0
            r[f"{name}_random"] = float(lab[m].mean()) if m.any() else 0.0
        rows.append(r)
    return rows


def summarize(rows):
    def s(rr, k="top1", rk="random", need="solvable"):
        rr = [r for r in rr if r[need]]
        m = lambda key: round(float(np.mean([r[key] for r in rr])), 3) if rr else None
        full = k == "top1"
        return {"n": len(rr), "top1": m(k), "random": m(rk), "proposal": m("proposal") if full else None,
                "top3": m("top3") if full else None, "pick_plan": m("pick_plan") if full else None,
                "auc": round(float(np.nanmean([r["auc"] for r in rr])), 3) if rr and full else None}
    one = [r for r in rows if r["kind"] == "one"]
    two = [r for r in rows if r["kind"] != "one"]
    out = {"all": s(rows), "one_step": s(one), "two_step": s(two),
           "within_plans": s(rows, "plans_top1", "plans_random", "plans_solvable"),
           "within_singles": s(rows, "singles_top1", "singles_random", "singles_solvable")}
    for kd in sorted({r["kind"] for r in two}):
        out[f"two_{kd}"] = s([r for r in two if r["kind"] == kd])
    return out


def report(split, summ):
    for sub, v in summ.items():
        if v["n"]:
            extra = (f"  proposal {v['proposal']:.3f}  top3 {v['top3']:.3f}  auc {v['auc']:.3f}  picks a plan {v['pick_plan']:.2f}"
                     if v["top3"] is not None else "")
            print(f"{split} / {sub:15s} {v['n']:5d}  top1 {v['top1']:.3f}  random {v['random']:.3f}{extra}", flush=True)


# ------------------------------------------------------------------------------------------------ train

def listwise(mode, sp, td, rng, n, text, scorer, pred, model):
    """-log P(pick a positive) under a softmax over each sampled decision's valid candidates."""
    i = rng.integers(len(td[0]), size=n)
    s, k, g = (x[i] for x in td)
    slots = (k[:, None] * NC + np.arange(NC)).reshape(-1)
    ss, gg = np.repeat(s, NC), np.repeat(g, NC)
    emb, pad = text(sp, g, rng)
    emb, pad = emb.repeat_interleave(NC, 0), pad.repeat_interleave(NC, 0)
    z0 = sp.start(ss)
    if mode == "oracle":
        logit = scorer(sp.end(ss, slots), emb, pad, z0=z0)
    elif mode == "scorer_ft":
        a1, a2, two = sp.actions(ss, slots)
        with torch.no_grad():
            p1 = pred(z0, a1)
            zp = torch.where(two.view(-1, 1, 1), pred(p1, a2), p1)
        logit = scorer(zp.float(), emb, pad, z0=z0)
    else:
        logit = model(z0, *sp.actions(ss, slots), emb, pad)
    logit = logit.float().view(n, NC)
    v = torch.from_numpy(sp.valid[ss, slots].reshape(n, NC)).to(sp.device)
    y = torch.from_numpy(sp.lab[gg, slots].reshape(n, NC).astype(bool)).to(sp.device) & v
    logit = logit.masked_fill(~v, -1e4)
    return (torch.logsumexp(logit, 1) - torch.logsumexp(logit.masked_fill(~y, -1e4), 1)).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "oracle", "predictor", "scorer_ft", "direct"])
    ap.add_argument("--encoder", default="dinov2_s")
    ap.add_argument("--data", default="data/v7")
    ap.add_argument("--feat", default=None, help="feature cache (default features_v7/<encoder>)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--scorer", default=None)
    ap.add_argument("--predictor", default=None)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--text", choices=list(TEXT), default="t5", help="frozen instruction encoder")
    ap.add_argument("--eval_only", action="store_true", help="skip training; evaluate the checkpoint in --out")
    ap.add_argument("--list_w", type=float, default=0.0,
                    help="weight of a listwise loss over whole training decisions (softmax over the 64 candidates "
                         "of a decision, all its positives count), added to the pairwise BCE; 0 = off")
    ap.add_argument("--list_n", type=int, default=4, help="decisions per step for the listwise loss")
    ap.add_argument("--accum", type=int, default=1, help="split each batch into this many chunks (memory only)")
    ap.add_argument("--size", choices=["base", "big"], default="base",
                    help="base: scorer d256 x4 layers (3.5M), direct d256 x10; big: scorer d384 x8, direct d384 x12")
    ap.add_argument("--balanced", action="store_true", help="balanced two-step / one-step batches (robojepa.v7.balanced)")
    a = ap.parse_args()
    dev = "cuda"
    feat = a.feat or f"features_v7/{a.encoder}"
    if a.mode == "build":
        return build(a.data, feat, a.encoder, dev, f"features_v6/{a.encoder}")

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    text = TokenText(TEXT[a.text], dev)
    train, val = Split(feat, "train", dev), Split(feat, "val", dev)
    pos = positives(train)
    bal = None
    if a.balanced:
        from robojepa.v7.balanced import Balanced
        bal = Balanced(train, feat)
    vdec = val.decisions()
    dims = dict(feat_dim=train.dim, act_dim=train.a1.shape[-1], act_scale=1.0)
    sd, sl, dl = (256, 4, 10) if a.size == "base" else (384, 8, 12)
    scorer = TokenScorer(text.dim, d=sd, layers=sl, two_frame=True, feat_dim=train.dim).to(dev)
    pred = model = None
    if a.scorer:
        scorer.load_state_dict(torch.load(a.scorer))
    if a.mode in ("predictor", "scorer_ft"):
        pred = Predictor(**dims).to(dev)
        if a.mode == "scorer_ft":
            pred.load_state_dict(torch.load(a.predictor))
            pred.requires_grad_(False)
    if a.mode == "direct":
        model = DirectChainClassifier(text.dim, d=sd, layers=dl, **dims).to(dev)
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
    n_two = int((val.meta["d_kind"][vdec[0], vdec[1]] != "one").sum())
    print(f"{a.mode}: {sum(p.numel() for p in train_mod.parameters()) / 1e6:.2f}M params, {len(train.meta['scene_ids'])} "
          f"train scenes, {len(pos[0])} positive pairs, {len(vdec[0])} val decisions ({n_two} two-step), {steps} steps",
          flush=True)
    # predictor transitions: single actions, and plans (first step, second step, rollout)
    S_all = np.arange(len(train.meta["scene_ids"]))
    one_slots = np.argwhere(train.valid & ~train.two)
    two_slots = np.argwhere(train.valid & train.two)
    # listwise loss: training decisions with at least one valid positive in their own 64-candidate pool
    td = train.decisions()
    keep = [i for i, (s, k, g) in enumerate(zip(*td))
            if (train.lab[g, k * NC:(k + 1) * NC] * train.valid[s, k * NC:(k + 1) * NC]).any()]
    td = tuple(x[keep] for x in td)
    if a.list_w:
        print(f"listwise loss on {len(keep)} solvable training decisions, weight {a.list_w}", flush=True)
    best, log, t0, tot = -1.0, [], time.time(), 0.0
    fname = "scorer.pt" if a.mode == "oracle" else "model.pt"
    def pair_loss(g, c, y):
        s = train.scene[g]
        z0 = train.start(s)
        if a.mode == "oracle":
            logit = scorer(train.end(s, c), *text(train, g, rng), z0=z0)
        elif a.mode == "scorer_ft":
            a1, a2, two = train.actions(s, c)
            with torch.no_grad():
                p1 = pred(z0, a1)
                zp = torch.where(two.view(-1, 1, 1), pred(p1, a2), p1)
            logit = scorer(zp.float(), *text(train, g, rng), z0=z0)
        else:
            logit = model(z0, *train.actions(s, c), *text(train, g, rng))
        return F.binary_cross_entropy_with_logits(logit.float(), y)

    # crash-safe resume: full training state after every validation, written atomically, removed when training ends
    ck, start = f"{a.out}/resume.pt", 1
    if os.path.exists(ck) and not a.eval_only:
        c = torch.load(ck, map_location="cpu", weights_only=False)
        train_mod.load_state_dict(c["model"]), opt.load_state_dict(c["opt"]), sched.load_state_dict(c["sched"])
        rng.bit_generator.state = c["np"]
        torch.set_rng_state(c["torch"]), torch.cuda.set_rng_state(c["cuda"])
        start, best, log, t0 = c["step"] + 1, c["best"], c["log"], time.time() - c["secs"]
        print(f"resumed after step {c['step']} (best val top1 {best:.3f})", flush=True)
    for step in range(start, 0 if a.eval_only else steps + 1):
        opt.zero_grad(set_to_none=True)
        if a.mode == "predictor":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = bs // 2
                s1, c1 = one_slots[rng.integers(len(one_slots), size=h)].T
                a1, _, _ = train.actions(s1, c1)
                l1 = F.mse_loss(pred(train.start(s1), a1).float(), train.end(s1, c1))
                s2, c2 = two_slots[rng.integers(len(two_slots), size=h)].T
                a1, a2, _ = train.actions(s2, c2)
                z0, zm, zf = train.start(s2), train.mid(s2, c2), train.end(s2, c2)
                p1 = pred(z0, a1)
                lm = F.mse_loss(p1.float(), zm)
                l2 = F.mse_loss(pred(zm, a2).float(), zf)
                lr_ = F.mse_loss(pred(p1, a2).float(), zf)
                loss = (l1 + lm + l2 + lr_) / 4
            loss.backward()
        else:
            if bal is not None:
                g, c, y = bal.batch(bs, rng, random_slots)
                y = torch.from_numpy(y).float().to(dev)
            else:
                g, c, y = batch(train, pos, bs, rng)
            loss = 0.0
            for ch in np.array_split(np.arange(bs), a.accum):  # gradient accumulation: same batch, less memory
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lc = pair_loss(g[ch], c[ch], y[torch.from_numpy(ch).to(dev)]) * (len(ch) / bs)
                lc.backward()
                loss = loss + lc.detach()
            if a.list_w:  # separate backward pass
                for _ in range(a.accum if a.list_n >= a.accum else 1):
                    n = max(1, a.list_n // a.accum)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lw = listwise(a.mode, train, td, rng, n, text, scorer, pred, model) * (n / a.list_n)
                    (a.list_w * lw).backward()
                    loss = loss + a.list_w * lw.detach()
        torch.nn.utils.clip_grad_norm_(train_mod.parameters(), 1.0)
        opt.step(), sched.step()
        tot += loss.item()
        if step % every == 0 or step == steps:
            v = summarize(evaluate(score(kind, val, text, vdec, scorer, pred, model), val, vdec))
            log.append({"step": step, "train_loss": tot / every, **{f"val_{k}": x for k, x in v.items()}})
            print(f"step {step:6d}  train {tot / every:.4f}  val top1 {v['all']['top1']:.3f}  one-step "
                  f"{v['one_step']['top1']}  two-step {v['two_step']['top1']}  {time.time() - t0:.0f}s", flush=True)
            tot = 0.0
            if v["all"]["top1"] > best:
                best = v["all"]["top1"]
                torch.save(train_mod.state_dict(), f"{a.out}/{fname}.tmp")
                os.replace(f"{a.out}/{fname}.tmp", f"{a.out}/{fname}")
            with open(ck + ".tmp", "wb") as fh:
                torch.save({"model": train_mod.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "np": rng.bit_generator.state, "torch": torch.get_rng_state(),
                            "cuda": torch.cuda.get_rng_state(), "step": step, "best": best, "log": log,
                            "secs": time.time() - t0}, fh)
                fh.flush(), os.fsync(fh.fileno())
            os.replace(ck + ".tmp", ck)
    if not a.eval_only:
        torch.save(train_mod.state_dict(), f"{a.out}/last.pt")
        json.dump(log, open(f"{a.out}/log.json", "w"), indent=1)
        if os.path.exists(ck):
            os.remove(ck)
    del train
    torch.cuda.empty_cache()
    train_mod.load_state_dict(torch.load(f"{a.out}/{fname}"))
    results, per_dec = {}, {}
    print("selection success over each decision's 64 candidates (32 single actions + 32 two-step plans), solvable "
          "decisions; proposal = a random aimed candidate", flush=True)
    for split in json.load(open(f"{feat}/splits.json"))[1:]:
        sp = Split(feat, split, dev)
        dec = sp.decisions()
        rows = evaluate(score(kind, sp, text, dec, scorer, pred, model), sp, dec)
        per_dec[split] = [{"scene": int(s), "decision": int(k), **r} for r, s, k in zip(rows, dec[0], dec[1])]
        results[split] = summarize(rows)
        report(split, results[split])
    json.dump(results, open(f"{a.out}/results.json", "w"), indent=1)
    json.dump(per_dec, open(f"{a.out}/per_decision.json", "w"))
    print("=== V7_DONE", flush=True)


if __name__ == "__main__":
    main()
