"""Feature caches for v6 (gen_v6: Panda with a gripper, 14 action types, hidden physics), one per frozen encoder.

Same layout as the v4/v5 caches, so robojepa.v4.oracle / pilot train on them unchanged:
  <out>/{split}_z.npy      (n_scenes * 65, 256, D) int8: per scene the start frame, then the settled final frame
                           of each of the 64 goal-blind rollouts; <out>/{split}_scale.npy the per-token scale
  <out>/{split}_meta.npz   goal table (every goal with an instruction), labels (n_goals, 64), test_act mask,
                           no-physics rule pick, eval decisions, action vectors (n_scenes, 64, 27)
  <out>/{split}_texts.npy  instruction strings; train goals get 4 paraphrases from gen_v6.language
Encoders (--encoder), all 256 tokens per frame:
  dinov2_s    facebook/dinov2-small, 224 px              22M,  D 384   (the v4/v5 encoder)
  dinov2_l    facebook/dinov2-large, 224 px              304M, D 1024
  vjepa2_l    facebook/vjepa2-vitl-fpc64-256, 256 px     300M, D 1024  (the frame repeated for one 2-frame tubelet)
  vjepa21_g   V-JEPA 2.1 ViT-G/384 (RoboJEPA's), 256 px  1.8B, D 1664  (robojepa.v5.rj_cache.load_encoder)
  dinov3_b    facebook/dinov3-vitb16-pretrain-lvd1689m, 256 px  86M, D 768  (v7 only; gated on Hugging Face)
Every encoder's tokens are standardized per channel (train statistics) before int8 quantization, so no encoder
loses resolution to a few large-offset channels (V-JEPA has |mean| up to ~8 against a median std of ~0.4).

Action vector: one-hot action type (14) + gen_v6's 11 parameters [x0, y0, z0, x1, y1, z1, yaw0, yaw1, opening,
speed, tilt] with the two yaws as sin/cos, standardized with train statistics (27 numbers).

    python -m robojepa.v6.features --meta_only --out features_v6/meta          # goal tables, texts, actions
    python -m robojepa.v6.features --encoder dinov2_s --out features_v6/dinov2_s
"""
import argparse
import csv
import json
import os
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from robojepa.v4.features import quantize

SPLITS = ("train", "val", "test_id", "test_lang", "test_cam", "test_pos", "test_obj", "test_phys", "test_family")
N_CAND, N_TYPES, K_TRAIN = 64, 14, 4
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
FIXTURE_GOALS = ("drawer_open", "drawer_closed", "lid_open", "lid_closed")


class Encoder:
    def __init__(self, name, device):
        self.name, self.device = name, device
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
        if name.startswith("dinov2"):
            from transformers import AutoModel
            hf = {"dinov2_s": "facebook/dinov2-small", "dinov2_l": "facebook/dinov2-large"}[name]
            self.model, self.size = AutoModel.from_pretrained(hf, dtype=torch.float16).to(device).eval(), 224
        elif name.startswith("dinov3"):  # gated on Hugging Face: needs an accepted license and `hf auth login`
            from transformers import AutoModel
            hf = {"dinov3_s": "facebook/dinov3-vits16-pretrain-lvd1689m",
                  "dinov3_b": "facebook/dinov3-vitb16-pretrain-lvd1689m"}[name]
            self.model, self.size = AutoModel.from_pretrained(hf, dtype=torch.float16).to(device).eval(), 256
            self.skip = 1 + self.model.config.num_register_tokens  # CLS + registers before the 16x16 patches
        elif name == "vjepa2_l":
            from transformers import VJEPA2Model
            self.model = VJEPA2Model.from_pretrained("facebook/vjepa2-vitl-fpc64-256", dtype=torch.float16).to(device).eval()
            self.size = 256
        elif name == "vjepa21_g":
            from robojepa.v5.rj_cache import load_encoder
            rj = os.environ.get("ROBO_JEPA", os.path.expanduser("~/Public/robo_jepa"))
            self.model = load_encoder(f"{rj}/checkpoints/vjepa2_1_vitG_384_target_bf16.pt", rj, device)
            self.size = 256
        else:
            raise ValueError(name)

    @torch.no_grad()
    def __call__(self, imgs, bs=32):
        """(N,256,256,3) uint8 -> (N,256,D) float32 patch tokens."""
        out = []
        for i in range(0, len(imgs), bs):
            x = torch.from_numpy(imgs[i:i + bs]).to(self.device).permute(0, 3, 1, 2).float() / 255
            if self.size != x.shape[-1]:
                x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", antialias=True, align_corners=False)
            x = (x - self.mean) / self.std
            if self.name.startswith("dinov2"):
                h = self.model(pixel_values=x.half()).last_hidden_state[:, 1:]
            elif self.name.startswith("dinov3"):
                h = self.model(pixel_values=x.half()).last_hidden_state[:, self.skip:]
            elif self.name == "vjepa2_l":
                h = self.model(pixel_values_videos=x.half().unsqueeze(1).expand(-1, 2, -1, -1, -1)).last_hidden_state
            else:
                with torch.autocast(torch.device(self.device).type, dtype=torch.bfloat16):
                    h = self.model(x.unsqueeze(2)).float()
                h = F.layer_norm(h, (h.size(-1),))
            assert h.shape[1] == 256, h.shape
            out.append(h.float())
        return torch.cat(out)


def scene_ids(data):
    by = defaultdict(list)
    for f in sorted(os.listdir(f"{data}/scenes")):
        if f.endswith(".json") and "rows" not in f:
            sid = f[:-5]
            by[json.load(open(f"{data}/scenes/{f}"))["spec"]["v6_split"]].append(sid)
    return by


def load_frames(data, sid):
    lab = np.load(f"{data}/scenes/{sid}_labels.npz")
    imgs = [np.load(f"{data}/scenes/{sid}_initial.npz")["initial"]]
    for tid in lab["traj_ids"]:
        t = np.load(f"{data}/trajs/{tid}.npz")
        imgs.append(t["keyframes"][list(t["keyframe_names"]).index("final")])
    return np.stack(imgs)


# ---------------------------------------------------------------- goal tables, actions, texts (encoder-free)

def action_rows(data):
    rows = defaultdict(dict)
    for r in csv.DictReader(open(f"{data}/manifest.csv")):
        rows[r["scene_id"]][int(r["candidate_id"])] = r
    return rows


def raw_action(r):
    v = [float(r[f"v{k}"]) for k in range(12)]
    oh = np.zeros(N_TYPES, np.float32)
    oh[int(v[0])] = 1
    x0, y0, z0, x1, y1, z1, yaw0, yaw1, opening, speed, tilt = v[1:]
    cont = [x0, y0, z0, x1, y1, z1, np.sin(yaw0), np.cos(yaw0), np.sin(yaw1), np.cos(yaw1), opening, speed, tilt]
    return oh, np.array(cont, np.float32)


def rule_pick(goal, sc, rows):
    """No-physics reference rule (privileged state, no dynamics): among rollouts whose sampler acted on the goal's
    object (for drawer / lid goals: on its fixture), the one whose end point (x1, y1) is closest to where the
    object should end up (gen_v6.goals.target_point). -1 if no rollout acted on it."""
    from gen_v6.goals import target_point
    S0 = {k: np.asarray(v) for k, v in sc["init_state"].items()}
    if goal["type"] in FIXTURE_GOALS:
        want, acts = goal.get("f"), ("drawer", "lid")
    else:
        want, acts = goal.get("a"), None
    if want is None:
        return -1
    ix = [c for c, r in rows.items() if r["sampler_object"] != "" and int(float(r["sampler_object"])) == want
          and (acts is None or r["action"] in acts) and (acts is not None or r["action"] not in ("drawer", "lid"))]
    if not ix:
        return -1
    tp = target_point(goal, sc["spec"], S0)
    if tp is None:
        return int(ix[0])
    end = np.array([[float(rows[c]["v4"]), float(rows[c]["v5"])] for c in ix])
    return int(ix[int(np.argmin(np.linalg.norm(end - np.asarray(tp)[:2], axis=1)))])


def build_meta(data, out):
    from gen_v6.language import instruction
    os.makedirs(out, exist_ok=True)
    by, rows = scene_ids(data), action_rows(data)
    splits = [sp for sp in SPLITS if by[sp]]  # all nine on the full data; a smoke subset may lack some
    json.dump(splits, open(f"{out}/splits.json", "w"))
    cont = np.stack([raw_action(r)[1] for s in by["train"] for r in rows[s].values()])
    mu, sd = cont.mean(0), cont.std(0)
    sd[sd < 1e-4] = 1.0
    np.savez(f"{out}/action_stats.npz", mean=mu, std=sd)
    for split in splits:
        sids = by[split]
        acts = np.zeros((len(sids), N_CAND, N_TYPES + len(mu)), np.float32)
        G = defaultdict(list)
        texts = []
        for i, sid in enumerate(sids):
            sc = json.load(open(f"{data}/scenes/{sid}.json"))
            lab = np.load(f"{data}/scenes/{sid}_labels.npz")
            assert [str(t) for t in lab["traj_ids"]] == [f"{sid}_c{c:02d}" for c in range(N_CAND)]
            for c in range(N_CAND):
                oh, x = raw_action(rows[sid][c])
                acts[i, c] = np.concatenate([oh, (x - mu) / sd])
            col = {str(g): k for k, g in enumerate(lab["goal_ids"])}
            evals = {e["goal_id"]: e["source"] for e in sc["eval_goals"]}
            pos = np.asarray(sc["init_state"]["pos"])
            for g in sc["goals"]:
                gid = g["goal_id"]
                text = sc["instructions"].get(gid)
                if text is None or gid not in col:
                    continue
                G["g_scene"].append(i), G["g_id"].append(gid), G["g_type"].append(g["type"])
                G["g_lab"].append(lab["default"][:, col[gid]].astype(np.int8))
                G["g_mask"].append(lab["act_heldout"][:, col[gid]].astype(bool))
                G["g_eval"].append(gid in evals), G["g_source"].append(evals.get(gid, ""))
                G["g_rule"].append(rule_pick(g, sc, rows[sid]) if gid in evals else -1)
                tt = [text]
                if split == "train":
                    rng = np.random.default_rng([i, len(texts), 31])
                    for _ in range(20 * K_TRAIN):
                        if len(tt) == K_TRAIN:
                            break
                        t, _ = instruction(g, sc["spec"], "train", rng, pos)
                        if t is not None and t not in tt:
                            tt.append(t)
                    tt += [tt[-1]] * (K_TRAIN - len(tt))
                texts.append(tt)
            if i % 100 == 0:
                print(f"{split}: {i}/{len(sids)}", flush=True)
        cams = [json.load(open(f"{data}/scenes/{s}.json"))["spec"]["camera"] for s in sids]
        np.savez(f"{out}/{split}_meta.npz", scene_ids=np.array(sids), camera=np.array(cams), actions=acts,
                 g_scene=np.array(G["g_scene"]), g_text=np.arange(len(texts)), g_id=np.array(G["g_id"]),
                 g_type=np.array(G["g_type"]), g_lab=np.stack(G["g_lab"]), g_mask=np.stack(G["g_mask"]),
                 g_rule=np.array(G["g_rule"]), g_eval=np.array(G["g_eval"]), g_source=np.array(G["g_source"]))
        np.save(f"{out}/{split}_texts.npy", np.array(texts))
        ev = np.array(G["g_eval"])
        print(f"{split}: {len(sids)} scenes, {len(texts)} goals, {ev.sum()} eval decisions "
              f"({np.stack(G['g_lab'])[ev].any(1).mean():.2f} solvable), e.g. {texts[0]}", flush=True)


# ---------------------------------------------------------------- frame features (one encoder)

def encode(data, meta, out, name, device, limit=None):
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(meta):  # goal tables are encoder-free: copy them next to the frames
        if f.endswith((".npz", ".npy", ".json")):
            shutil.copy(f"{meta}/{f}", f"{out}/{f}")
    enc = Encoder(name, device)
    by = scene_ids(data)
    stats = f"{out}/chan_stats.npz"
    if not os.path.exists(stats):
        sample = by["train"][::max(1, len(by["train"]) // 24)][:24]
        z = torch.cat([enc(load_frames(data, s)) for s in sample]).flatten(0, 1)
        np.savez(stats, mean=z.mean(0).cpu().numpy(), std=z.std(0).clamp_min(1e-3).cpu().numpy())
    st = np.load(stats)
    mu, sd = (torch.from_numpy(st[k]).to(device) for k in ("mean", "std"))
    for split in json.load(open(f"{meta}/splits.json")):
        if os.path.exists(f"{out}/{split}_done"):
            print(f"{split}: done", flush=True)
            continue
        sids = by[split][:limit]
        assert list(np.load(f"{meta}/{split}_meta.npz")["scene_ids"][:len(sids)]) == sids
        z0 = enc(load_frames(data, sids[0]))
        codes = np.lib.format.open_memmap(f"{out}/{split}_z.npy", "w+", np.int8, (len(sids) * (N_CAND + 1), 256, z0.shape[-1]))
        scales = np.zeros((len(sids) * (N_CAND + 1), 256), np.float16)
        with ThreadPoolExecutor(4) as pool:
            # bounded prefetch: pool.map would queue every scene at once, and with a slow (large) encoder the
            # decoded frames (~13 MB per scene) pile up in RAM until the process is OOM-killed
            ahead = [pool.submit(load_frames, data, s) for s in sids[:8]]
            for i in range(len(sids)):
                imgs = ahead.pop(0).result()
                if i + 8 < len(sids):
                    ahead.append(pool.submit(load_frames, data, sids[i + 8]))
                q, s = quantize((enc(imgs) - mu) / sd)
                rows = slice(i * (N_CAND + 1), (i + 1) * (N_CAND + 1))
                codes[rows], scales[rows] = q, s
                if i % 100 == 0:
                    print(f"{split}: {i}/{len(sids)}", flush=True)
        codes.flush()
        np.save(f"{out}/{split}_scale.npy", scales)
        open(f"{out}/{split}_done", "w").write("ok")
        print(f"{split}: {len(sids)} scenes, D {z0.shape[-1]}", flush=True)
    print("FEATURES_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v6")
    ap.add_argument("--meta", default="features_v6/meta")
    ap.add_argument("--meta_only", action="store_true")
    ap.add_argument("--encoder", choices=["dinov2_s", "dinov2_l", "vjepa2_l", "vjepa21_g"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="first N scenes per split (smoke test; needs a matching meta)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.meta_only:
        build_meta(a.data, a.out)
    else:
        encode(a.data, a.meta, a.out, a.encoder, a.device, a.limit)


if __name__ == "__main__":
    main()
