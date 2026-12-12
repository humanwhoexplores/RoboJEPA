"""Animated GIFs of the Panda arm executing successful v7 candidates, for the slide deck.

Rebuilds a scene from its stored spec, proposes aimed candidates with the v7 generator's own functions, runs them in
MuJoCo while recording frames, and keeps the first rollout that satisfies the instruction.

    MUJOCO_GL=egl .venv/bin/python scripts/v7/render_gifs.py drawer        # the drawer two-step task
    MUJOCO_GL=egl .venv/bin/python scripts/v7/render_gifs.py families      # one success per scene family
Out: docs/final/gifs/*.gif (+ a JSON with what each shows)."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
from PIL import Image

OUT = Path("docs/final/gifs")
OUT.mkdir(parents=True, exist_ok=True)
SIZE = int(os.environ.get("SIZE", 360))
CONTROL_HZ, FPS = 20, 10
EVERY = CONTROL_HZ // FPS


def setup(scene_json):
    from gen_v6.generate import build_scene, get_env
    from gen_v6.goals import initial_state
    from gen_v7.generate import pick_decisions
    d = json.loads(Path(scene_json).read_text())
    env = get_env()
    spec = build_scene(env, d["spec"]["seed"], d["spec"]["scene_idx"], True)
    state0, S0 = env.get_state(), initial_state(env)
    goals, multi, decs, _, _ = pick_decisions(env, spec, S0, d["spec"]["seed"], d["spec"]["scene_idx"])
    goals_all = goals + [g for g in multi if g["type"] == "and"]
    gid = [g["goal_id"] for g in goals_all]
    for dc in decs:
        if dc["goal_id"] not in gid:
            goals_all.append({k: v for k, v in dc.items() if k not in ("kind2", "text", "source")}); gid.append(dc["goal_id"])
    return env, spec, state0, S0, decs, goals_all, gid


def rollout(env, spec, state, cand, goals_all, S0):
    """Run cand from state recording frames; (frames, end_state, labels) or None if the physics blew up."""
    from gen_v6.labels import label_sets
    from gen_v6.sampler import GRASP_ACTIONS, execute
    env.set_state(state)
    frames, n = [env.render(spec["camera"], SIZE)], [0]

    def vf():
        if n[0] % EVERY == 0:
            frames.append(env.render(spec["camera"], SIZE))
        n[0] += 1
    grasp = cand["action"] in GRASP_ACTIONS or (cand["action"] == "lid" and cand["params"]["mode"] == "open")
    names = (None, "grasped", "after_action", "final") if grasp else (None, "after_action", "final")
    log = execute(env, cand, frame_fn=lambda name: None, frame_names=names, video_fn=vf)
    if env.unstable() or not np.isfinite(log["obj_pos"]).all():
        return None
    frames.append(env.render(spec["camera"], SIZE))
    return frames, env.get_state(), label_sets(goals_all, log, spec, S0)["default"]


def col_of(goal, gid):
    from gen_v6.goals import goal_id
    k = goal.get("goal_id") or goal_id(goal)
    return gid.index(k) if k in gid else None


def save_gif(frames, path, hold=12):
    frames = list(frames) + [frames[-1]] * hold
    ims = [Image.fromarray(f).quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / FPS), loop=0, optimize=True)
    return len(frames)


def two_step(scene_json, dec_idx, name, tries1=12, tries2=14):
    from gen_v6.sampler import Scene
    from gen_v7.generate import aimed, first_part, second_part
    env, spec, state0, S0, decs, goals_all, gid = setup(scene_json)
    dec = decs[dec_idx]
    rng = np.random.default_rng(7)
    env.set_state(state0)
    fp = first_part(dec, Scene(env, spec))
    c_fp, c_goal = col_of(fp, gid), col_of(dec, gid)
    for c1 in aimed(env, spec, fp, rng, tries1, state0):
        r1 = rollout(env, spec, state0, c1, goals_all, S0)
        if r1 is None or (c_fp is not None and not r1[2][c_fp]):
            continue
        for c2 in aimed(env, spec, second_part(dec), rng, tries2, r1[1]):
            r2 = rollout(env, spec, r1[1], c2, goals_all, S0)
            if r2 is not None and r2[2][c_goal]:
                n = save_gif(r1[0] + [r1[0][-1]] * 6 + r2[0], OUT / f"{name}.gif")
                return {"gif": f"{name}.gif", "text": dec["text"], "steps": [c1["action"], c2["action"]], "frames": n}
    return None


def one_step(scene_json, name, tries=24):
    from gen_v7.generate import aimed
    env, spec, state0, S0, decs, goals_all, gid = setup(scene_json)
    rng = np.random.default_rng(11)
    for dec in decs:
        if dec.get("kind2") != "one":
            continue
        c_goal = col_of(dec, gid)
        for c in aimed(env, spec, dec, rng, tries, state0):
            r = rollout(env, spec, state0, c, goals_all, S0)
            if r is not None and r[2][c_goal]:
                n = save_gif(r[0], OUT / f"{name}.gif")
                return {"gif": f"{name}.gif", "text": dec["text"], "steps": [c["action"]], "frames": n}
    return None


BLOCKS = ("cube", "L", "T", "hex", "prism", "cylinder", "tube", "star", "arch")
TARGETS = {  # family: (goal filter, allowed actions)
    "blocks": (lambda g, o: g["type"] == "in_zone" and o.get("shape") in BLOCKS, ("push",)),
    "containers": (lambda g, o: g["type"] == "inside", ("place", "drop")),
    "stacking": (lambda g, o: g["type"] == "on_top", ("stack",)),
    "rolling": (lambda g, o: g["type"] == "in_zone" and o.get("shape") == "ball", ("push", "poke", "toss")),
    "chain": (lambda g, o: g["type"] == "lying" and o.get("shape") == "domino", ("push", "poke", "topple")),
}


def targeted(scene_json, fam, name, tries=60):
    """First success for a goal and action type typical of the family (see TARGETS)."""
    from gen_v7.generate import aimed
    keep, acts = TARGETS[fam]
    env, spec, state0, S0, decs, goals_all, gid = setup(scene_json)
    rng = np.random.default_rng(13)
    for k, g in enumerate(goals_all):
        a = g.get("a")
        if a is None or not isinstance(a, int) or a >= len(spec["objects"]) or not keep(g, spec["objects"][a]):
            continue
        cands = [c for c in aimed(env, spec, g, rng, tries, state0) if c["action"] in acts][:20]
        for c in cands:
            r = rollout(env, spec, state0, c, goals_all, S0)
            if r is not None and r[2][k]:
                n = save_gif(r[0], OUT / f"{name}.gif")
                text = f'{g["type"]}: object {g["a"]} ({spec["objects"][g["a"]].get("shape")})'
                return {"gif": f"{name}.gif", "goal": g["goal_id"], "text": text, "steps": [c["action"]], "frames": n}
    return None


if __name__ == "__main__":
    what = sys.argv[1]
    meta_p = OUT / "gifs.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    if what == "drawer":
        meta["drawer"] = two_step("data/v7/scenes/v7s11_00503.json", 2, "drawer")
    elif what == "lid":
        meta["lid"] = two_step("data/v7/scenes/v7s11_00017.json", next(i for i, d in enumerate(json.load(open("data/v7/scenes/v7s11_00017.json"))["decisions"]) if d["kind"] == "lid"), "fam2_tools")
    elif what == "families2":
        import glob
        scenes = sorted(glob.glob("data/v7/scenes/*.json"))
        for fam in TARGETS:
            if meta.get(f"fam2_{fam}"):
                continue
            n = 0
            for s in scenes:
                d = json.loads(Path(s).read_text())
                if d["family"] != fam or d["split"] != "train":
                    continue
                n += 1
                if n > 25:
                    break
                r = targeted(s, fam, f"fam2_{fam}")
                if r:
                    r["scene"] = d["scene_id"]; meta[f"fam2_{fam}"] = r
                    print(fam, r, flush=True)
                    break
            meta_p.write_text(json.dumps(meta, indent=1))
    elif what == "families":
        import glob
        scenes = sorted(glob.glob("data/v7/scenes/*.json"))
        for fam in ("blocks", "containers", "stacking", "rolling", "chain", "tools"):
            if meta.get(f"fam_{fam}"):
                continue
            for s in scenes:
                d = json.loads(Path(s).read_text())
                if d["family"] != fam or d["split"] != "train":
                    continue
                r = one_step(s, f"fam_{fam}")
                if r:
                    r["scene"] = d["scene_id"]; meta[f"fam_{fam}"] = r
                    print(fam, r, flush=True)
                    break
            meta_p.write_text(json.dumps(meta, indent=1))
    meta_p.write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
