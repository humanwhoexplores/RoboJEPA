"""v7: balanced candidate pools with single actions and two-step plans, on the v6 scenes.

v6 drew 64 candidates per scene blind to every goal, so for a given instruction only ~2% of them worked and no
candidate had two steps. v7 gives every decision (scene + instruction) its own pool of 64:

    32 single actions     aimed at the goal (24 for one-step goals, 16 for two-step goals, where they cannot
                          succeed) and random (shared by the scene's decisions)
    32 two-step plans     4 first steps x 8 second steps from each first step's end state. One-step goals: 2 aimed +
                          2 random first steps, 4 aimed + 4 random second steps. Two-step goals: up to 10 aimed tries
                          at the first part (open the lid, take the blocker off, the first placement), keeping up to 3
                          that reached it plus one failed try or random action; 6 aimed + 2 random second steps

Aimed candidates act on the goal's object with an action type that fits the goal and aim at its target (zone,
relation point, the top of another object, a container, a drawer or lid), with noise on the target, distance
and angle so that a good share of them still fail; random ones come from gen_v6.sampler as in v6.

Decisions per scene: 2 one-step goals (gen_v6.decisions.single_goals) and 2 two-step goals that no single action
can reach, preferring, when the scene has them:
    lid / drawer  put an object into the lidded box or the drawer while it is closed (open it first)
    clear         put A on B while something already sits on B (take it off first)
    tower         B on C, then A on B
    compound      "A, then B" for two one-step goals on different objects
Every rollout (single or plan) is labelled against all goals of the scene and the scene's two-step goals, judged
from the start state, so the same outcome is a positive for one instruction and a negative for others.

    MUJOCO_GL=egl python -m gen_v7.generate --n-scenes 12 --out data/v7_pilot --workers 6
    MUJOCO_GL=egl python -m gen_v7.generate --n-scenes 600 --out data/v7 --workers 6 --resume

Out: data/v7/scenes/<sid>.npz (start frame, per decision: 64 final frames, 4 mid frames, action vectors,
labels) and <sid>.json (spec, goals, decisions, candidates); manifest.csv with one row per decision.
"""
import argparse
import csv
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

N_SINGLE, N_FIRST, N_SECOND = 32, 4, 8  # per decision: single actions, first steps, second steps per first step
N_AIM1_ONE, N_AIM1 = 24, 16  # aimed single actions for one-step / two-step goals (the rest are random)
N_FIRST_AIM = 2  # one-step goals: aimed first steps (the rest random)
N_FIRST_TRIES, N_FIRST_GOOD = 10, 3  # two-step goals: aimed first-step tries, kept if they reach the first part
N_AIM2_ONE, N_AIM2_TWO = 4, 6  # aimed second steps per first step (the rest random)
N_SHARED = 32  # random single actions per scene, shared by its decisions
NOISE = 0.03  # m, target noise of aimed placements
SKIP_TYPES = ("moved_untouched", "hidden")  # no aimed proposal for these
AIM_ACTIONS = {
    "in_zone": ("place", "drop", "push", "toss"),
    "left_of": ("place", "push", "drop"), "right_of": ("place", "push", "drop"),
    "in_front_of": ("place", "push", "drop"), "behind": ("place", "push", "drop"),
    "next_to": ("place", "push", "drop"), "between": ("place", "push", "drop"),
    "touching": ("push", "place"),
    "on_top": ("stack", "place", "drop"),
    "inside": ("place", "drop", "toss"), "count_in": ("place", "drop", "toss"),
    "off_of": ("unstack", "push"),
    "lying": ("topple", "push"), "upright": ("stand_up",), "rotated": ("twist",),
    "off_table": ("push", "toss"),
    "drawer_open": ("drawer",), "drawer_closed": ("drawer",), "lid_open": ("lid",), "lid_closed": ("lid",),
}


# ----------------------------------------------------------------------------------------------- aimed proposals
def _point(goal, spec, S):
    """Where object a should end up, for the current state."""
    from gen_v6.goals import target_point
    return target_point(goal, spec, {"pos": S.pos, "quat": S.quat})


def _check(env, S, c, i):
    from gen_v6.sampler import SLIDES, feasible, fit_slide, grasp_clear, hand_hits
    if c is None:
        return None
    a = c["action"]
    if a in SLIDES:
        c = fit_slide(S, c)
    elif a == "toss":
        g = c["params"]["grasp"]
        c = None if hand_hits(S, g[:2] + [g[3]], g[2], c["params"]["open_width"], objects=True, skip_fingers=(i,)) else c
    elif a not in ("drawer", "lid"):
        c = c if grasp_clear(S, c) else None
    return c if c is not None and feasible(env, c) else None


def aim_one(env, spec, S, goal, rng):
    """One candidate aimed at a single (non-"and") goal in the current state, or None."""
    from gen_v6 import sampler as sm
    t = goal["type"]
    if t not in AIM_ACTIONS:
        return None
    act = str(rng.choice(AIM_ACTIONS[t]))
    a = goal.get("a")
    if t == "count_in":  # any object not yet in the container
        from gen_v6.goals import inside_fx
        ins = inside_fx(spec, goal["f"], S.pos[None], None)[0]
        free = [i for i in range(S.n) if not ins[i] and S.kind(i) != "hammer"]
        if not free:
            return None
        a = int(rng.choice(free))
    if act in ("drawer", "lid"):
        want = "open" if t.endswith("open") else "close"
        for _ in range(6):
            c = (sm.drawer_cand if act == "drawer" else sm.lid_cand)(S, goal["f"], rng)
            if c is not None and c["params"].get("mode") == want:
                return _check(env, S, c, -1)
        return None
    if act == "topple":
        return _check(env, S, sm.topple_cand(S, a, rng), a)
    if act == "stand_up":
        return _check(env, S, sm.stand_up_cand(S, a, rng), a)
    if act == "twist":
        return _check(env, S, sm.twist_cand(S, a, rng), a)
    if act in ("place", "drop", "stack", "unstack"):
        if S.has_on_top(a) or S.kind(a) == "prism":
            return None
        g = sm._grasp(S, a, rng)
        if g is None:
            return None
        if act == "unstack":
            if S.stacked_on(a) is None:
                return None
            tgt = sm.place_target(S, a, rng, "free")
        elif t == "on_top":
            b = goal["b"]
            tgt = (S.pos[b, :2] + rng.normal(0, NOISE / 3, 2), S.top(b), "object", b)
        elif t in ("inside", "count_in"):
            ft = sm.fixture_target(S, goal["f"], rng)
            tgt = None if ft is None else (ft[0], ft[1], "fixture", goal["f"])
        else:
            p = _point(goal, spec, S)
            tgt = None if p is None else (np.asarray(p, float) + rng.normal(0, NOISE, 2), 0.0, "table", -1)
        if tgt is None:
            return None
        drop = rng.uniform(0.05, 0.2) if act == "drop" else 0.0
        return _check(env, S, sm.grasp_cand(act, S, a, rng, g, tgt, drop=drop), a)
    if act == "toss":
        c = sm.toss_cand(S, a, rng)
        if c is None:
            return None
        if t in ("inside", "count_in"):
            aim = np.asarray(spec["fixtures"][goal["f"]]["xy"], float)
        else:
            p = _point(goal, spec, S)
            if p is None:
                return None
            aim = np.asarray(p, float)
        aim = aim + rng.normal(0, NOISE, 2)
        gx, gy = c["params"]["grasp"][:2]
        d = aim - np.array([gx, gy])
        th = float(np.arctan2(d[1], d[0]))
        c["params"]["theta"] = th
        c["sampler"]["aim"] = aim.tolist()
        e = np.array([gx, gy]) + 0.6 * c["params"]["stroke"] * np.array([np.cos(th), np.sin(th)])
        c["vec"][4], c["vec"][5] = float(e[0]), float(e[1])
        return _check(env, S, c, a)
    if act == "push":
        if t == "off_of":
            p = S.pos[a, :2] + 0.12 * np.array([np.cos(q := rng.uniform(-np.pi, np.pi)), np.sin(q)])
        elif t == "lying":
            p = S.pos[a, :2] + 0.1 * np.array([np.cos(q := rng.uniform(-np.pi, np.pi)), np.sin(q)])
        else:
            p = _point(goal, spec, S)
        if p is None:
            return None
        d = np.asarray(p, float)[:2] - S.pos[a, :2]
        if np.linalg.norm(d) < 0.02:
            return None
        theta = float(np.arctan2(d[1], d[0]) + rng.normal(0, 0.2))
        dist = float(np.clip(np.linalg.norm(d) * rng.uniform(0.7, 1.3), 0.03, 0.3))
        r = S.r[a]
        off = rng.uniform(-0.3, 0.3) * r
        start = sm._slide_start(S, a, theta, off, r + sm.FINGER_HALF + sm.STANDOFF)
        if not S.clear(start, sm.FINGER_HALF + 0.006):
            return None
        c = sm.slide_cand("push", *start, theta, sm.STANDOFF + dist, a, {"dist": dist, "offset": float(off), "aimed": True})
        return _check(env, S, c, a)
    return None


def first_part(goal, S):
    """The sub-goal a two-step goal's aimed first step works on, or None (then aim at the goal itself)."""
    k = goal.get("kind2")
    if k in ("compound", "tower"):
        return goal["parts"][0]
    if k in ("lid", "drawer"):
        return {"type": "lid_open" if k == "lid" else "drawer_open", "f": goal["f"]}
    if k == "clear":
        occ = [i for i in range(S.n) if S.pair[i, goal["b"]] and S.pos[i, 2] > S.pos[goal["b"], 2] + 0.01]
        return {"type": "off_of", "a": occ[0], "b": goal["b"]} if occ else None
    return None


def second_part(goal):
    if goal.get("kind2") in ("compound", "tower"):
        return goal["parts"][1]
    return {k: v for k, v in goal.items() if k not in ("kind2", "source")}


def aimed(env, spec, goal, rng, n, state):
    """n aimed candidates for goal from state (fewer if the goal's object cannot be acted on)."""
    from gen_v6.sampler import Scene
    env.set_state(state)
    S = Scene(env, spec)
    out = []
    for _ in range(n * 8):
        if len(out) == n:
            break
        c = aim_one(env, spec, S, goal, rng)
        if c is not None:
            c["sampler"]["aimed"] = True
            out.append(c)
    return out


# ----------------------------------------------------------------------------------------------- decisions
def two_step_goals(goals, spec, S0, texts, rng, multi):
    """Goals that need two steps: closed container (lid / drawer), occupied top (clear), tower, compound."""
    from gen_v6.goals import LID_SHUT, DRAWER_SHUT
    out = []
    fx = spec["fixtures"]
    for g in goals:
        if not (g.get("in_view") and texts.get(g["goal_id"])):
            continue
        if g["type"] == "inside" and fx[g["f"]]["kind"] in ("lidbox", "cabinet"):
            q = float(np.nan_to_num(S0["fxs"][g["f"]]))
            shut = q <= (LID_SHUT if fx[g["f"]]["kind"] == "lidbox" else DRAWER_SHUT)
            if shut:
                out.append(dict(g, kind2="lid" if fx[g["f"]]["kind"] == "lidbox" else "drawer"))
        if g["type"] == "on_top":
            b = g["b"]
            occ = [i for i in range(len(spec["objects"])) if i != g["a"] and S0["pair"][i, b]
                   and S0["pos"][i, 2] > S0["pos"][b, 2] + 0.01]
            if occ:
                out.append(dict(g, kind2="clear"))
    pref = {"lid": 0, "drawer": 0, "clear": 1}
    out = [out[k] for k in rng.permutation(len(out))]
    out.sort(key=lambda g: pref[g["kind2"]])
    pick = []
    seen = set()
    for g in out:  # at most one of each kind
        if g["kind2"] not in seen:
            pick.append(g)
            seen.add(g["kind2"])
    for g in multi:
        if g["type"] == "and" and texts.get(g["goal_id"]):
            pick.append(dict(g, kind2=g["source"]))
    towers = [g for g in pick if g["kind2"] == "tower"]
    rest = [g for g in pick if g["kind2"] not in ("tower",)]
    ordered = rest[:1] + towers + rest[1:]  # a precondition goal first if any, then a tower, then the rest
    return ordered


def pick_decisions(env, spec, S0, seed, idx):
    from gen_v6 import decisions as D
    from gen_v6.goals import enumerate_goals
    goals = enumerate_goals(spec, S0, True)
    evals, multi, texts, templates = D.pick(goals, spec, S0, seed, idx)
    rng = np.random.default_rng([seed, idx, 71])
    two = two_step_goals(goals, spec, S0, texts, rng, multi)[:2]
    ones_pool = [g for g in evals if g["source"] == "single" and g["type"] not in SKIP_TYPES
                 and g["type"] in AIM_ACTIONS]
    ones = [dict(g, kind2="one") for g in ones_pool[: 4 - len(two)]]
    decs = ones + two
    for g in decs:
        g["text"] = texts.get(g["goal_id"])
    return goals, multi, decs, texts, templates


# ----------------------------------------------------------------------------------------------- one scene
def run_scene(job):
    from gen_v6.chains import run
    from gen_v6.generate import build_scene, get_env
    from gen_v6.goals import initial_state
    from gen_v6.labels import LABELS, label_sets
    from gen_v6.sampler import sample

    seed, idx, out = job
    out = Path(out)
    t0 = time.time()
    env = get_env()
    spec = build_scene(env, seed, idx, True)
    sid = spec["scene_id"].replace("v6s", "v7s")
    state0 = env.get_state()
    S0 = initial_state(env)
    start_img = env.render(spec["camera"], 256)
    goals, multi, decs, texts, templates = pick_decisions(env, spec, S0, seed, idx)
    goals_all = goals + [g for g in multi if g["type"] == "and"]
    gid_all = [g["goal_id"] for g in goals_all]
    for d in decs:
        if d["goal_id"] not in gid_all:
            goals_all.append({k: v for k, v in d.items() if k not in ("kind2", "text", "source")})
            gid_all.append(d["goal_id"])
    rng = np.random.default_rng([seed, idx, 72])
    n_unstable = 0

    def roll(state, c):
        nonlocal n_unstable
        r = run(env, spec, state, c)
        if r is None:
            n_unstable += 1
            return None
        log, img, end = r
        lab = label_sets(goals_all, log, spec, S0)  # judged from the scene's start, like a single action
        return {"img": img, "end": end, "lab": lab, "c": c}

    shared, _ = sample(env, spec, np.random.default_rng([seed, idx, 73]), n_total=N_SHARED + 4, n_lines=2)
    shared_res = [r for r in (roll(state0, c) for c in shared) if r is not None][:N_SHARED]

    D = []
    from gen_v6.goals import goal_id as _gid
    from gen_v6.sampler import Scene
    for di, dec in enumerate(decs):
        drng = np.random.default_rng([seed, idx, 74, di])
        one = dec["kind2"] == "one"
        n_aim1 = N_AIM1_ONE if one else N_AIM1
        # single actions: aimed at the goal (two-step goals: at what a single action can try, so they fail)
        target1 = dec if one else (dec["parts"][0] if dec["kind2"] in ("compound", "tower") else second_part(dec))
        singles = [r for r in (roll(state0, c) for c in aimed(env, spec, target1, drng, n_aim1, state0)) if r is not None]
        rand = [shared_res[k] for k in drng.permutation(len(shared_res))[:N_SINGLE - len(singles)]]
        singles = (singles + rand)[:N_SINGLE]
        # first steps. One-step goals: 2 aimed at the goal + 2 random. Two-step goals: up to 10 aimed tries at the
        # first part; keep up to 3 that reached it, then one failed try or random action, so first steps vary.
        env.set_state(state0)
        fp = dec if one else first_part(dec, Scene(env, spec))
        firsts, failed = [], []
        if fp is not None:
            if one:
                for c in aimed(env, spec, fp, drng, N_FIRST_AIM * 3, state0):
                    r = roll(state0, c)
                    if r is not None:
                        firsts.append(r)
                    if len(firsts) == N_FIRST_AIM:
                        break
            else:
                fid = fp.get("goal_id") or _gid(fp)
                col = gid_all.index(fid) if fid in gid_all else None
                for c in aimed(env, spec, fp, drng, N_FIRST_TRIES, state0):
                    r = roll(state0, c)
                    if r is None:
                        continue
                    ok = col is not None and r["lab"]["default"][col]
                    (firsts if ok and len(firsts) < N_FIRST_GOOD else failed).append(r)
                    if len(firsts) == N_FIRST_GOOD and failed:
                        break
                firsts += failed[:1]
        for k in drng.permutation(len(shared_res)):  # random first steps: from the scene's shared random actions
            if len(firsts) == N_FIRST:
                break
            firsts.append(shared_res[k])
        plans = []
        rest = dec if one else second_part(dec)
        n_aim2 = N_AIM2_ONE if one else N_AIM2_TWO
        for fi, f in enumerate(firsts):
            sec = aimed(env, spec, rest, drng, n_aim2, f["end"])
            env.set_state(f["end"])
            rnd, _ = sample(env, spec, np.random.default_rng([seed, idx, 75, di, fi]), n_total=N_SECOND - len(sec) + 2, n_lines=0)
            got = 0
            for c in sec + rnd:
                if got == N_SECOND:
                    break
                r = roll(f["end"], c)
                if r is not None:
                    plans.append((fi, r))
                    got += 1
        D.append({"dec": dec, "singles": singles, "firsts": firsts, "plans": plans})

    # ---- save
    G = len(gid_all)
    arrays = {"start": start_img, "goal_ids": np.array(gid_all)}
    meta = {"scene_id": sid, "v6_scene_id": spec["scene_id"], "split": spec["v6_split"], "family": spec["family"],
            "camera": spec["camera"], "spec": spec, "init_state": {k: np.asarray(v).tolist() for k, v in S0.items()},
            "goals": goals_all, "texts": texts, "templates": templates, "decisions": [], "n_unstable": n_unstable}
    rows = []
    for di, d in enumerate(D):
        cands = [(r, None) for r in d["singles"]] + [(r, fi) for fi, r in d["plans"]]
        n = len(cands)
        final = np.zeros((n, 256, 256, 3), np.uint8)
        a1, a2 = np.zeros((n, 12), np.float32), np.zeros((n, 12), np.float32)
        two = np.zeros(n, bool)
        first = np.full(n, -1)
        aim1, aim2 = np.zeros(n, bool), np.zeros(n, bool)
        labs = {k: np.zeros((n, G), np.int8) for k in LABELS}
        for k, (r, fi) in enumerate(cands):
            final[k] = r["img"]
            for name in LABELS:
                labs[name][k] = r["lab"][name]
            if fi is None:
                a1[k], aim1[k] = r["c"]["vec"], bool(r["c"]["sampler"].get("aimed"))
            else:
                f = d["firsts"][fi]
                a1[k], aim1[k] = f["c"]["vec"], bool(f["c"]["sampler"].get("aimed"))
                a2[k], aim2[k], two[k], first[k] = r["c"]["vec"], bool(r["c"]["sampler"].get("aimed")), True, fi
        mid = np.stack([f["img"] for f in d["firsts"]]) if d["firsts"] else np.zeros((0, 256, 256, 3), np.uint8)
        p = f"d{di}_"
        arrays.update({p + "final": final, p + "mid": mid, p + "a1": a1, p + "a2": a2, p + "two": two, p + "first": first,
                       p + "aim1": aim1, p + "aim2": aim2, **{p + k: v for k, v in labs.items()}})
        dec = d["dec"]
        gi = gid_all.index(dec["goal_id"])
        y = labs["default"][:, gi]
        meta["decisions"].append({"goal_id": dec["goal_id"], "kind": dec["kind2"], "type": dec["type"],
                                  "text": dec.get("text"), "candidates": [(r["c"], fi) for r, fi in cands]})
        rows.append({"scene_id": sid, "split": spec["v6_split"], "family": spec["family"], "decision": di,
                     "goal_id": dec["goal_id"], "kind": dec["kind2"], "type": dec["type"], "text": dec.get("text"),
                     "n_single": int((~two).sum()), "n_plan": int(two.sum()),
                     "pos_single": int(y[~two].sum()), "pos_plan": int(y[two].sum()),
                     "pos_single_aimed": int(y[~two & aim1].sum()), "pos_single_random": int(y[~two & ~aim1].sum()),
                     "pos_plan_aimed2": int(y[two & aim2].sum()), "pos_plan_random2": int(y[two & ~aim2].sum())})
    np.savez_compressed(out / "scenes" / f"{sid}.npz", **arrays)
    (out / "scenes" / f"{sid}.json").write_text(json.dumps(meta, default=_json))
    return rows, time.time() - t0


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-scenes", type=int, default=600)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="data/v7")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--any-mujoco", action="store_true")
    ap.add_argument("--splits", default=None, help="comma-separated v6 splits to generate (default: all)")
    a = ap.parse_args()
    import mujoco
    if mujoco.__version__ != "3.3.0" and not a.any_mujoco:
        raise SystemExit(f"tested with MuJoCo 3.3.0, found {mujoco.__version__} (3.3.7 breaks the arm)")
    out = Path(a.out)
    (out / "scenes").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({
        "generator": "gen_v7", "seed": a.seed, "scenes": [a.first, a.first + a.n_scenes], "v6_scenes": True,
        "splits": a.splits,
        "n_single": N_SINGLE, "n_first": N_FIRST, "n_second": N_SECOND, "n_aim1_one": N_AIM1_ONE, "n_aim1_two": N_AIM1,
        "n_first_aim_one": N_FIRST_AIM, "n_first_tries_two": N_FIRST_TRIES, "n_first_good_two": N_FIRST_GOOD,
        "n_aim2_one": N_AIM2_ONE, "n_aim2_two": N_AIM2_TWO, "noise": NOISE, "mujoco": mujoco.__version__}, indent=1))
    idxs = list(range(a.first, a.first + a.n_scenes))
    if a.splits:  # v6 split of each scene, from the v6 manifest
        keep = set(a.splits.split(","))
        with open("data/v6/manifest.csv") as f:
            split_of = {r["scene_id"]: r["split"] for r in csv.DictReader(f)}
        idxs = [i for i in idxs if split_of.get(f"v6s{a.seed}_{i:05d}") in keep]
    if a.resume:
        idxs = [i for i in idxs if not (out / "scenes" / f"v7s{a.seed}_{i:05d}.json").exists()]
    print(f"{len(idxs)} scenes", flush=True)
    t0, all_rows = time.time(), []
    with get_context("spawn").Pool(a.workers, maxtasksperchild=10) as pool:
        for n, (rows, sec) in enumerate(pool.imap_unordered(run_scene, [(a.seed, i, a.out) for i in idxs]), 1):
            all_rows += rows
            print(f"scene {n}/{len(idxs)} {rows[0]['scene_id'] if rows else '?'} {sec:.0f}s decisions {len(rows)} "
                  f"pos single/plan {sum(r['pos_single'] for r in rows)}/{sum(r['pos_plan'] for r in rows)}  "
                  f"total {time.time() - t0:.0f}s", flush=True)
    # manifest over everything on disk (a resumed run adds to it)
    rows = []
    for p in sorted((out / "scenes").glob("*.json")):
        m = json.loads(p.read_text())
        z = np.load(p.with_suffix(".npz"))
        gid = list(z["goal_ids"])
        for di, d in enumerate(m["decisions"]):
            y = z[f"d{di}_default"][:, gid.index(d["goal_id"])]
            two = z[f"d{di}_two"]
            rows.append({"scene_id": m["scene_id"], "split": m["split"], "family": m["family"], "decision": di,
                         "goal_id": d["goal_id"], "kind": d["kind"], "type": d["type"], "text": d["text"],
                         "n_single": int((~two).sum()), "n_plan": int(two.sum()),
                         "pos_single": int(y[~two].sum()), "pos_plan": int(y[two].sum())})
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("V7_DONE", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "egl")
    main()
