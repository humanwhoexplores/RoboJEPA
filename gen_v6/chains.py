"""Two-step chains on the v6 scenes, for the midterm's question on v6: does chaining a world model beat a
direct classifier when the plan has two actions?

For each v6 scene: K1 of its 64 stored first-step candidates, drawn goal-blind (a seeded random choice), are
re-run from the start state to their end states, and from each end state K2 goal-blind second-step candidates
are sampled and run. That gives K1 x K2 complete two-action plans per scene. Every plan is labelled as a whole
(judged from the scene's start state, like a single action) against all goals of the scene plus its two-part
goals (compound "A and B" and towers), which no single action reaches. The 64 single-step rollouts get labels
for the two-part goals too, recomputed from their stored logs, so a decision can rank single actions and
two-action plans together from the start frame.

    MUJOCO_GL=egl python -m gen_v6.chains --data data/v6 --out data/v6_chains --workers 6 --resume

Out, one file per scene:
    chains/<sid>.npz   step1 (K1,) indices into the scene's 64 candidates; final (K1,K2,256,256,3) uint8 final
                       frames of the plans; vec2 (K1,K2,12) second-step action vectors; goal_ids (G,) scene goals
                       then two-part goals; default/state/strict (K1,K2,G) plan labels; single_multi (64,M)
                       labels of the single-step rollouts for the M two-part goals; obj_final (K1,K2,n_obj,3);
                       cand2 (json) the second-step candidates; step1_err max |pos - stored pos| of the re-run
The mid frames are the stored final frames of the chosen first-step rollouts (data/v6/trajs/<sid>_cNN.npz).
"""
import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

K1, K2 = 8, 8
IMAGE_SIZE = 256


def run(env, spec, state, cand):
    """Restore state, run cand without video; (log, final frame, end state) or None if the physics blew up."""
    from gen_v6.sampler import GRASP_ACTIONS, execute
    env.set_state(state)
    frames = {}
    grasp = cand["action"] in GRASP_ACTIONS or (cand["action"] == "lid" and cand["params"]["mode"] == "open")
    names = (None, "grasped", "after_action", "final") if grasp else (None, "after_action", "final")
    log = execute(env, cand, frame_fn=lambda name: frames.__setitem__(name, env.render(spec["camera"], IMAGE_SIZE)),
                  frame_names=names, video_fn=lambda: None)
    if env.unstable() or not np.isfinite(log["obj_pos"]).all() or "final" not in frames:
        return None
    return log, frames["final"], env.get_state()


def run_scene(job):
    from gen_v6.generate import build_scene, get_env
    from gen_v6.goals import initial_state
    from gen_v6.labels import LABELS, label_sets
    from gen_v6.sampler import sample
    from gen_v6.validate import as_state, log_of

    data, out, sid = job
    data, out = Path(data), Path(out)
    t0 = time.time()
    d = json.loads((data / "scenes" / f"{sid}.json").read_text())
    spec0 = d["spec"]
    env = get_env()
    spec = build_scene(env, spec0["seed"], spec0["scene_idx"], True)
    assert spec["scene_id"] == sid and spec.get("retry") == spec0.get("retry"), sid
    state0 = env.get_state()
    S0 = initial_state(env)
    S0_stored = as_state(d["init_state"])
    goals = d["goals"]
    multi = [g for g in d["multi_step"] if g["type"] == "and"]
    goals_all = goals + [g for g in multi if g["goal_id"] not in {x["goal_id"] for x in goals}]
    lab = np.load(data / "scenes" / f"{sid}_labels.npz")
    n_single = len(lab["traj_ids"])

    # labels of the stored single-step rollouts for the two-part goals
    single_multi = np.zeros((n_single, len(goals_all) - len(goals)), np.int8)
    if single_multi.shape[1]:
        for k, tid in enumerate(lab["traj_ids"]):
            z = np.load(data / "trajs" / f"{tid}.npz")
            single_multi[k] = label_sets(goals_all[len(goals):], log_of(z), spec0, S0_stored)["default"]

    # First steps: up to K1/2 rollouts that reached one part of one of the scene's two-part goals (so those goals
    # can be finished at step 2; random chains almost never reach both parts), the rest drawn at random among
    # rollouts that moved something. No single decision's instruction is used. step1_kind: 1 part-reaching, 0 random.
    rng = np.random.default_rng([spec0["seed"], spec0["scene_idx"], 41])
    gix = {g: i for i, g in enumerate(lab["goal_ids"])}
    parts = [gix[p["goal_id"]] for g in multi for p in g["parts"] if p["goal_id"] in gix]
    hit = np.flatnonzero(lab["default"][:, parts].any(1)) if parts else np.array([], int)
    moved = np.array([np.linalg.norm(np.load(data / "trajs" / f"{t}.npz")["obj_pos"][-1, :, :2] - S0_stored["pos"][:, :2],
                                     axis=1).max() > 0.02 for t in lab["traj_ids"]])
    a = list(rng.permutation(hit)[:K1 // 2])
    rest = [k for k in rng.permutation(np.flatnonzero(moved)) if k not in a] + \
           [k for k in rng.permutation(n_single) if k not in a and not moved[k]]
    step1 = np.array(a + rest[:K1 - len(a)])
    step1_kind = np.array([1] * len(a) + [0] * (len(step1) - len(a)), np.int8)
    final = np.zeros((len(step1), K2, IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
    vec2 = np.zeros((len(step1), K2, 12), np.float32)
    labs = {n: np.zeros((len(step1), K2, len(goals_all)), np.int8) for n in LABELS}
    obj_final = np.zeros((len(step1), K2, len(spec["objects"]), 3), np.float32)
    valid = np.zeros((len(step1), K2), bool)
    cand2, step1_err = [], 0.0
    for i, k in enumerate(step1):
        tid = str(lab["traj_ids"][k])
        z = np.load(data / "trajs" / f"{tid}.npz")
        c1 = json.loads(str(z["meta"]))["candidate"]
        res = run(env, spec, state0, c1)
        if res is None:
            cand2.append([])
            continue
        log1, _, mid = res
        step1_err = max(step1_err, float(np.abs(log1["obj_pos"][-1] - z["obj_pos"][-1]).max()))
        env.set_state(mid)
        cands, _ = sample(env, spec, np.random.default_rng([spec0["seed"], spec0["scene_idx"], 42, i]),
                          n_total=K2 + 4, n_lines=2)
        row, j = [], 0
        for c in cands:
            if j == K2:
                break
            r = run(env, spec, mid, c)
            if r is None:
                continue
            log2, img, _ = r
            L = label_sets(goals_all, log2, spec, S0)  # the plan as a whole, judged from the scene's start
            for n in LABELS:
                labs[n][i, j] = L[n]
            final[i, j], vec2[i, j], valid[i, j] = img, c["vec"], True
            obj_final[i, j] = log2["obj_pos"][-1]
            row.append(c)
            j += 1
        cand2.append(row)
    np.savez_compressed(out / "chains" / f"{sid}.npz", step1=step1, step1_kind=step1_kind, final=final, vec2=vec2, valid=valid,
                        goal_ids=np.array([g["goal_id"] for g in goals_all]), n_scene_goals=len(goals),
                        single_multi=single_multi, obj_final=obj_final, step1_err=step1_err,
                        cand2=json.dumps(cand2, default=float), **labs)
    return sid, time.time() - t0, step1_err, int(valid.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v6")
    ap.add_argument("--out", default="data/v6_chains")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    (Path(a.out) / "chains").mkdir(parents=True, exist_ok=True)
    sids = sorted(p.stem for p in (Path(a.data) / "scenes").glob("*.json") if not p.name.endswith(".rows.json"))
    # evaluation splits first, so a partial run already gives val/test numbers; train after
    order = {s: 0 if json.loads((Path(a.data) / "scenes" / f"{s}.json").read_text())["spec"]["v6_split"] != "train" else 1
             for s in sids}
    sids = sorted(sids, key=lambda s: (order[s], s))[:a.limit]
    if a.resume:
        sids = [s for s in sids if not (Path(a.out) / "chains" / f"{s}.npz").exists()]
    print(f"{len(sids)} scenes, {K1} x {K2} plans each", flush=True)
    t0 = time.time()
    with get_context("spawn").Pool(a.workers, maxtasksperchild=20) as pool:
        for n, (sid, sec, err, nv) in enumerate(pool.imap_unordered(run_scene, [(a.data, a.out, s) for s in sids]), 1):
            print(f"scene {n}/{len(sids)} {sid} {sec:.0f}s plans {nv} step1_err {err:.1e}  total {time.time() - t0:.0f}s",
                  flush=True)
    print("CHAINS_DONE", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "egl")
    main()
