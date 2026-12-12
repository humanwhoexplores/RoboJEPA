"""Open one v7 scene and print its decisions. Needs only numpy.
    python load_example.py [path/to/v7s11_00019]   (without the extension)
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
base = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "sample_scenes", "v7s11_00019")
meta = json.load(open(base + ".json"))
z = np.load(base + ".npz")
goal_ids = [str(g) for g in z["goal_ids"]]
print(meta["scene_id"], "| split:", meta["split"], "| family:", meta["family"], "| goals:", len(goal_ids))
for k, d in enumerate(meta["decisions"]):
    is_plan = z[f"d{k}_two"]                                        # (64,) True for a two-step plan
    works = z[f"d{k}_default"][:, goal_ids.index(d["goal_id"])] > 0  # (64,) does it satisfy this instruction?
    print(f"\ndecision {k} [{d['kind']}]: {d['text']}")
    print(f"  working: {works[~is_plan].sum()} of {(~is_plan).sum()} single actions, {works[is_plan].sum()} of {is_plan.sum()} plans")
    for c in np.flatnonzero(works)[:2]:
        action, first = d["candidates"][c]
        fi = z[f"d{k}_first"][c]
        print(f"  candidate {c}: {'plan (first step ' + str(fi) + '), then ' if fi >= 0 else ''}{action['action']}")
    # images: z["start"], z[f"d{k}_mid"][first step], z[f"d{k}_final"][candidate], all 256x256x3 uint8
