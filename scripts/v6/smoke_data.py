"""Smoke subset of a v6 run in progress: symlink finished scenes into <out> and write manifest.csv from rows.json."""
import csv, json, os, sys
src, out = sys.argv[1], sys.argv[2]
for d in ("scenes", "trajs"):
    os.makedirs(f"{out}/{d}", exist_ok=True)
done = sorted(f[:-10] for f in os.listdir(f"{src}/scenes") if f.endswith(".rows.json"))
rows = []
for sid in done:
    r = json.load(open(f"{src}/scenes/{sid}.rows.json"))[0]
    rows += r
    for f in (f"{sid}.json", f"{sid}_initial.npz", f"{sid}_labels.npz"):
        if not os.path.exists(f"{out}/scenes/{f}"):
            os.symlink(os.path.abspath(f"{src}/scenes/{f}"), f"{out}/scenes/{f}")
    for c in range(64):
        f = f"{sid}_c{c:02d}.npz"
        if not os.path.exists(f"{out}/trajs/{f}"):
            os.symlink(os.path.abspath(f"{src}/trajs/{f}"), f"{out}/trajs/{f}")
with open(f"{out}/manifest.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(len(done), "scenes,", len(rows), "rollouts,", sum(int(r["touched"]) for r in rows), "touched")
