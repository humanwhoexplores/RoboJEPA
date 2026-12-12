"""One animated GIF of all 64 candidates of one decision (the drawer task), simulated side by side.

Top half: 32 single actions (16 aimed + random). Bottom half: 32 two-step plans, one row per first step and 8 second
steps after it, built like gen_v7.generate.run_scene. Each tile plays its rollout; when it ends, a success gets a green
frame and a failure is dimmed.
    PYTHONPATH=. MUJOCO_GL=egl .venv/bin/python scripts/v7/render_grid.py
Out: docs/final/gifs/grid64.gif and grid64.json"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
os.environ.setdefault("SIZE", "112")
import render_gifs as R  # noqa: E402

R.EVERY = 4  # 5 fps
TILE, GAP, MID = int(os.environ["SIZE"]), 6, 30
OUT = R.OUT
YELLOW, BLUE, GREEN, RED = (232, 168, 44), (42, 120, 214), (26, 138, 90), (200, 60, 50)
from PIL import ImageFont
FONT = ImageFont.load_default(size=20)


def main(scene="data/v7/scenes/v7s11_00503.json", dec_idx=2):
    from gen_v6.sampler import Scene, sample
    from gen_v7.generate import aimed, first_part, second_part
    env, spec, state0, S0, decs, goals_all, gid = R.setup(scene)
    dec = decs[dec_idx]
    cg = R.col_of(dec, gid)
    rng = np.random.default_rng(3)
    roll = lambda st, c: R.rollout(env, spec, st, c, goals_all, S0)
    shared, _ = sample(env, spec, np.random.default_rng(5), n_total=40, n_lines=2)
    shared_r = [r for r in (roll(state0, c) for c in shared) if r is not None]
    # singles: aimed at what one action can try (the drawer goal itself), then random
    singles = [r for r in (roll(state0, c) for c in aimed(env, spec, second_part(dec), rng, 16, state0)) if r is not None]
    singles = (singles + shared_r)[:32]
    # first steps: aimed at opening the drawer, keep up to 3 that open it + 1 failed or random
    env.set_state(state0)
    fp = first_part(dec, Scene(env, spec))
    cf = R.col_of(fp, gid)
    good, bad = [], []
    for c in aimed(env, spec, fp, rng, 10, state0):
        r = roll(state0, c)
        if r is None:
            continue
        (good if cf is not None and r[2][cf] and len(good) < 3 else bad).append(r)
        if len(good) == 3 and bad:
            break
    firsts = (good + bad[:1] + shared_r[32:])[:4]
    plans = []
    for f in firsts:
        sec = aimed(env, spec, second_part(dec), rng, 6, f[1])
        env.set_state(f[1])
        rnd, _ = sample(env, spec, rng, n_total=6, n_lines=0)
        row = []
        for c in sec + rnd:
            if len(row) == 8:
                break
            r = roll(f[1], c)
            if r is not None:
                row.append((f[0] + r[0], r[2], len(f[0])))
        plans += row
    tiles = [(r[0], bool(r[2][cg]), len(r[0])) for r in singles] + [(fr, bool(l[cg]), k) for fr, l, k in plans]
    assert len(tiles) == 64, len(tiles)
    order = np.random.default_rng(int(os.environ.get("SHUFFLE", 42))).permutation(64)  # mix singles and plans
    tiles = [tiles[i] for i in order]
    T = max(len(fr) for fr, _, _ in tiles) + 12
    W = 8 * TILE + 7 * GAP
    H = 8 * TILE + 7 * GAP
    frames = []
    for t in range(T):
        canvas = Image.new("RGB", (W, H), (245, 246, 248))
        dr = ImageDraw.Draw(canvas)
        for k, (fr, ok, split) in enumerate(tiles):
            r, c = divmod(k, 8)
            x = c * (TILE + GAP)
            y = r * (TILE + GAP)
            done = t >= len(fr)
            im = Image.fromarray(fr[min(t, len(fr) - 1)])
            if done and not ok:
                im = Image.blend(im, Image.new("RGB", im.size, (245, 246, 248)), 0.55)
            canvas.paste(im, (x, y))
            if done:
                col = GREEN if ok else RED
            else:
                col = YELLOW if t < split else BLUE
            dr.rectangle([x, y, x + TILE - 1, y + TILE - 1], outline=col, width=5)
            if not done:
                dr.ellipse([x + 5, y + 5, x + 31, y + 31], fill=col)
                dr.text((x + 18, y + 18), "1" if t < split else "2", fill=(20, 27, 43), font=FONT, anchor="mm")
        frames.append(canvas)
    pal = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    pal[0].save(OUT / "grid64.gif", save_all=True, append_images=pal[1:], duration=200, loop=0, optimize=True)
    meta = {"text": dec["text"], "ok_positions": [k for k, (_, ok, _) in enumerate(tiles) if ok], "n_ok": sum(ok for _, ok, _ in tiles),
            "frames": T, "size": [W, H], "first_steps": [f"opened={bool(cf is not None and f[2][cf])}" for f in firsts]}
    (OUT / "grid64.json").write_text(json.dumps(meta, indent=1))
    print(meta)


if __name__ == "__main__":
    main()
