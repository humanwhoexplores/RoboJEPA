# v7 dataset: handover guide

For whoever presents the dataset. Sections 1–3 are enough to present. The rest is reference.

## 1. The dataset in one minute

A simulated Franka Panda arm gets a start image, an instruction and **64 candidate actions: 32 single actions and 32 two-step plans**. Every candidate has already been simulated, so we know which ones work. A model has to pick one that does.

| | |
|---|---|
| Scenes | **958** (706 train, 42 validation, 210 test) |
| Decisions (scene + instruction) | **3,832**, four per scene; 44% need two steps |
| Candidates simulated and labelled | **245,248** |
| Action types | **14** |
| Goal types | **22**, plus compound "A, then B" instructions |
| Test sets | 1 in-distribution + **6 that each change one thing** |

**Why v7 exists:** at the midterm, our world model (the JEPA) won mostly on two-step plans. v5 and v6 only compared single actions, so they couldn't test that. v7 puts single actions and two-step plans in the same pool.

## 2. Suggested slides (about 5 minutes)

Figures are in `figs/`.

1. **The task.** Show one row of `5_two_step_examples.png`. *"The robot gets an image, an instruction and 64 possible actions. Which one works?"*
2. **The scenes.** Show `4_scene_families.png`. *"Six kinds of scene, 14 action types. Mass and friction are hidden from the models."*
3. **The 64 candidates.** Show `1_candidate_pool.png`. *"Half single actions, half two-step plans. Some are aimed at the goal, and some are random."*
4. **Testing generalization.** Show the split table from section 5. *"Each test set changes exactly one thing."*
5. **A problem we found and fixed.** Show `3_training_mix.png`. *"Two-step instructions were only 0.9% of the positive training examples. We created 9,940 more from rollouts we already had."*
6. **What we'd improve.** Section 7. Then hand over to the method: *"Next: how the models use this data."*

**Who covers what:** you cover how the data is made, the splits, the balancing and the limitations. The method talk covers the models, the results and which model uses the image.

## 3. Likely questions

**Why not use an existing robot dataset?** They record one action per situation. We need many alternatives from the same start, each with a known outcome, to ask which is best.

**How are labels made?** Not by hand. The simulator knows every object's position and contacts, so a rule checks each instruction. Example: "A on top of B" needs A to touch B, sit above it and not touch the table.

**Is it fair to both models?** Both rank the same candidates and learn from the same labels and sampling. One caveat: an instruction's plans were mostly built for that instruction, so a model can guess fairly well without the image. We added a harder test for this (section 6).

**Why do only 20% of two-step plans work?** Both steps must succeed, and we include failures on purpose (random actions, 3 cm of target noise). In decisions with at least one working candidate, 39% of plans work. We wanted about 50%, but fixing it needs new data.

**Why are some decisions unsolvable?** We choose instructions before simulating, so sometimes no candidate works: 20% of one-step and 48% of two-step decisions. They're excluded from test scores.

**Is there leakage between train and test?** No scene appears in more than one split. Some instruction wordings repeat, except in `test_lang`, which shares none with training.

**Does the order in "first A, then B" matter?** Not to the label. It checks the final state only.

**Are the models told mass and friction?** No.

## 4. How a decision is built

1. **Build a scene.** v7 reuses v6's scenes: blocks, balls, dominoes and household objects (can, bottle, milk, cereal, bread, lemon, hammer), coloured zones, and fixtures such as trays, a ramp, a drawer cabinet or a lidded box.
2. **Pick four instructions**, usually two one-step and two two-step.
3. **Build 64 candidates** (table below).
4. **Simulate each one** in MuJoCo and save the image after each step.
5. **Label each one** against every goal in its scene (about 220 on average), judged from the start state. The same outcome can be right for one instruction and wrong for another.

Target numbers per decision. If not enough aimed actions are feasible, random ones fill the gap:

| Instruction | 32 single actions | 32 plans = 4 first steps × 8 second steps |
|---|---|---|
| One-step | 24 aimed + 8 random | first: 2 aimed + 2 random; second: 4 aimed + 4 random |
| Two-step | 16 aimed + 16 random | first: up to 3 that achieved the first part, the rest failed or random; second: 6 aimed + 2 random |

**Aimed** means built to reach the instruction's target, with noise. **Random** means drawn without looking at the instruction.

**The 14 actions:** push, pull, sweep, poke, topple, place, drop, stack, unstack, twist, stand up, drawer (open/close), lid (open/close), toss.

**The five two-step kinds:**

| Kind | Example | Decisions | At least one candidate works | Plans that work |
|---|---|---|---|---|
| compound | "first move the can to the blue area, then get the lemon into the red zone" | 818 | 54% | 18% |
| tower | "get the can onto the bar, then put the milk carton on top of the can" | 591 | 41% | 19% |
| clear | "stack the cereal box on the cylinder" (something is already on it) | 156 | 77% | 46% |
| drawer | "the can should end up in the drawer" (it's closed) | 59 | 61% | 12% |
| lid | "the cube should end up in the lidded box" (it's closed) | 46 | 63% | 15% |
| *one-step, for comparison* | "get the hexagon block into the blue zone" | 2,162 | 80% | 29% (single actions: 32%) |

On two-step instructions, single actions work only 0.3% of the time, so a model has to pick a plan.

## 5. Splits

| Split | What changes | Scenes | Decisions | Solvable | Solvable two-step |
|---|---|---|---|---|---|
| train | – | 706 | 2,824 | 1,870 | 617 |
| val | – | 42 | 168 | 128 | 49 |
| test_id | nothing (in distribution) | 42 | 168 | 115 | 38 |
| test_obj | new shape–colour pairs | 31 | 124 | 85 | 30 |
| test_phys | an object with extreme mass or friction | 30 | 120 | 87 | 30 |
| test_family | a container at the foot of the ramp | 25 | 100 | 82 | 33 |
| test_pos | an object starts in an unseen table region | 28 | 112 | 82 | 30 |
| test_lang | new words and phrasings | 22 | 88 | 62 | 20 |
| test_cam | new camera angles | 32 | 128 | 92 | 26 |

Test total: 210 scenes and **605 solvable decisions**.

## 6. What changed, step by step

| Step | What we did | Why |
|---|---|---|
| 1. v6 → v7 | Same scenes, new candidates: 32 singles + 32 two-step plans per instruction | v6 had 64 single actions per scene, and only about 2% worked for a given instruction |
| 2. 348 → 706 training scenes | Generated the other 358 v6 training scenes; val and test unchanged | More training data |
| 3. Balanced training | New two-step instructions and a new sampler (below) | Two-step instructions were 0.9% of the positive examples |
| 4. Two extra tests | Wrong image, and 256 candidates (below) | To check whether models really use the scene |

**Balanced training** (`robojepa/v7/balanced.py`). Nothing new was simulated:

- **9,940 new two-step instructions** in 658 training scenes (9,846 compound, 94 tower), added to the 623 usable originals. "A, then B" counts as solved exactly when both A and B are. We checked this on 138,496 stored labels and found **0 mismatches**.
- **New batch mix:** 50% two-step, 25% one-step, 25% the original mix. Two-step instructions are now **50% of positive examples**.
- **Harder negatives:** many wrong answers are half right, with one of the two parts achieved.
- The JEPA's scorer and the direct classifier both use it. The JEPA's predictor doesn't need labels.

Only the training examples changed. **The stored dataset, validation and test sets are the same as before.** We did this after seeing test results, so the report shows results from before and after.

**Two extra tests** (`scripts/v7/fair_eval.py`):

- **Wrong image:** swap in another scene's start image. A model that uses the scene should get much worse.
- **256 candidates:** rank all the candidates in the scene, including those built for its other instructions. For a two-step instruction, only about 1% of the other instructions' plans work, so guessing helps less.

## 7. Known limitations

1. **Too few working two-step plans:** 20% overall, 39% in solvable decisions, against our 50% target.
2. **Candidates can be guessed.** The direct classifier scores the same with the wrong image.
3. **Few drawer and lid decisions:** 105 of 3,832. Don't draw conclusions about them alone.
4. **Small test sets:** 62–115 solvable decisions each, so differences on a single split are often noise.
5. **Step order isn't checked** in compound instructions.
6. **19 scenes repeat an instruction**, once as one-step and once as two-step. The loader keeps the two-step copy, so 3,813 decisions are used. Scores aren't affected by double counting.
7. **Simulation only**, with exact object positions used to build candidates. No real robot or camera noise.

## 8. Files

About **5.8 GB**, not on GitHub. Training also needs about 25 GB of image features, which can be rebuilt.

```
data/v7/         600 scenes: 348 train + all val and test   (3.6 GB)
data/v7_more/    the other 358 train scenes                 (2.2 GB)
data/v7x/        links to all 958; copy with `cp -rL` or the links will break
```

Each scene is two files.

**`<scene>.json`**: the scene, instructions, goals and candidate actions.

**`<scene>.npz`**: images and labels. `k` is the decision number, 0–3.

| Array | Shape | Meaning |
|---|---|---|
| `start` | 256×256×3 | start image |
| `d{k}_mid` | 4×256×256×3 | image after each first step |
| `d{k}_final` | 64×256×256×3 | image after each candidate |
| `d{k}_two` | 64 | is it a two-step plan? |
| `d{k}_first` | 64 | which first step a plan uses (−1 for single actions) |
| `d{k}_a1`, `d{k}_a2` | 64×12 | first and second action: type number, then 11 values (positions, angles, gripper opening, speed, tilt) |
| `d{k}_aim1`, `d{k}_aim2` | 64 | was the first / second action aimed? |
| `d{k}_default` | 64×goals | **the labels we use** |
| `d{k}_state`, `d{k}_strict` | 64×goals | looser and stricter labels (not used) |
| `goal_ids` | goals | names of the label columns |

To look at a scene (needs only numpy). The handover zip includes three sample scenes, so this works without the full dataset:

```bash
python docs/dataset_v7/load_example.py                                    # a sample scene from the zip
python docs/dataset_v7/load_example.py data/v7/scenes/v7s11_00000         # any scene from the full dataset
```

## 9. Code

All on branch `wm/midterm-jepa-vs-direct`.

| File | What it does |
|---|---|
| `gen_v7/generate.py` | builds the dataset; start here |
| `gen_v6/` | scenes, actions, goals, wording and label rules that v7 reuses |
| `robojepa/v7/exp.py` | loads the data (`build`, `Split`) and trains the models |
| `robojepa/v7/balanced.py` | extra two-step instructions and balanced batches |
| `scripts/v7/fair_eval.py` | the two extra tests |
| `docs/dataset_v7/make_figs.py` | redraws figures 1–4 |

To regenerate everything (needs `data/v6/manifest.csv` and the `.npz` statistics files in `features_v6/`, neither on GitHub; and **MuJoCo 3.3.0 only**, because 3.3.7 breaks the arm):

```bash
export MUJOCO_GL=egl
# 1. simulate (about 6 CPU-minutes per scene)
python -m gen_v7.generate --n-scenes 600 --out data/v7 --workers 6 --resume
python -m gen_v7.generate --n-scenes 600 --first 600 --splits train --out data/v7_more --workers 6 --resume
# 2. put all scenes in one folder
mkdir -p data/v7x/scenes && for d in v7 v7_more; do ln -sf "$PWD"/data/$d/scenes/* data/v7x/scenes/; done
# 3. image features, then the balanced training data
python -m robojepa.v7.exp build --data data/v7x --feat features_v7x/dinov2_s
python -m robojepa.v7.balanced --feat features_v7x/dinov2_s --data data/v7x
```
