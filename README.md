# Imagine, Then Choose: a JEPA latent world model for language-guided robot action selection

CSE590-01 final project (Wasiq Malik, Krishan Chopra, Mohit Krishna).

A simulated Franka Panda sees a tabletop scene, gets an instruction such as *“the can should end up in the drawer”*,
and must pick one of 64 candidate actions (32 single actions and 32 two-step plans). We compare:

- **JEPA world model (ours):** frozen DINOv2-S encodes the start frame; an action-conditioned predictor rolls the
  latent forward one action at a time; a scorer checks the predicted end latent against the instruction (frozen T5).
- **Direct classifier (baseline):** the same inputs, encoders and parameter budget (8.35M vs 8.61M trained), but one
  success probability per candidate and no prediction.

## Results (mean of two seeds, 706 training scenes)

| | Direct | JEPA |
|---|---|---|
| All scene tests (in distribution + 4 scene changes, 451 decisions) | .56 | **.64** (p < .001) |
| One-step instructions | .53 | **.60** |
| Two-step instructions | .61 | **.70** |
| All seven test sets | .55 | **.60** |
| New camera (weak spot) | **.57** | .47 |

With another scene’s start image the JEPA drops from .64 to .21 while the direct classifier is unchanged (.56 → .57):
only the JEPA uses the scene. Ranking all 256 candidates of a scene, the JEPA’s lead grows to .54 vs .40.

- Report: [`docs/final/report_tex/main.pdf`](docs/final/report_tex/main.pdf) (LaTeX source in the same folder;
  [`docs/final/report_overleaf.zip`](docs/final/report_overleaf.zip) uploads to Overleaf as is)
- Midterm report: [`docs/midterm_report.pdf`](docs/midterm_report.pdf)

## Dataset

The expanded dataset grew from the midterm’s 400 single-cube scenes to **958 scenes** in six families (blocks,
containers, stacking, rolling, chain, tools), with 2–10 objects with hidden mass and friction, 14 scripted actions and
27 goal types, including two-step goals. Every decision has 64 candidates, and every candidate is simulated end to end
in MuJoCo and labelled by a rule checker (245k rollouts). Splits: 706 train, 42 validation, 210 test in seven test sets
that each change one factor (in distribution, new objects, physics, scene family, positions, phrasings, camera).

- Download (6.1 GB zip of `data/v7` + `data/v7_more`): **[Google Drive link: add here]**
- Format and loading: [`docs/dataset_v7/README.md`](docs/dataset_v7/README.md), [`docs/dataset_v7/load_example.py`](docs/dataset_v7/load_example.py)
- Unzip into the repo root, so that `data/v7/scenes` and `data/v7_more/scenes` exist.

## Repository layout

| Path | What it is |
|---|---|
| `gen_v7/` | dataset generator: balanced pools of single actions and two-step plans |
| `gen_v3/` … `gen_v6/` | scene, physics, action and label code that `gen_v7` builds on (each version imports the previous one) |
| `robojepa/` | models and training: predictor, scorer and direct classifier (`models.py`, `train.py`), v7 experiments (`v7/`) |
| `scripts/v7/` | training runs, evaluation, statistics, report figures and slide media |
| `scripts/run_midterm.sh`, `scripts/run_extra.sh` | the midterm pipeline (`robojepa.collect` → `features` → `train` → `evaluate`) |
| `docs/final/` | final report (LaTeX + PDF), GIFs of the simulator, results write-up page |

## Reproduce

Setup (Ubuntu 24.04, ROCm 7.2, one RX 9070 XT):

```bash
uv venv --python 3.12 .venv
B=https://wheels.vllm.ai/rocm/db9527a46873454610df6dbedf79a36d6bf1a7f6
uv pip install --python .venv "torch @ $B/torch-2.13.0%2Bgit733fca1-cp312-cp312-manylinux_2_39_x86_64.whl" \
    "torchvision @ $B/torchvision-0.28.0%2B8fb8771-cp312-cp312-manylinux_2_39_x86_64.whl"
uv pip install --python .venv "mujoco==3.3.0" robosuite transformers numpy pillow matplotlib tqdm
export MUJOCO_GL=egl PYTHONPATH=.
```

robosuite 1.5.2 needs MuJoCo 3.3.0 (newer versions change the physics; the generator checks the version).

```bash
# 1. data: generate (keep the logs; the run scripts wait for their V7_DONE line) ...
mkdir -p runs_v7
.venv/bin/python -m gen_v7.generate --n-scenes 600 --out data/v7 --workers 6 --resume > runs_v7/gen.log
.venv/bin/python -m gen_v7.generate --n-scenes 600 --first 600 --splits train --out data/v7_more --workers 6 --resume > data/v7_more.log
#    ... or unzip the download and create the markers instead
mkdir -p runs_v7 && echo V7_DONE > runs_v7/gen.log && echo V7_DONE > data/v7_more.log
# 2. 348 training scenes: DINOv2 features, the four models, the encoder sweep, 3 seeds
scripts/v7/main.sh && scripts/v7/seeds.sh
# 3. main result, 706 scenes: merge both folders into data/v7x, balanced training (2 seeds), shortcut tests
scripts/v7/more_data.sh
.venv/bin/python -m robojepa.v7.balanced --feat features_v7x/dinov2_s --data data/v7x
scripts/v7/balanced.sh && scripts/v7/balanced_seed.sh 1
.venv/bin/python scripts/v7/fair_eval.py                  # wrong-image and 256-candidate tests
# 4. remaining ablations: larger encoders, text encoders, scorer variants
scripts/v7/upgrade.sh && scripts/v7/text.sh
# 5. statistics, report figures and tables, report PDF
.venv/bin/python scripts/v7/report_stats.py && .venv/bin/python scripts/v7/artifact_stats.py
.venv/bin/python scripts/v7/report_tex.py
uvx --with cairosvg python scripts/v7/method_fig.py      # Figure 1 (EXAMPLE=drawer for the slide version)
cd docs/final/report_tex && tectonic main.tex && cd -
# 6. slide media: simulator GIFs (one per family, the drawer task, all 64 candidates of one decision)
.venv/bin/python scripts/v7/render_gifs.py drawer && .venv/bin/python scripts/v7/render_gifs.py families2
.venv/bin/python scripts/v7/render_grid.py
```
