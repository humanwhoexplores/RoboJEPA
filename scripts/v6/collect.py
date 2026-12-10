"""Collect the v6 per-encoder results into runs_v6/results.md (top-1 among solvable decisions)."""
import re, pathlib
R = pathlib.Path("runs_v6")
RUNS = [("oracle2", "Scorer on true finals (ceiling)"), ("pred", "JEPA predictor, frozen scorer"),
        ("ft2", "JEPA, scorer fine-tuned"), ("direct", "Direct"), ("direct_reg", "Direct, regularized"),
        ("de0.25_oracle", "25%: scorer on true finals"), ("de0.25_ft", "25%: JEPA, scorer fine-tuned"),
        ("de0.25_direct", "25%: direct"), ("de0.25_direct_reg", "25%: direct, regularized")]
SPLITS = ["val", "test_id", "test_lang", "test_cam", "test_pos", "test_obj", "test_phys", "test_family"]
out = ["# v6 results", "", "Top-1 selection success among solvable decisions (64 candidate actions per decision).", ""]
for enc in ["dinov2_s", "vjepa2_l", "dinov2_l", "vjepa21_g"]:
    rows, base = [], None
    for run, label in RUNS:
        f = R / enc / f"{run}.log"
        if not f.exists(): continue
        res = {m[0]: m for m in re.findall(r"^(\w+) / all +(\d+) +([\d.]+) +[\d.]+ +[\d.]+ +([\d.]+) +([\d.]+)", f.read_text(), re.M)}
        if "test_family" not in res: continue
        base = base or res
        rows.append(f"| {label} | " + " | ".join(res[s][2] for s in SPLITS) + " |")
    if not rows: continue
    out += [f"## {enc}", "", "| Model | " + " | ".join(SPLITS) + " |", "|---" * (len(SPLITS) + 1) + "|"]
    out += [f"| No-physics rule | " + " | ".join(base[s][3] for s in SPLITS) + " |",
            f"| Random | " + " | ".join(base[s][4] for s in SPLITS) + " |"] + rows + [""]
(R / "results.md").write_text("\n".join(out))
print("\n".join(out))
