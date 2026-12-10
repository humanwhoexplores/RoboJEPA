"""Build the CSE590 final report (.docx) from runs_v7/analysis/report_stats.json and docs/final/figs.
    .venv/bin/python scripts/v7/report_stats.py && .venv/bin/python scripts/v7/report_figs.py
    uvx --with python-docx python scripts/v7/final_report.py   ->  docs/CSE590_Final_Report.docx
"""
import json
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

S = json.load(open("runs_v7/analysis/report_stats.json"))
R = S["runs"]
HAVE_X = all(m in R.get("v7b_dinov2_s", {}) for m in ("oracle", "pred", "ft", "direct"))
MAIN = "v7b_dinov2_s" if HAVE_X else "v7_dinov2_s_seed0"
SEEDS3 = "v7_dinov2_s"
FIG = "docs/final/figs"
P5 = "test_id+obj+phys+family+pos"


def g(run, m, grp, steps="all"):
    return R[run][m][f"{grp}|{steps}"]


def pr(run, grp, steps="all"):
    return S["paired"][run][f"{grp}|{steps}"]


def f2(x):  # .53 style
    s = f"{x:.2f}"
    return s.replace("0.", ".", 1) if x >= 0 else "−" + s[1:].replace("0.", ".", 1)


def sd(x):
    s = f"{x:+.2f}".replace("0.", ".", 1)
    return s.replace("-", "−")


def pv(p):
    return "< .001" if p < 0.001 else f"{p:.3f}".replace("0.", ".", 1)


def ci(c):
    return f"[{sd(c[0])}, {sd(c[1])}]"


# ---------------------------------------------------------------- document helpers
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(0.9))
st = doc.styles["Normal"]
st.font.name = "Times New Roman"; st.font.size = Pt(10.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.space_after = Pt(4); st.paragraph_format.line_spacing = 1.08
for name, size in (("Heading 1", 13), ("Heading 2", 11)):
    h = doc.styles[name]; h.font.name = "Times New Roman"; h.font.size = Pt(size); h.font.bold = True
    h.font.color.rgb = RGBColor(0, 0, 0); h.element.rPr.rFonts.set(qn("w:asciiTheme"), "") if False else None
    rf = h.element.rPr.rFonts; rf.set(qn("w:ascii"), "Times New Roman"); rf.set(qn("w:hAnsi"), "Times New Roman")
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]
    h.paragraph_format.space_before = Pt(10 if name == "Heading 1" else 6); h.paragraph_format.space_after = Pt(3)
    h.paragraph_format.keep_with_next = True

# page numbers in the footer
fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
fld = OxmlElement("w:fldSimple"); fld.set(qn("w:instr"), "PAGE"); r = OxmlElement("w:r"); t = OxmlElement("w:t"); t.text = "1"
r.append(t); fld.append(r); fp._p.append(fld)


def runs(p, text, size=None, italic_all=False):
    """Add text with **bold** and *italic* spans."""
    import re
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
        if not part:
            continue
        if part.startswith("**"):
            rr = p.add_run(part[2:-2]); rr.bold = True
        elif part.startswith("*"):
            rr = p.add_run(part[1:-1]); rr.italic = True
        else:
            rr = p.add_run(part)
        if size: rr.font.size = Pt(size)
        if italic_all: rr.italic = True
    return p


def para(text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=None, after=None, before=None, indent=None):
    p = doc.add_paragraph(); p.alignment = align
    runs(p, text, size)
    if after is not None: p.paragraph_format.space_after = Pt(after)
    if before is not None: p.paragraph_format.space_before = Pt(before)
    if indent is not None: p.paragraph_format.left_indent = Inches(indent)
    return p


def bullet(text):
    p = doc.add_paragraph(style="List Bullet"); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    runs(p, text); p.paragraph_format.space_after = Pt(2)
    return p


def h1(t): doc.add_heading(t, level=1)
def h2(t): doc.add_heading(t, level=2)


def caption(label, text):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    rr = p.add_run(label + " "); rr.bold = True; rr.font.size = Pt(9.5)
    runs(p, text, 9.5); p.paragraph_format.space_after = Pt(8)
    return p


def figure(path, width, label, text):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(path, width=Inches(width)); p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    caption(label, text)


def border(cell, top=None, bottom=None):
    tcPr = cell._tc.get_or_add_tcPr(); b = OxmlElement("w:tcBorders")
    for side, val in (("left", None), ("right", None), ("top", top), ("bottom", bottom)):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:val"), "single" if val else "nil"); e.set(qn("w:sz"), str(val or 0)); e.set(qn("w:color"), "000000")
        b.append(e)
    tcPr.append(b)


def table(label, text, header, rows, widths, size=8.5, bold_rows=(), group_rows=()):
    """Three-line table: rule above and below the header, rule at the bottom. Caption above."""
    cp = caption(label, text); cp.paragraph_format.space_after = Pt(3); cp.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1 + len(rows), cols=len(header)); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    for i, row in enumerate([header] + rows):
        for j, val in enumerate(row):
            c = t.cell(i, j); c.width = Inches(widths[j])
            p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            runs(p, str(val), size)
            if i == 0 or (i - 1) in bold_rows:
                for rr in p.runs: rr.bold = True
            if (i - 1) in group_rows:
                for rr in p.runs: rr.italic = True
            border(c, top=12 if i == 0 else (4 if (i - 1) in group_rows and i > 1 else None),
                   bottom=6 if i == 0 else (12 if i == len(rows) else None))
    sp = doc.add_paragraph(); sp.paragraph_format.space_after = Pt(4)
    return t


# ---------------------------------------------------------------- numbers used in the text
M = MAIN
P5S = ["test_obj", "test_phys", "test_family", "test_pos"]
nX = "706" if HAVE_X else "348"
mid_id = pr(M, "test_id"); mid_p5 = pr(M, P5); mid_all = pr(M, "all test")
m1, m2 = pr(M, P5, "one"), pr(M, P5, "two")
s_id, s_p5, s1, s2 = pr(SEEDS3, "test_id"), pr(SEEDS3, P5), pr(SEEDS3, P5, "one"), pr(SEEDS3, P5, "two")
s_lang, s_cam = pr(SEEDS3, "test_lang"), pr(SEEDS3, "test_cam")
x_lang, x_cam = pr(M, "test_lang"), pr(M, "test_cam")
def vs_prop(run, m, steps="all"):
    x, b = g(run, m, P5, steps)["top1"], S["baselines"][f"{P5}|{steps}"]["proposal"]
    return f"{f2(x)} vs {f2(b)}"


PL = S["plans"][MAIN]


def vp(m, steps):
    v = PL[f"{P5}|{steps}"]["vs_prop"][m]
    return f"{sd(v['diff'])} {ci(v['ci'])}"


w2 = PL[f"{P5}|two"]["within"]
pk = lambda m, st_: f"{PL[f'{P5}|{st_}']['pick_plan'][m] * 100:.0f}%"
xc = S["scaling"]
def scal(m, grp=f"{P5}|all"): return xc[f"{m} vs v7_dinov2_s_seed0"][grp]
prop_text = (f"The proposal baseline, a random candidate among those aimed at the target, knows something the models are not "
             f"told, so it is a demanding reference. Pooled, the JEPA beats it ({vs_prop(M, 'ft')}; difference {vp('ft', 'all')}); the "
             f"margin is large on two-step instructions ({vp('ft', 'two')}) and within noise on one-step ones ({vp('ft', 'one')}). The direct "
             f"classifier is at {vs_prop(M, 'direct')} pooled ({vp('direct', 'all')}).")
FA = S["fair"]
OW, SC = FA["bal|own"], FA["bal|scene"]
so, st2 = SC[f"{P5}|one"], SC[f"{P5}|two"]
oo, ot = OW[f"{P5}|one"], OW[f"{P5}|two"]
XR = "v7x_dinov2_s"
x1, x2, xp = pr(XR, P5, "one"), pr(XR, P5, "two"), pr(XR, P5)
samp = lambda m, st_: S["sampler"][m][f"{P5}|{st_}"]
PP = lambda p: f"p {pv(p)}" if p < 0.001 else f"p = {pv(p)}"
PENDING = "" if HAVE_X else " [PENDING: 706-scene runs still training; numbers below are the 348-scene seed-0 run]"

# ================================================================= title block
p = para("**Predict, Then Choose: Latent World Models for Language-Guided Robot Manipulation**", WD_ALIGN_PARAGRAPH.CENTER, 16, 6)
para("[Team member names]", WD_ALIGN_PARAGRAPH.CENTER, 11, 0)
para("CSE590-01 · Final Report · December 10, 2026", WD_ALIGN_PARAGRAPH.CENTER, 10, 10)

para(
    "**Abstract.** A robot that receives an instruction such as “get the can onto the bar, then put the milk carton on top of "
    "the can” and a set of candidate actions must choose one that makes the instruction true. We test whether a JEPA-style "
    "latent world model, which predicts the visual features that each candidate will produce and scores the prediction against "
    "the instruction, chooses better than a size-matched classifier that scores each candidate directly from the same frozen "
    "features. We built a simulated Franka Panda benchmark with 14 action types, six scene families with hidden mass and "
    "friction, and decisions over 64 candidates that mix single actions with two-step plans, together with six test splits "
    "that each change one factor. "
    f"Trained on {nX} scenes with frozen DINOv2-small and T5 features, the JEPA selects a successful candidate in "
    f"{f2(mid_p5['a'])} of decisions pooled over the in-distribution, new-object, new-physics, new-family and new-position "
    f"splits, against {f2(mid_p5['b'])} for the direct classifier ({PP(mid_p5['p'])}); on two-step instructions the scores are "
    f"{f2(m2['a'])} and {f2(m2['b'])} ({PP(m2['p'])}). A control experiment explains the difference: given the start image of a "
    f"different scene, the direct classifier scores the same ({f2(FA['bal|own'][P5 + '|all']['wrong_direct'])}) while the JEPA falls to "
    f"{f2(FA['bal|own'][P5 + '|all']['wrong_jepa'])}. The direct classifier guesses from the instruction and the action parameters; the JEPA "
    "uses the scene. When each instruction must instead be matched against every candidate simulated in its scene, which makes such "
    f"guessing harder, the lead grows to {f2(st2['a'])} vs {f2(st2['b'])} on two-step instructions ({PP(st2['p'])}). The training mix "
    "also matters: with the original mix, where two-step instructions were only 0.9% of the positive examples, the direct classifier led on them "
    f"({f2(x2['b'])} vs {f2(x2['a'])}); rebalancing raised the JEPA to {f2(m2['a'])}. The JEPA does not lead under a new camera ({f2(x_cam['a'])} vs {f2(x_cam['b'])}). "
    "Ablations over four image encoders, four text encoders, scorer variants and training-set size, plus an error analysis, locate the "
    "remaining gap in a blurry predictor and a scorer that grounds language weakly.",
    size=10, after=8)

# ================================================================= 1 Introduction
h1("1  Introduction")
para(
    "Vision-language-action models such as RT-2 [10] and OpenVLA [11] map an image and an instruction directly to motor "
    "commands. World-model approaches take a different route: they learn to predict the consequences of an action in a learned "
    "representation and choose actions by comparing predicted outcomes with a goal. Joint-embedding predictive architectures "
    "(JEPA) [1] make these predictions in the feature space of a self-supervised encoder rather than in pixels, and "
    "action-conditioned JEPAs built on frozen video or image features now plan real robot motions [2, 3, 6, 12].")
para(
    "Our question is narrow and controlled. Given the same frozen encoders, the same candidate actions and the same training "
    "data, does explicitly predicting the outcome of each candidate help a robot pick one that satisfies a language "
    "instruction? We compare (i) a **JEPA** that predicts the image features after each candidate and then scores the predicted "
    "outcome against the instruction with (ii) a **direct classifier** that scores each candidate from the start frame and the "
    "instruction without predicting anything, and (iii) an **oracle** that applies the JEPA's scorer to the true simulated "
    "outcome, which bounds what any predictor could achieve with that scorer. Our proposal stated four hypotheses:")
bullet("**H1.** The JEPA selects better actions than the direct classifier on in-distribution scenes.")
bullet("**H2.** Its advantage is largest for multi-step plans, where it can roll its prediction forward one action at a time.")
bullet("**H3.** It generalizes better when objects, physics, positions, phrasings or the camera change.")
bullet("**H4.** It needs less labelled data, because its predictor can learn from unlabelled interaction.")
para(
    "At the midterm, on a single-cube pushing task, H1 and H2 were supported (0.74 vs. 0.55 selection success, with the entire "
    "gain on two-push plans) and H3 and H4 were not. Since then we built three successively richer datasets (Section 3). "
    "This report presents the final one, **v7**, on which single actions and two-step plans compete in the same candidate "
    "pool, and our main contributions are:")
bullet("A simulated benchmark of language-guided manipulation with 14 action types, six scene families with hidden physical "
       "properties, 64 simulated and labelled candidates per decision (half of them two-step plans), and six one-factor test "
       "shifts.")
bullet(f"A controlled comparison of a JEPA world model and a size-matched direct classifier on {nX} training scenes, "
       "with paired statistical tests, a wrong-image control and a scene-wide test that show what each method relies on.")
bullet("Ablations over the training mix, the training-set size, four frozen image encoders (DINOv2, DINOv3, V-JEPA 2, V-JEPA 2.1), four frozen text encoders, two "
       "scorer variants, and an analysis of where the predictor and the scorer fail.")

# ================================================================= 2 Related work
h1("2  Related Work")
para(
    "**Latent world models.** I-JEPA [1] learns image representations by predicting the features of masked regions. V-JEPA 2 "
    "[2] extends this to video and adds an action-conditioned predictor (V-JEPA 2-AC) that plans pick-and-place motions on a "
    "Franka arm by minimizing the distance between predicted and goal-image features. V-JEPA 2.1 [12] applies the predictive "
    "loss to every patch, which gives stronger dense features. DINO-WM [3] trains a predictor on frozen DINOv2 [4] patch "
    "features and plans with the cross-entropy method; Terver et al. [13] study which design choices make such JEPA planners "
    "succeed. Meta's RoboJEPA [6] releases action-conditioned predictors from 22M to 8B parameters on a frozen V-JEPA 2.1 "
    "encoder. All of these plan towards a **goal image**. We instead specify the goal in language and learn a scorer that "
    "reads the instruction, which lets us compare the world model with a classifier that has exactly the same inputs.")
para(
    "**Language-conditioned action selection.** VLA models [10, 11] predict actions end to end from large robot datasets. "
    "Our direct classifier is a small, controlled stand-in for this family: it receives the instruction, the start-frame "
    "features and a candidate action, and predicts success without an explicit model of the outcome. Our candidates come "
    "from a fixed proposal sampler, so both methods solve the same ranking problem; we do not study action generation.")

# ================================================================= 3 Project trajectory
h1("3  From the Midterm to v7")
para(
    "Table 1 summarizes the four datasets we used. After the midterm, our plan was to test a pretrained world model and to "
    "make the task harder. On **v5** we moved to a Franka Panda with relational instructions over cluttered scenes, and replaced the midterm's single sentence embedding (MiniLM [5]) with per-token T5 features so that the scorer can attend to individual words. With full "
    "labels the JEPA and the direct classifier were close; when only 25% of the scenes carried goal labels (while the JEPA's "
    "predictor still trained on the video of all of them), the JEPA led in distribution (.55 vs .53 on test_id, .55 vs .46 on "
    "val). Meta's RoboJEPA-100M with its frozen V-JEPA 2.1 ViT-G encoder, fine-tuned on our data, reached only .24 on test_id, "
    "far below our small scratch models, so we dropped it.")
para(
    "On **v6** we added 14 action types, scene families with containers, ramps, dominoes, a drawer and a lidded box, and "
    "hidden mass and friction. There the direct classifier beat the JEPA (.61 vs .53 on test_id), and even the oracle fell "
    "below it. Every v6 candidate was a single action, however. The midterm JEPA's advantage had come entirely from two-push "
    "plans, so v5 and v6 had stopped testing the setting in which the world model helped. **v7** restores it: every decision "
    "ranks single actions and two-step plans together.")
table("Table 1.", "The four datasets. Selection success on the in-distribution test split (JEPA = JEPA with fine-tuned scorer "
      "from v5 on). v7 numbers are the 3-seed means at 348 training scenes.",
      ["", "Midterm", "v5", "v6", "v7 (this report)"],
      [["Scenes", "1 cube, 2 regions", "3–6 blocks, zones, distractors", "6 families, containers, ramp, drawer, lid", "v6 scenes"],
       ["Actions", "1–2 pushes", "1 push", "1 of 14 action types", "1 action or 2-step plan"],
       ["Candidates / decision", "48", "64", "64", "64 (32 + 32 plans)"],
       ["Goals", "4 regions", "7 spatial relations", "22 goal types", "22 types + 5 two-step kinds"],
       ["Training scenes", "400", "504", "706", f"348 / 706"],
       ["JEPA vs direct", ".74 vs .55", ".81 vs .85", ".53 vs .61", f"{f2(s_id['a'])} vs {f2(s_id['b'])}"],
       ["Oracle", ".97", ".87", ".55", f2(g(SEEDS3, "oracle", "test_id")["top1"])]],
      [1.25, 0.95, 1.35, 1.5, 1.45], size=8)

# ================================================================= 4 Task and data
h1("4  Task and Dataset (v7)")
h2("4.1  Environment and actions")
para(
    "Scenes are simulated in MuJoCo 3.3.0 [8] with robosuite 1.5.2 [7]: a Franka Panda with a parallel gripper under an "
    "operational-space controller at 20 Hz, a table, and 3–6 objects drawn from blocks of seven shapes, balls, dominoes and "
    "household objects (can, bottle, milk carton, cereal box, bread, lemon, hammer). Each scene belongs to one of six families "
    "(blocks, stacking, containers, rolling, chain reactions with dominoes, and tools with a drawer cabinet and a lidded box). "
    "Every object has hidden mass (×0.3–3), friction (0.2–1.2) and restitution, and 24% of scenes contain look-alike pairs "
    "that differ only in these properties. A candidate action is one of 14 scripted primitives (push, pull, sweep, poke, "
    "topple, place, drop, stack, unstack, twist, stand up, open/close drawer, open/close lid, toss) with 13 continuous "
    "parameters (grasp and release points, yaw, gripper opening, speed, tilt). The models see an action as a 27-dimensional "
    "vector: a one-hot type and the standardized parameters. The camera renders a 256 × 256 image of the start state and of the state after each action.")
h2("4.2  Decisions and candidate pools")
para(
    "A decision is a start scene, an instruction and 64 candidates: **32 single actions and 32 two-step plans** (4 first "
    "steps × 8 second steps). Instructions cover 22 goal types from v6 (on top, inside, left of, upright, rotated, count in, "
    "drawer open, and others) plus five two-step kinds that a single action almost never reaches: “first A, then B” compounds, "
    "towers, clearing an object off a target before stacking on it, and putting an object into the drawer or the lidded box "
    "after opening it (Figure 1). Half of the candidates are **aimed**, built to reach the instruction's target with 3 cm "
    "noise, as a proposal policy would; the others come from v6's goal-blind random sampler. An "
    "aimed single action succeeds only about half the time, and an aimed second step about a third of the time. Two-step pools are built by first "
    "keeping first steps that worked, which leaves regularities a model can exploit without looking at the scene; Section 6.2 measures this. Every candidate "
    "is simulated from the start state and labelled by the goal checker. Over all decisions, 22% of candidates succeed and "
    "59% of the successes are plans; on two-step instructions single actions almost never succeed (88 of about 4,000 "
    "successes), so a model that never picks a plan fails them. On solvable two-step decisions 39% of the plans succeed.")
figure(f"{FIG}/fig1_examples.png", 4.6, "Figure 1.",
       "Three two-step decisions from v7, rendered by the simulator: the start frame, the frame after the first action and the "
       "frame after the second. None of these instructions can be satisfied by a single action from the start.")
h2("4.3  Splits")
para(
    "v7 reuses the v6 scenes and their split assignment. Each test split changes one factor relative to training: "
    "**test_lang** uses held-out phrasings and words, **test_cam** a held-out camera, **test_pos** an object starting in a "
    "held-out region of the table, **test_obj** held-out shape–colour pairs, **test_phys** an object with extreme mass or "
    "friction, and **test_family** a container placed at the foot of the ramp. The first v7 build used the first 600 v6 scenes "
    "(348 for training). For the final run we generated the remaining 358 v6 training scenes, which gives 706 training "
    "scenes; validation and test scenes are unchanged (Table 2). Generating one scene's 4 × 64 candidates takes about 6 "
    "CPU-minutes.")
ntest = sum(g(SEEDS3, "oracle", s)["n"] for s in ["test_id", "test_obj", "test_phys", "test_family", "test_pos", "test_lang", "test_cam"])
SPLROWS = [("train", 706, 2824, 1229, 1870, 617), ("val", 42, 168, 76, None, None), ("test_id", 42, 168, 75, None, None),
           ("test_obj", 31, 124, 55, None, None), ("test_phys", 30, 120, 49, None, None), ("test_family", 25, 100, 44, None, None),
           ("test_pos", 28, 112, 51, None, None), ("test_lang", 22, 88, 39, None, None), ("test_cam", 32, 128, 52, None, None)]
rows = []
for nm, sc, dec, two, solv, solv2 in SPLROWS:
    if solv is None:
        solv, solv2 = g(SEEDS3, "oracle", nm)["n"], g(SEEDS3, "oracle", nm, "two")["n"]
    rows.append([nm, sc, f"{dec:,}", two, solv, solv2])
rows[0][1] = "706 (348 + 358)"
table("Table 2.", "v7 splits. A decision is solvable if at least one of its 64 candidates succeeds; all metrics are computed "
      "over solvable decisions. The test splits together hold 210 scenes and "
      f"{ntest} solvable decisions.",
      ["Split", "Scenes", "Decisions", "Two-step", "Solvable", "Solvable two-step"], rows,
      [1.1, 1.15, 0.9, 0.9, 0.9, 1.2])

# ================================================================= 5 Methods
h1("5  Methods")
para(
    "All three methods share frozen pretrained encoders and differ only in the networks we train from scratch (Figure 2). "
    "Every trained network is a pre-norm transformer of width 256 with 8 attention heads and a feed-forward width of 1024.")
figure(f"{FIG}/fig2_arch.png", 6.5, "Figure 2.",
       "Models. Frozen encoders (grey) turn the start frame into 256 patch features z₀ and the instruction into per-token text "
       "features. The JEPA's predictor maps (z, a) to the next frame's features and is applied twice for a plan; the scorer "
       "reads the instruction, z₀ and the predicted final features. The direct classifier reads the instruction, z₀ and both "
       "actions and outputs a success probability without predicting the outcome.")
bullet("**Frozen encoders.** DINOv2-small [4] (22M parameters) maps the frame, resized to 224 × 224, to a 16 × 16 grid of 384-dimensional "
       "patch features. The encoder of T5-base [14] maps the instruction to up to 64 token features of width 768. Features "
       "are normalized per channel and cached once.")
bullet("**Predictor (5.07M, 6 layers).** Input: the 256 patch tokens of the current frame, with an MLP embedding of the action "
       "added to every patch and appended as an extra token. Output: a residual change to every patch (zero-initialized head). "
       "It is trained with MSE on four terms: single actions, the first step of a plan, the second step from the true "
       "intermediate frame, and the full two-step rollout from its own first prediction, so it learns to accept its own "
       "outputs as input.")
bullet("**Scorer (3.54M, 4 layers).** Tokens: a CLS token, the instruction tokens, the 256 start-frame patches and the 256 "
       "final-frame patches, each with a learned frame embedding. Reading both frames lets it judge what moved and where. "
       "It is trained with binary cross-entropy on true final frames; applied to true frames it is the **oracle**.")
bullet("**JEPA.** A single action is scored as scorer(z₀, P(z₀, a)); a plan as scorer(z₀, P(P(z₀, a₁), a₂)). We report two "
       "variants: with the oracle's scorer unchanged (*frozen scorer*), and with the scorer fine-tuned for 5k steps on the "
       "predictor's outputs with the predictor frozen (*fine-tuned scorer*, our main JEPA).")
bullet("**Direct classifier (8.35M, 10 layers).** Tokens: CLS, the first action plus a step embedding, the second action "
       "plus a step embedding (or a learned “none” token for a single action), the instruction tokens and the 256 start "
       "patches. It is trained with binary cross-entropy and is size-matched to predictor plus scorer (8.61M).")
para(
    "**Training.** The scorer, direct classifier and predictor are trained for 20k steps with AdamW (weight decay 0.05), a "
    "one-cycle schedule peaking at 3·10⁻⁴, and bf16, and the checkpoint with the best validation top-1 (evaluated every 1k steps) is kept. The scorer and direct classifier use batches of 256 (half positives); the predictor uses batches of 64 (32 single actions and 32 plans). Each training goal has four paraphrases, one sampled per example. Labels of each simulated outcome are "
    "computed against every goal of its scene, so the same outcome is a positive for one instruction and a negative for "
    "another. All runs used one AMD Radeon RX 9070 XT (16 GB) with ROCm 7.2 and PyTorch 2.13 [9]; at 348 scenes the four "
    "DINOv2-small runs take about 4.5 GPU-hours.")
para(
    "**Balanced training examples.** Each scene has about 194 labelled goals, most of them simple spatial relations. Sampling positives "
    "uniformly, as in our first 706-scene runs, makes two-step instructions only 0.9% of them. We therefore changed the sampler for the scorer "
    "and the direct classifier: half of each batch is two-step instructions, a quarter is one-step instructions of the evaluated types, and "
    "a quarter is the original mix. In the first three quarters every success is paired with a failure for the same instruction; for "
    "two-step instructions many of these failures are half right (only one of the two parts holds). To have enough two-step instructions we relabelled existing training rollouts with "
    "9,940 new “A, then B” instructions. A compound is satisfied exactly when both parts are, which we verified on all 138,496 stored labels we "
    "checked. Both methods use the same sampler. We introduced it after seeing the test results of the first runs, so we report both (Section 7.1). "
    "The predictor uses no labels and is shared by both sets of runs.")
para(
    "**Two extra tests.** (i) *Wrong image*: the start frame is replaced by that of another test scene, with the instruction and the "
    "candidates unchanged. A method that uses the scene must get much worse. (ii) *Scene-wide pool*: each instruction ranks all 256 candidates "
    "simulated in its scene, including those built for the scene's other instructions. They look equally purposeful, but only "
    "1% of the other instructions' plans satisfy a given two-step instruction, so a method cannot succeed by recognizing a plausible plan.")
para(
    "**Metric and statistics.** Each method ranks a decision's 64 candidates; *selection success* (top-1) is the fraction of "
    "solvable decisions whose top-ranked candidate succeeds. Two reference points are *random* (the expected "
    "success of a uniform pick) and *proposal* (a random aimed candidate). We report 95% bootstrap intervals over decisions "
    "(10,000 resamples) and compare methods with paired Wilcoxon signed-rank tests on per-decision outcomes, averaged over "
    "seeds where we have several. Since each test split has only 62–115 solvable decisions, we also pool the in-distribution "
    "split with the four splits that change the scene (objects, physics, family, position), and treat the two splits that "
    "change the observation (phrasing, camera) separately.")

# ================================================================= 6 Results
h1("6  Results")
h2(f"6.1  Main comparison ({nX} training scenes)" + PENDING)
SPL = ["val", "test_id", "test_obj", "test_phys", "test_family", "test_pos", "test_lang", "test_cam", P5, "all test"]
SPLN = {"val": "val", "test_id": "test_id", "test_obj": "test_obj", "test_phys": "test_phys", "test_family": "test_family",
        "test_pos": "test_pos", "test_lang": "test_lang", "test_cam": "test_cam", P5: "Pooled: id + 4 scene shifts", "all test": "All test splits"}
rows = []
for s in SPL:
    b = S["baselines"][f"{s}|all"]; d = pr(M, s)
    rows.append([SPLN[s], g(M, "oracle", s)["n"], f2(b["random"]), f2(b["proposal"]), f2(g(M, "direct", s)["top1"]),
                 f2(g(M, "pred", s)["top1"]), f2(g(M, "ft", s)["top1"]), f2(g(M, "oracle", s)["top1"]),
                 f"{sd(d['diff'])} {ci(d['ci'])}", pv(d["p"])])
table("Table 3.", f"Selection success with DINOv2-small at {nX} training scenes (seed 0). Δ is JEPA (fine-tuned scorer) minus "
      "direct over the same decisions, with a 95% bootstrap interval and a Wilcoxon p-value.",
      ["Split", "n", "Random", "Proposal", "Direct", "JEPA frozen", "JEPA ft", "Oracle", "Δ [95% CI]", "p"], rows,
      [1.45, 0.35, 0.5, 0.55, 0.5, 0.55, 0.5, 0.5, 1.15, 0.45], size=8, bold_rows=(8,))
fig_main = f"{FIG}/fig3_main.png" if HAVE_X else f"{FIG}/fig_main348.png"
figure(fig_main, 6.5, "Figure 3.",
       f"Selection success per test split ({'706 scenes, seed 0' if HAVE_X else '348 scenes, mean of 3 seeds'}); error bars "
       "are 95% bootstrap intervals over decisions. Dashed and dotted lines mark the proposal and random baselines.")
para(
    f"Table 3 and Figure 3 show the main result. Pooled over the in-distribution split and the four scene shifts, the JEPA "
    f"with fine-tuned scorer selects a successful candidate in {f2(mid_p5['a'])} of {mid_p5['n']} decisions against "
    f"{f2(mid_p5['b'])} for the direct classifier ({sd(mid_p5['diff'])}, 95% CI {ci(mid_p5['ci'])}, p {pv(mid_p5['p'])}). "
    f"On the in-distribution split alone the difference is {sd(mid_id['diff'])} (p = {pv(mid_id['p'])}). {prop_text} "
    f"On the two observation shifts JEPA minus direct is {sd(x_lang['diff'])} under new phrasings (p = {pv(x_lang['p'])}) "
    f"and {sd(x_cam['diff'])} under the new camera (p = {pv(x_cam['p'])}). "
    f"Fine-tuning the scorer on predicted frames raises the pooled result ({f2(g(M, 'pred', P5)['top1'])} to {f2(g(M, 'ft', P5)['top1'])}).")
para(
    "The three seeds at 348 scenes agree on the main comparison (Table 5): there the JEPA leads in distribution "
    f"({f2(s_id['a'])} vs {f2(s_id['b'])}, p = {pv(s_id['p'])}) and pooled ({f2(s_p5['a'])} vs {f2(s_p5['b'])}, "
    f"p {pv(s_p5['p'])}), and trails, with the original training mix, under new phrasings ({sd(s_lang['diff'])}, p = {pv(s_lang['p'])}) and, not significantly, the new camera "
    f"({sd(s_cam['diff'])}, p = {pv(s_cam['p'])}). Seed-to-seed standard deviations are about .02–.04 per split.")

h2("6.2  Does each method use the scene?")
rows = []
for st_, lab in (("one", "One-step"), ("two", "Two-step"), ("all", "All")):
    for pool, pl in (("own", "original pool (64)"), ("scene", "scene-wide pool (256)")):
        d = FA[f"bal|{pool}"][f"{P5}|{st_}"]
        rows.append([f"{lab}, {pl}", f2(d["random"]), f2(d["b"]), f2(d["wrong_direct"]), f2(d["a"]), f2(d["wrong_jepa"]), f2(d["oracle"]),
                     f"{sd(d['diff'])} {ci(d['ci'])}", pv(d["p"])])
table("Table 4.", "Selection success pooled over test_id and the four scene shifts, with the correct start image and with another scene's. "
      "Δ is JEPA (fine-tuned scorer) minus direct with the correct image. Scores can differ from Table 3 by about .01 "
      "because this is a separate evaluation run.",
      ["", "Random", "Direct", "Direct, wrong image", "JEPA", "JEPA, wrong image", "Oracle", "Δ [95% CI]", "p"], rows,
      [1.75, 0.55, 0.5, 0.65, 0.5, 0.65, 0.5, 1.2, 0.45], size=8)
figure(f"{FIG}/fig_fair.png", 6.3, "Figure 4.",
       "Selection success with the correct start image (solid) and another scene's (hatched), pooled over five splits. The direct "
       "classifier does not react to the change.")
para(
    f"Table 4 and Figure 4 give the clearest difference between the methods. With another scene's image, the JEPA drops from {f2(OW[P5 + '|all']['a'])} to "
    f"{f2(OW[P5 + '|all']['wrong_jepa'])}, below a random pick. The direct classifier does not drop ({f2(OW[P5 + '|all']['b'])} vs "
    f"{f2(OW[P5 + '|all']['wrong_direct'])}). Although it receives the image, it has learned to judge whether the actions fit the "
    "instruction, for example whether an “open drawer, then drop” plan is proposed for an instruction about the drawer. The same pattern, with at most a small drop, holds for "
    "all four direct classifiers trained with the original mix (one at 706 scenes and three seeds at 348).")
para(
    f"The scene-wide pool makes this kind of guessing much less useful. The JEPA then scores {f2(SC[P5 + '|all']['a'])} and the direct classifier {f2(SC[P5 + '|all']['b'])} "
    f"({PP(SC[P5 + '|all']['p'])}), with the same ordering on one-step ({f2(so['a'])} vs {f2(so['b'])}) and two-step instructions ({f2(st2['a'])} vs "
    f"{f2(st2['b'])}). The JEPA also leads with the original training mix ({f2(FA['orig|scene'][P5 + '|all']['a'])} vs "
    f"{f2(FA['orig|scene'][P5 + '|all']['b'])}), so this result does not depend on the new sampler. We designed this test after "
    "finding the shortcut, and it should be read together with the original test rather than in place of it.")

h2("6.3  One-step vs. two-step instructions")
rows = []
for run, lab in ((M, f"{nX} scenes, balanced training, seed 0"), (XR, f"{nX} scenes, original mix, seed 0"), (SEEDS3, "348 scenes, original mix, 3 seeds")):
    rows.append([lab, "", "", "", "", "", "", ""])
    for grp, gl in ((P5, "Pooled id + 4 scene shifts"), ("test_id", "test_id"), ("all test", "All test splits")):
        for st_ in ("one", "two"):
            d = pr(run, grp, st_); b = S["baselines"][f"{grp}|{st_}"]
            rows.append([f"  {gl}, {st_}-step", d["n"], f2(b["proposal"]), f2(d["b"]), f2(d["a"]),
                         f2(g(run, "oracle", grp, st_)["top1"]), f"{sd(d['diff'])} {ci(d['ci'])}", pv(d["p"])])
table("Table 5.", "JEPA (fine-tuned scorer) vs. direct on one-step and two-step instructions, paired over the same decisions. "
      "348-scene values average each decision over three seeds before testing.",
      ["", "n", "Proposal", "Direct", "JEPA ft", "Oracle", "Δ [95% CI]", "p"], rows,
      [2.0, 0.4, 0.6, 0.55, 0.6, 0.55, 1.2, 0.5], size=8, group_rows=(0, 7, 14))
figure(f"{FIG}/fig4_paired.png", 6.5, "Figure 5.",
       "JEPA (fine-tuned scorer) minus direct, per split and pooled, for one-step and two-step instructions; 95% bootstrap "
       "intervals. Filled markers: p < .05 (Wilcoxon).")
INT_O, INT_S = OW["interaction"], SC["interaction"]
para(
    f"With balanced training the JEPA leads on two-step instructions, {f2(m2['a'])} vs {f2(m2['b'])} ({sd(m2['diff'])}, {PP(m2['p'])}), and on one-step "
    f"instructions, {f2(m1['a'])} vs {f2(m1['b'])} ({sd(m1['diff'])}, {PP(m1['p'])}; Table 5, Figure 5). It is also close to the oracle on two-step "
    f"instructions ({f2(g(M, 'oracle', P5, 'two')['top1'])}). H2 predicted more: that the lead would be *larger* on two-step instructions. We cannot confirm that. The "
    f"difference between the two leads is {sd(INT_O['diff'])} {ci(INT_O['ci'])} on the original pools and {sd(INT_S['diff'])} {ci(INT_S['ci'])} on the scene-wide pools.")
para(
    f"The training mix changes the picture. With the original mix the direct classifier was ahead on two-step instructions "
    f"({f2(x2['b'])} vs {f2(x2['a'])}, {PP(x2['p'])}). That model picked a plan for nearly every instruction, "
    "which costs nothing on two-step instructions, and the JEPA's scorer had seen almost no two-step instructions. Section 7.1 gives the comparison.")

h2("6.4  Distribution shifts")
para(
    "On the original pools the JEPA leads by "
    f"{sd(min(pr(M, s)['diff'] for s in P5S))} to {sd(max(pr(M, s)['diff'] for s in P5S))} on each of the four splits that change the scene (Table 3). "
    "With 82–87 decisions per split, only the new-family lead is individually significant "
    f"({PP(pr(M, 'test_family')['p'])}). On the scene-wide pools the leads are {sd(min(SC[s + '|all']['diff'] for s in P5S))} to "
    f"{sd(max(SC[s + '|all']['diff'] for s in P5S))}. Under new phrasings the JEPA is ahead by {sd(x_lang['diff'])}, but not significantly "
    f"({PP(x_lang['p'])}). The new camera is its weak point: it scores {f2(x_cam['a'])}, below the proposal baseline and behind the direct "
    f"classifier ({f2(x_cam['b'])}, {PP(x_cam['p'])}). A method that relies on the image is the one that suffers when the view moves, and "
    f"the direct classifier barely uses it. The oracle, which reads true frames, stays at {f2(g(M, 'oracle', 'test_cam')['top1'])}, which points to the "
    "predictor. H3 is supported for scene shifts but not for a new camera.")

# ================================================================= 7 Ablations
h1("7  Ablations and Analysis")
h2("7.1  Training mix: original vs. balanced")
rows = []
for m, lab in (("oracle", "Oracle"), ("pred", "JEPA, frozen scorer"), ("ft", "JEPA, fine-tuned scorer"), ("direct", "Direct")):
    row = [lab]
    for st_ in ("one", "two"):
        d = samp(m, st_); row += [f"{f2(d['b'])} → {f2(d['a'])}", f"{sd(d['diff'])} {ci(d['ci'])}"]
    rows.append(row)
table("Table 6.", "Original → balanced training mix at 706 scenes (seed 0), pooled over five splits, with 95% intervals of the change.",
      ["Model", "One-step", "Change", "Two-step", "Change"], rows, [1.8, 0.95, 1.4, 0.95, 1.4])
para(
    f"Balancing raises the JEPA's two-step success by {sd(samp('ft', 'two')['diff'])} and the oracle's by {sd(samp('oracle', 'two')['diff'])} (Table 6). With the "
    "original mix the oracle scored about .66 on two-step instructions on training and test scenes alike, so it was under-trained on them rather than "
    f"overfitting. The cost is one-step success, where the JEPA loses {f2(-samp('ft', 'one')['diff'])}. The direct classifier changes the other "
    f"way ({sd(samp('direct', 'one')['diff'])} one-step, {sd(samp('direct', 'two')['diff'])} two-step), consistent with its new sampler, which no longer rewards always "
    f"picking a plan. Over all pooled decisions the JEPA's lead is similar ({sd(xp['diff'])} before, {sd(mid_p5['diff'])} after). Overall validation slightly favours the original mix ({f2(g(XR, 'ft', 'val')['top1'])} vs {f2(g(M, 'ft', 'val')['top1'])} for the JEPA), but "
    f"validation on two-step instructions favours the balanced one ({f2(g(XR, 'ft', 'val', 'two')['top1'])} vs {f2(g(M, 'ft', 'val', 'two')['top1'])}). We use the balanced mix as "
    "the main run because two-step decisions are the target of this benchmark.")

h2("7.2  Training-set size: 348 vs. 706 scenes")
if HAVE_X:
    sc = S["scaling"]
    rows = []
    for m, lab in (("oracle", "Oracle"), ("pred", "JEPA, frozen scorer"), ("ft", "JEPA, fine-tuned scorer"), ("direct", "Direct")):
        row = [lab]
        for grp in ("val", "test_id", P5, "test_lang", "test_cam"):
            d = sc[f"{m} vs v7_dinov2_s_seed0"][f"{grp}|all"]
            row.append(f"{f2(d['b'])} → {f2(d['a'])}")
        rows.append(row)
    table("Table 7.", "Doubling the training scenes (DINOv2-small, seed 0): top-1 at 348 → 706 scenes.",
          ["Model", "val", "test_id", "Pooled 5", "test_lang", "test_cam"], rows, [1.7, 0.9, 0.9, 0.9, 0.9, 0.9])
    figure(f"{FIG}/fig5_scaling.png", 6.5, "Figure 6.", "Selection success at 348 and 706 training scenes (seed 0, original training mix).")
    para(
         f"Table 7 compares seed 0 at both sizes, both with the original training mix. Pooled, twice the scenes raise the oracle by {sd(scal('oracle')['diff'])} "
         f"({PP(scal('oracle')['p'])}), the JEPA by {sd(scal('ft')['diff'])} ({PP(scal('ft')['p'])}) and the direct classifier "
         f"by {sd(scal('direct')['diff'])} ({PP(scal('direct')['p'])}). The JEPA's lead is the same at both sizes "
         f"({sd(pr('v7_dinov2_s_seed0', P5)['diff'])} and {sd(xp['diff'])}), so within this range we see no sign that either method needs less data.")
else:
    para("[PENDING: the 706-scene runs finish on Dec 9; this section compares them with the 348-scene runs.]")

h2("7.3  Image encoder")
ENC = [("dinov2_s", "DINOv2-small [4]", "images, self-distillation", "22M"),
       ("dinov3_b", "DINOv3 ViT-B [15]", "images, self-distillation", "86M"),
       ("vjepa2_l", "V-JEPA 2 ViT-L [2]", "video, JEPA", "300M"),
       ("vjepa21_g", "V-JEPA 2.1 ViT-G [12]", "video, dense JEPA", "1.8B")]
rows = []
for e, n, ptr, sz in ENC:
    run = f"v7_{e}" if e != "dinov2_s" else "v7_dinov2_s_seed0"
    cells = [n, sz]
    for m in ("oracle", "pred", "ft", "direct"):
        cells.append(f"{f2(g(run, m, 'val')['top1'])} / {f2(g(run, m, 'test_id')['top1'])}")
    d = pr(run, P5); d2 = pr(run, P5, "two")
    cells += [f"{sd(d['diff'])} ({pv(d['p'])})", f"{sd(d2['diff'])} ({pv(d2['p'])})"]
    rows.append(cells)
table("Table 8.", "Frozen image encoders at 348 training scenes, seed 0 (val / test_id top-1). The last two columns are the "
      "pooled JEPA ft − direct difference over all instructions and over two-step instructions (p in parentheses). The "
      "encoder was chosen on val.",
      ["Encoder", "Params", "Oracle", "JEPA frozen", "JEPA ft", "Direct", "Δ pooled", "Δ pooled two-step"], rows,
      [1.45, 0.5, 0.75, 0.75, 0.75, 0.75, 0.85, 0.9], size=8)
para(
    "We swapped only the frozen image encoder and kept every network and recipe (Table 8). The JEPA with fine-tuned scorer "
    "beats the direct classifier on test_id with every encoder, by .06 to .14. DINOv2-small, the smallest, gives the best "
    "validation score for the JEPA (.61) and is our main encoder. V-JEPA 2.1 ViT-G, the encoder inside RoboJEPA, gives the "
    "best test_id oracle (.61) and the largest pooled JEPA lead (+.13, p < .001), but it is 80 times larger and the new "
    "camera breaks its JEPA (.29 vs .49 for direct on test_cam). V-JEPA 2 ViT-L, whose predictive loss covers only masked "
    "patches, gives the weakest predictor. A larger or video-pretrained encoder therefore did not lift the ceiling of this "
    "pipeline; the dense-feature version of V-JEPA helped the predictor relative to its predecessor.")

h2("7.4  Text encoder")
TX = [("oracle", "T5-base encoder [14]", "110M"), ("oracle_qwen3emb_06b", "Qwen3-Embedding-0.6B [16]", "0.6B"),
      ("oracle_harrier_06b", "Harrier-OSS-v1-0.6B [17]", "0.6B"), ("oracle_qwen3emb_4b", "Qwen3-Embedding-4B [16]", "4B")]
rows = []
for d_, n, sz in TX:
    rr_ = json.load(open(f"runs_v7/dinov2_s/{d_}/results.json"))
    rows.append([n, sz] + [f2(rr_[s]["all"]["top1"]) for s in ("val", "test_id", "test_lang", "test_cam")])
table("Table 9.", "Frozen text encoders: oracle top-1 with DINOv2-small, 348 scenes, seed 0 (per-token last-layer features in "
      "all cases). The T5 oracle's 3-seed val mean is .69.",
      ["Text encoder", "Params", "val", "test_id", "test_lang", "test_cam"], rows, [2.2, 0.7, 0.7, 0.7, 0.8, 0.8])
para(
    "Because the language side is not our hypothesis, we fixed the text encoder after one comparison on the oracle "
    "(Table 9). None of the recent embedding models beats T5-base on validation (the 4B model ties T5's 3-seed mean of .69), "
    "so we kept T5. The newer models do read held-out phrasings better (up to .55 vs .42 on test_lang), which suggests that "
    "the direct classifier's lead on test_lang at 348 scenes reflects the scorer's text side rather than the world model.")

h2("7.5  Scorer capacity and loss")
SV = [("oracle", "Original: 3.5M, pairwise BCE (kept)"), ("oracle_list", "+ listwise ranking loss over each decision"),
      ("oracle_big", "Larger: width 384, 8 layers, 14.8M")]
rows = []
for d_, n in SV:
    rr_ = json.load(open(f"runs_v7/dinov2_s/{d_}/results.json"))
    rows.append([n, f2(rr_["val"]["all"]["top1"]), f2(rr_["test_id"]["all"]["top1"]), f2(rr_["test_id"]["two_step"]["top1"]),
                 f2(rr_["test_lang"]["all"]["top1"]), f2(rr_["test_cam"]["all"]["top1"])])
table("Table 10.", "Scorer variants: oracle top-1, DINOv2-small, 348 scenes, seed 0.",
      ["Scorer", "val", "test_id", "test_id two-step", "test_lang", "test_cam"], rows, [2.6, 0.6, 0.65, 1.0, 0.7, 0.7])
para(
    "Since the oracle bounds the JEPA, we tried to raise it (Table 10). A softmax ranking loss over each decision's 64 "
    "candidates, added to the pairwise loss, helps on two-step instructions and new phrasings but overfits the ~900 solvable "
    "training decisions within about 8k steps. A scorer four times larger ties on test_id and is worse elsewhere. Scorer "
    "capacity is therefore not the limit.")

h2("7.6  Where the predictor fails")
ro = {"single": (0.584, 0.007), "step1": (0.559, 0.007), "step2": (0.615, 0.010), "roll": (0.567, 0.010)}
para(
    "We measured the predictor's feature error relative to a copy-the-input baseline (1.0 = predicting no change) on "
    "test_id, over three seeds: single actions .58 ± .01, the first step of a plan .56, the second step from the true "
    "intermediate frame .62, and the two-step rollout from its own prediction .57. Rolling out on its own prediction is no "
    "worse than one step, so **errors do not compound**; training on its own rollouts appears to work. Instead, the predictor "
    "is uniformly blurry: on every step its squared error is still about 58% of that of predicting no change, so it explains "
    "only about 42% of the true change in feature space. The JEPA still falls "
    f"further below the oracle on two-step instructions ({sd(s2['a'] - g(SEEDS3, 'oracle', P5, 'two')['top1'])} pooled, "
    f"three seeds) than on one-step ones ({sd(s1['a'] - g(SEEDS3, 'oracle', P5, 'one')['top1'])}). Since the rollout error "
    "is no larger, two-step outcomes seem to demand finer detail from the prediction, for example whether the second object "
    "ended up inside the drawer or only next to it. Single-step accuracy, not error accumulation, is the predictor's "
    "bottleneck.")

h2("7.7  Where the scorer fails")
para(
    "Even with the true final frame, the scorer picks a successful candidate in .81 of training decisions, .73 of val and "
    ".57 of test_id (seed 0). Its mistakes are not near-misses: the end frame of a wrong pick is typically 0.88–0.93 times "
    "the median pairwise distance away from the nearest successful end frame in feature space. Nor are they label noise: "
    "on test_id, only 1 of 373 near-identical end-frame pairs has conflicting labels. In 90–94% of wrong picks, the chosen "
    "outcome satisfies a different instruction of the same scene, typically a confusion of referring expressions (“the "
    "second red domino from the left”, “the heavier ball”), only half of a compound instruction, the wrong destination, or "
    "a subtle rotation. The scorer learns to ground language in image patches from only a few hundred scenes, with image and "
    "text features that were never trained together; this, rather than its size or the predictor, sets the ceiling.")

# ================================================================= 8 Discussion
h1("8  Discussion")
table("Table 11.", "Status of the four hypotheses at the end of the project.",
      ["Hypothesis", "Midterm (1 cube, pushes)", "v7 (final)"],
      [["H1 JEPA beats direct in distribution", "Supported (.74 vs .55)", f"Supported ({sd(mid_p5['diff'])} pooled, {PP(mid_p5['p'])}; test_id alone {sd(mid_id['diff'])}, {PP(mid_id['p'])}, and {sd(s_id['diff'])}, {PP(s_id['p'])}, over 3 seeds at 348)"],
       ["H2 Gain largest on multi-step plans", "Supported (+.25 on two-push)", f"Partly: ahead on two-step ({sd(m2['diff'])}), but not clearly more than on one-step ({sd(m1['diff'])})"],
       ["H3 Better under distribution shift", "Not supported (position shift)", "Supported for scene shifts (pooled); no lead under a new camera"],
       ["H4 Needs less labelled data", "Not shown", "Inconclusive (v5, one seed: ahead by .02 on test_id with 25% labels)"]],
      [2.0, 1.9, 2.8], size=8.5)
para(
    "**Why the world model helps.** Both methods see the same image, but only one is made to use it. The predictor is trained to "
    "reproduce how the scene changes, and the scorer then judges the predicted scene, so the JEPA's decision has to pass through the "
    "image. The direct classifier is trained only on success labels, and the instruction and action parameters alone already explain many of "
    "them: a pick-and-place action states where the object will be released. It found that shortcut and stopped there. This is an "
    "argument for world models that top-1 on a single test set does not show.")
para(
    "**Why the midterm was clearer.** The midterm's four goal regions were easy to score (oracle .97), and two pushes of one cube were hard to "
    "foresee from the action parameters, so prediction decided the outcome. On v6 and v7 the reverse holds: 22 goal types are hard to "
    "read from image patches, which lowers the oracle, and most actions reveal their intended result. The JEPA "
    "was close to its own oracle on v6 (.53 vs .55); it lost because that oracle was low. We did not run the wrong-image control on v5 or v6.")

para(
    "**Limitations.** Evaluation is offline ranking of pre-simulated candidates; we do not re-plan in closed loop. Candidates "
    "come from a scripted sampler with access to exact object poses, and about half of the two-step training decisions have no working plan. "
    "The main 706-scene comparison uses one seed, and the balanced sampler and the scene-wide test were introduced after we had seen test results, although "
    "neither used test labels for training or model selection. The two-step ordering depends on the training mix. Our compound instructions are judged on the final state, "
    "so doing the two parts in the wrong order also counts. A stronger direct classifier, forced to use the image, might close part of the gap. Validation (42 scenes) is "
    "small, so differences of a few points between configurations are within noise.")

# ================================================================= 9 Conclusion
h1("9  Conclusion and Future Work")
para(
    "On a benchmark of language-guided manipulation with single actions and two-step plans, a small JEPA world model on "
    "frozen DINOv2 features selects successful actions more often than a size-matched direct classifier, on two-step as well as one-step "
    "instructions and under changes to objects, physics and scene layout. The reason is visible in a simple control: the JEPA bases its choice on the scene, "
    "while the direct classifier scores the same with the wrong image. Its lead is largest when guessing from the actions is made harder, and it "
    "disappears under a new camera. The remaining gap to the oracle is split between a "
    "blurry predictor and a scorer that grounds language weakly. The most promising next steps are (1) training pools with "
    "equally plausible wrong plans and a guaranteed share of working ones; (2) a vision-language-aligned scorer (e.g. on SigLIP-style features); (3) a "
    "sharper predictor, e.g. pretrained on large-scale robot video as in RoboJEPA and fine-tuned on our actions; and (4) more seeds, more two-step "
    "test decisions, and closed-loop evaluation with re-planning after each step.")

para("**Reproducibility.** Code and data generators: github.com/humanwhoexplores/RoboJEPA (branch wm/midterm-jepa-vs-direct): "
     "gen_v7 (data), robojepa/v7/exp.py (models and training), scripts/v7 (pipelines and the statistics in this report). The "
     "simulator must be MuJoCo 3.3.0; under 3.3.7 the v6 arm does not follow its commands.", size=9.5, before=6)

# ================================================================= References
h1("References")
REFS = [
    "M. Assran et al., “Self-supervised learning from images with a joint-embedding predictive architecture,” in Proc. CVPR, 2023.",
    "M. Assran et al., “V-JEPA 2: Self-supervised video models enable understanding, prediction and planning,” arXiv:2506.09985, 2025.",
    "G. Zhou et al., “DINO-WM: World models on pre-trained visual features enable zero-shot planning,” arXiv:2411.04983, 2024.",
    "M. Oquab et al., “DINOv2: Learning robust visual features without supervision,” TMLR, 2024.",
    "N. Reimers and I. Gurevych, “Sentence-BERT: Sentence embeddings using Siamese BERT-networks,” in Proc. EMNLP, 2019.",
    "Meta FAIR, “RoboJEPA: Action-conditioned latent world models for robot planning,” arXiv:2610.10515, 2026.",
    "Y. Zhu et al., “robosuite: A modular simulation framework and benchmark for robot learning,” arXiv:2009.12293, 2020.",
    "E. Todorov, T. Erez, and Y. Tassa, “MuJoCo: A physics engine for model-based control,” in Proc. IROS, 2012.",
    "A. Paszke et al., “PyTorch: An imperative style, high-performance deep learning library,” in Proc. NeurIPS, 2019.",
    "A. Brohan et al., “RT-2: Vision-language-action models transfer web knowledge to robotic control,” arXiv:2307.15818, 2023.",
    "M. J. Kim et al., “OpenVLA: An open-source vision-language-action model,” arXiv:2406.09246, 2024.",
    "Meta FAIR, “V-JEPA 2.1: Unlocking dense features in video self-supervised learning,” arXiv:2603.14482, 2026.",
    "B. Terver, T.-Y. Yang, J. Ponce, A. Bardes, and Y. LeCun, “What drives success in physical planning with joint-embedding predictive world models?” arXiv:2512.24497, 2025.",
    "C. Raffel et al., “Exploring the limits of transfer learning with a unified text-to-text transformer,” JMLR, 21(140), 2020.",
    "O. Siméoni et al., “DINOv3,” arXiv:2508.10104, 2025.",
    "Y. Zhang et al., “Qwen3 Embedding: Advancing text embedding and reranking through foundation models,” arXiv:2506.05176, 2025.",
    "Microsoft, “Harrier-OSS-v1,” model card, huggingface.co/microsoft/harrier-oss-v1-0.6b, 2026.",
]
for i, rf in enumerate(REFS, 1):
    p = para(f"[{i}] {rf}", WD_ALIGN_PARAGRAPH.LEFT, 9, 1)
    p.paragraph_format.left_indent = Inches(0.3); p.paragraph_format.first_line_indent = Inches(-0.3)

out = "docs/CSE590_Final_Report.docx"
doc.save(out)
print("saved", out, "main run:", MAIN)
