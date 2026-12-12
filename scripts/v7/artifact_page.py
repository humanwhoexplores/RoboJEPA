"""Results artifact: the midterm part of docs/final/artifact/src/index_before.html + all v7 results.
-> docs/final/artifact/site/index.html and site/img/*. Run scripts/v7/artifact_stats.py first."""
import base64, html, json, os, re, shutil
SRC, SITE = "docs/final/artifact/src", "docs/final/artifact/site"
A = json.load(open("runs_v7/analysis/artifact_stats.json"))
S = json.load(open("runs_v7/analysis/report_stats.json"))
N, OLD, S3, F = A["bal"], A["orig"], A["s348"], A["fair"]
R5 = "test_id+obj+phys+family+pos"
f2 = lambda x: (f"{x:.2f}".replace("0.", ".", 1) if x >= 0 else "−" + f"{-x:.2f}".replace("0.", ".", 1))
sg = lambda x: ("+" if round(x, 2) >= 0 else "−") + f"{abs(x):.2f}".replace("0.", ".", 1)
ci = lambda c: f"[{sg(c[0])}, {sg(c[1])}]"
pv = lambda p: "&lt; .001" if p < .001 else ("&gt; .99" if p > .99 else f"{p:.3f}".replace("0.", ".", 1))
pe = lambda p: "p &lt; .001" if p < .001 else f"p = {pv(p)}"
pl = lambda p: "p < .001" if p < .001 else f"p = {p:.3f}".replace("0.", ".", 1)
esc = lambda s: html.escape(s, quote=True)
J, D, O, X = "var(--jepa)", "var(--direct)", "var(--oracle)", "var(--random)"
NAME = {"val": "Validation", "test_id": "In distribution", "test_obj": "New objects", "test_phys": "New physics", "test_family": "New families",
        "test_pos": "New positions", "test_lang": "New phrasings", "test_cam": "New camera", "P5": "Pooled (5 splits)", "all": "All 7 test splits"}
SPL = ["test_id", "test_obj", "test_phys", "test_family", "test_pos", "test_lang", "test_cam"]
out, nf, nt = [], [8], [3]
w = out.append


def tag(n, text="", **a):
    return f"<{n} " + " ".join(f'{k.rstrip("_").replace("_", "-")}="{esc(str(v))}"' for k, v in a.items()) + f">{text}</{n}>"


def rect(x, y, ww, h, fill, tip, **k):
    return tag("rect", x=round(x, 1), y=round(y, 1), width=round(ww, 1), height=round(max(h, 0), 1), rx=3, style=f"fill:{fill}", class_="mark", tabindex=0, data_tip=esc(tip), **k)


def line(x1, y1, x2, y2, cls="grid", **k):
    return tag("line", x1=round(x1, 1), y1=round(y1, 1), x2=round(x2, 1), y2=round(y2, 1), class_=cls, **k)


def dot(x, y, r, c, tip, fill=None):
    return tag("circle", cx=round(x, 1), cy=round(y, 1), r=r, style=f"fill:{fill or c};stroke:{c};stroke-width:2", class_="mark", tabindex=0, data_tip=esc(tip))


def text(x, y, t, anchor="middle", cls=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" class="{cls}">{t}</text>'


def svg(W, H, body, label):
    return f'<div class="wide"><svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(label)}">{body}</svg></div>'


def yaxis(x0, x1, y, lo, hi, step=.2):
    b, v = "", lo
    while v <= hi + 1e-9:
        b += line(x0, y(v), x1, y(v)) + text(x0 - 8, y(v) + 4, f2(v) if v else "0", "end"); v = round(v + step, 2)
    return b


def legend(items):
    return '<div class="legend">' + "".join(f'<span><i style="{st}"></i>{n}</span>' for n, st in items) + "</div>"


def fig(body, cap, panel=True):
    nf[0] += 1
    return f'<figure>{"<div class=panel style=display:grid;gap:10px>" + body + "</div>" if panel else body}<figcaption><b>Fig. {nf[0]}</b>{cap}</figcaption></figure>'


def tbl(head, rows, cap, bold=(), group=(), left=()):
    nt[0] += 1
    la = lambda i: ' style="text-align:left;white-space:normal"' if i in left else ""
    b = ""
    for i, r in enumerate(rows):
        if i in group:
            b += f'<tr><td colspan="{len(head)}" style="background:var(--tint);font-weight:600">{r[0]}</td></tr>'
        else:
            b += "<tr>" + "".join(f'<td{" class=win" if i in bold else ""}{la(j)}>{c}</td>' for j, c in enumerate(r)) + "</tr>"
    h = "".join(f"<th{la(j)}>{c}</th>" for j, c in enumerate(head))
    return f'<figure><div class="tbl-wrap"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div><figcaption><b>Table {nt[0]}</b>{cap}</figcaption></figure>'


def sec(eyebrow, title, body, id=""):
    return f'<section{f" id={id}" if id else ""}><div class="sec-head"><div class="eyebrow">{eyebrow}</div><h2>{title}</h2></div>{body}</section>'


def part(n, id, title, sub):
    return f'<div class="part" id="{id}"><div class="eyebrow">Part {n}</div><h2>{title}</h2><p class="muted">{sub}</p></div>'


prose = lambda s: f'<div class="prose">{s}</div>'
cj = lambda x: f'<b class="c-jepa">{x}</b>'
cd = lambda x: f'<b class="c-direct">{x}</b>'
t = lambda c, m: c[m]["top1"]
dif = lambda c: f"{sg(c['diff'])} {ci(c['ci'])}"
V = lambda c, p, a, tx: f'<div class="verdict"><span class="pill {c}">{p}</span><div><p>{a}</p><p>{tx}</p></div></div>'
sq = lambda c: f"background:{c}"
DOTS, DASH = "background:none;border-top:2px dotted var(--muted);border-radius:0;height:0", "background:none;border-top:2px dashed var(--muted);border-radius:0;height:0"
HOL = "border:2px solid var(--muted);border-radius:50%"
P, P1, P2, AL, ID, CAM, LAN = N["P5|all"], N["P5|one"], N["P5|two"], N["all|all"], N["test_id|all"], N["test_cam|all"], N["test_lang|all"]
own, scn = (lambda st: F[f"bal|own|P5|{st}"]), (lambda st: F[f"bal|scene|P5|{st}"])

# ================================================================ images
shutil.rmtree(SITE, ignore_errors=True); os.makedirs(f"{SITE}/img")
EX = json.load(open("docs/final/examples/examples.json"))
for k in EX:
    for s in ("start", "mid", "final"):
        shutil.copy(f"docs/final/examples/{k}_{s}.jpg", f"{SITE}/img/{k}_{s}.jpg")
fams = json.load(open(f"{SRC}/media.json"))["fams"]
for f in fams:
    for j, u in enumerate(f["imgs"][:2]):
        open(f"{SITE}/img/fam_{f['name']}_{j}.jpg", "wb").write(base64.b64decode(u.split(",", 1)[1]))

# ================================================================ Part 2: dataset
w(part(2, "dataset", "The v7 dataset", "Single actions and two-step plans compete in one pool of 64 candidates."))
FD = {"blocks": "blocks, coloured zones, sometimes a low wall", "stacking": "objects to stack and unstack", "containers": "trays, bins, a bowl, a platform",
      "rolling": "balls and a ramp", "chain": "rows of dominoes", "tools": "a drawer cabinet or a lidded box, and a hammer"}
w(sec("Dataset · Scenes", "A Panda arm, six scene families, 14 kinds of action", prose(
    "<p>Midterm scenes had one cube. v7 scenes usually have 3–6 objects (2–10, plus dominoes): seven block shapes, balls, and household items (can, bottle, milk carton, cereal box, bread, lemon, hammer). Around them are coloured zones and fixtures such as trays, a ramp, a drawer cabinet or a lidded box.</p>"
    "<p>Each object's mass, friction and bounce are <b>hidden from the models</b>. In 22% of scenes two objects look alike and differ only in mass or friction.</p>"
    "<p>The arm has 14 scripted actions: push, pull, sweep, poke, topple, place, drop, stack, unstack, twist, stand up, open or close the drawer, open or close the lid, and toss. Models see an action as 27 numbers: its type (one of 14) and 13 parameters such as grasp point, release point, angle, gripper opening and speed.</p>")
    + fig('<div class="gal6">' + "".join(f'<div class="fam"><img src="img/fam_{f["name"]}_0.jpg" alt="{f["name"]} scene" loading="lazy"><img src="img/fam_{f["name"]}_1.jpg" alt="{f["name"]} scene" loading="lazy"><b>{f["name"]}</b><span>{FD.get(f["name"], "")}</span></div>' for f in fams) + "</div>",
          "The six scene families, two training scenes each.")
    + '<div class="kpis"><div class="kpi"><b>958</b><span>scenes (706 train, 42 val, 210 test)</span></div><div class="kpi"><b>3,832</b><span>decisions, four per scene</span></div><div class="kpi"><b>44%</b><span>of decisions need two steps</span></div><div class="kpi"><b>245,248</b><span>candidates, all simulated</span></div></div>'))

i1 = "".join(f'<i class="{"aim" if i < 16 else "rnd"}"></i>' for i in range(32))
i2 = "".join(f'<i class="{"aim" if i % 8 < 6 else "rnd"}" style="box-shadow:inset 4px 0 0 var(--{"oracle" if i // 8 < 3 else "direct2"})"></i>' for i in range(32))
pool = ('<div class="pool"><div class="pool-col"><div class="pool-h">32 single actions</div><div class="pool-grid">' + i1 + '</div></div><div class="pool-col"><div class="pool-h">32 plans: 4 first steps (rows) × 8 second steps</div><div class="pool-grid plans">' + i2 + '</div></div></div>'
        + legend([("aimed at the instruction", sq(J)), ("random", sq(X) + ";opacity:.55"), ("first step achieved the first part", sq(O)), ("first step failed or random", sq("var(--direct2)"))]))
CAPK = {"drawer": ("open drawer", "drop in"), "clear": ("unstack", "stack"), "tower": ("place", "stack"), "compound": ("place", "drop"), "lid": ("open lid", "drop in")}
ex = '<div class="ex-grid">' + "".join(
    f'<div class="ex"><div class="t">“{EX[k]["text"]}”</div><div class="ex-imgs">' + "".join(f'<div><img src="img/{k}_{s}.jpg" alt="{c}" loading="lazy">{c}</div>' for s, c in (("start", "start"), ("mid", "1 · " + CAPK[k][0]), ("final", "2 · " + CAPK[k][1]))) + "</div></div>"
    for k in ("drawer", "clear", "tower", "compound")) + "</div>"
w(sec("Dataset · Candidates", "Each decision: one instruction, 64 candidates, half of them plans", prose(
    "<p>A <b>decision</b> is a start image, an instruction and 64 candidates: <b>32 single actions and 32 two-step plans</b>. Every candidate is run in the simulator, and a rule checks whether the final state satisfies the instruction. Models never see these outcomes at test time.</p>"
    "<p><b>Aimed</b> candidates are built to reach the instruction's target, with 3 cm of noise, like the output of a decent proposal policy. <b>Random</b> ones ignore the instruction. When too few aimed actions are feasible, random ones fill the gap.</p>")
    + fig(pool, "Target mix for a two-step instruction. One-step instructions get 24 aimed + 8 random single actions; their plans have 2 aimed + 2 random first steps and 4 aimed + 4 random second steps.")
    + fig(ex, "Successful two-step plans: start, after step 1, after step 2.", panel=False)
    + tbl(["Instruction kind", "Example", "Decisions", "Solvable", "Plans that work"], [
        ["One-step", "“get the hexagon block into the blue zone”", "2,162", "80%", "29%"],
        ["Compound (A, then B)", "“first move the can to the blue area, then get the lemon into the red zone”", "818", "54%", "18%"],
        ["Tower", "“get the can onto the bar, then put the milk carton on top of the can”", "591", "41%", "19%"],
        ["Clear, then stack", "“stack the cereal box on the cylinder” (something is already on it)", "156", "77%", "46%"],
        ["Open drawer, put in", "“the can should end up in the drawer” (it is closed)", "59", "61%", "12%"],
        ["Open lid, put in", "“the cube should end up in the lidded box” (it is closed)", "46", "63%", "15%"]],
        "Instruction kinds over all 3,832 decisions. Solvable: at least one of the 64 candidates works. Single actions work 32% of the time on one-step instructions and 0.3% on two-step ones, so a model has to pick a plan for those.", left=(1,))))
w(sec("Dataset · Splits", "Six test sets that each change one thing", tbl(["Split", "What changes", "Scenes", "Decisions", "Solvable", "Solvable two-step"], [
    ["Training", "–", 706, "2,824", "1,870", 617], ["Validation", "–", 42, 168, 128, 49], ["In distribution", "nothing", 42, 168, 115, 38],
    ["New objects", "new shape–colour pairs", 31, 124, 85, 30], ["New physics", "an object with extreme mass or friction", 30, 120, 87, 30], ["New families", "a container at the foot of the ramp", 25, 100, 82, 33],
    ["New positions", "an object starts in an unseen table region", 28, 112, 82, 30], ["New phrasings", "new words and sentence forms", 22, 88, 62, 20], ["New camera", "unseen camera angles", 32, 128, 92, 26]],
    "No scene appears in two splits. The seven test splits hold 605 solvable decisions; unsolvable ones are left out of every score.", left=(1,))))
share = '<div class="hbars">' + "".join(f'<div class="hbar" style="grid-template-columns:150px minmax(0,1fr) 52px"><span>{n}</span><div><div class="b" style="width:{v}%;background:{c}"></div></div><span class="n">{v}%</span></div>' for n, v, c in (("Original training", 0.9, X), ("Balanced training", 50, J))) + "</div>"
w(sec("Dataset · Balancing", "We fixed a training imbalance: two-step examples were only 0.9%", prose(
    "<p>Each scene has about 194 labelled goals, mostly simple ones such as “next to”. Sampling evenly from all of them left two-step instructions at 0.9% of the positive training examples. We fixed this without simulating anything new:</p>"
    "<ul><li><b>More two-step instructions.</b> We relabelled existing training rollouts with 9,940 new ones (9,846 compounds, 94 towers). “A, then B” holds exactly when both parts hold; we checked this on 138,496 stored labels with no mismatch.</li>"
    "<li><b>Balanced batches.</b> Half two-step, a quarter one-step, a quarter the original mix. In the first three quarters every success is paired with a failure for the same instruction, and many failures are half right.</li>"
    "<li><b>Same for both methods.</b> The JEPA's scorer and the direct classifier use it. The predictor needs no labels.</li></ul>"
    "<p>We made this change after seeing test results. Validation and test sets did not change, and <a href=\"#ab-mix\">results before balancing</a> are in Part 5.</p>")
    + fig(share, "Share of positive training examples that are two-step instructions.")
    + tbl(["Check on the 706 training scenes", "Result", "Verdict"], [
        ["Single actions vs plans per decision", "32 / 32", '<span class="st done">good</span>'],
        ["Scenes shared between train, val and test", "0", '<span class="st done">good</span>'],
        ["Duplicate or invalid candidates", "0", '<span class="st done">good</span>'],
        ["Compound labels that disagree with their parts", "0 of 138,496", '<span class="st done">good</span>'],
        ["Two-step share of positive training examples", "0.9% → 50%", '<span class="st done">fixed</span>'],
        ["Plans that work, in solvable two-step decisions", "39%", '<span class="st run">below 50% target</span>'],
        ["Two-step decisions with no working candidate", "50%", '<span class="st run">weak</span>'],
        ["Candidates that can be guessed without the image", "yes", '<span class="st run">measured below</span>']], "Dataset audit.")))

# ================================================================ Part 3: method
w(part(3, "method", "The two methods", "Same inputs, same frozen encoders, matched size. Only the JEPA predicts what will happen."))
node = lambda a, b="", c="": f'<span class="node {c}"><span>{a}</span>{f"<small>{b}</small>" if b else ""}</span>'
ar = '<span class="arrow">→</span>'
lanes = ('<div class="lanes"><div class="lane jepa"><div class="lane-name">JEPA<small>predict, then score</small></div><div class="flow">' + node("start image", "DINOv2 → z₀", "frozen") + ar + node("Predictor", "+ action 1 → ẑ₁", "learn") + ar + node("Predictor", "+ action 2 → ẑ₂", "learn") + ar + node("Scorer", "z₀, ẑ₂, instruction", "learn") + ar + node("p(success)")
         + '</div></div><div class="lane direct"><div class="lane-name">Direct<small>score at once</small></div><div class="flow">' + node("start image", "DINOv2 → z₀", "frozen") + ar + node("Direct classifier", "z₀, action 1, action 2, instruction", "learn") + ar + node("p(success)")
         + '</div></div><div class="lane oracle"><div class="lane-name">Oracle<small>ceiling for the JEPA</small></div><div class="flow">' + node("true final image", "from the simulator", "frozen") + ar + node("Scorer", "z₀, true z₂, instruction", "learn") + ar + node("p(success)") + '</div></div></div>'
         '<div class="key"><span><i style="background:var(--tint)"></i>frozen or given</span><span><i style="border:1.5px solid var(--ink-2)"></i>trained by us</span></div>')
w(sec("Method · Models", "The JEPA rolls forward one action at a time", fig(lanes, "How each model scores one two-step plan. For a single action the JEPA applies its predictor once, and the direct classifier gets a learned “no second action” token. The highest-scoring of the 64 candidates is chosen.")
    + tbl(["Network", "Input", "Layers × width", "Output", "Loss", "Params"], [
        ['<span class="c-jepa">Predictor</span>', "action + 256 image patches (action also added to each patch)", "6 × 256", "change in every patch", "squared error", "5.07M"],
        ['<span style="color:var(--oracle)">Scorer</span>', "read-out token + instruction + 256 start + 256 final patches", "4 × 256", "p(success)", "cross-entropy", "3.54M"],
        ['<span class="c-direct">Direct classifier</span>', "read-out token + 2 actions + instruction + 256 start patches", "10 × 256", "p(success)", "cross-entropy", "8.35M"]],
        "The trained networks. All are transformers with 8 heads. The JEPA uses the first two (8.61M in total).", left=(1,))
    + '<dl class="facts panel"><dt>Image encoder</dt><dd>DINOv2-small, frozen (22M): a 16 × 16 grid of 384-number patch features</dd><dt>Text encoder</dt><dd>T5-base encoder, frozen: up to 64 tokens of 768 numbers</dd>'
      "<dt>Predictor training</dt><dd>Predicts true next-frame features; no labels or instructions. Four equally weighted terms: single actions, plan step 1, plan step 2 from the true middle frame, and the full two-step rollout from its own prediction.</dd>"
      "<dt>JEPA, frozen scorer</dt><dd>The scorer is trained on true final frames only, then applied to predicted ones.</dd>"
      "<dt>JEPA, fine-tuned</dt><dd>The scorer then trains 5k more steps on predicted frames, with the predictor frozen. <b>This is our main JEPA.</b></dd>"
      "<dt>Optimization</dt><dd>AdamW, one-cycle schedule, weight decay 0.05, bf16. 20k steps at learning rate 3e-4 (fine-tuning: 5k at 1e-4). Batch 256; predictor 64. Four paraphrases per training instruction.</dd>"
      "<dt>Checkpoint</dt><dd>Best validation selection success, checked every 1k steps (fine-tuning: 500)</dd></dl>"))
w(sec("Method · Evaluation", "How we measure and compare", '<dl class="facts panel">'
    "<dt>Selection success</dt><dd>Over solvable decisions, the share where the top-ranked candidate really works.</dd>"
    "<dt>Random</dt><dd>A uniform pick from the 64.</dd><dt>Proposal</dt><dd>A random pick among the aimed candidates. It is told which ones are aimed; the models are not.</dd>"
    "<dt>Oracle</dt><dd>The scorer on true final images: what the JEPA would score with a perfect predictor and the same scorer.</dd>"
    "<dt>Pooled (5 splits)</dt><dd>In distribution plus new objects, physics, families and positions (451 decisions: 290 one-step, 161 two-step). It leaves out the two splits that change the input itself, <b>new phrasings and new camera, where the JEPA does not lead</b>. We report all seven splits too.</dd>"
    "<dt>Statistics</dt><dd>Results are averaged over seeds for each decision, then compared with a paired Wilcoxon test. Intervals are 95% bootstrap over decisions. p-values are not corrected for multiple comparisons.</dd></dl>"))

# ================================================================ Part 4: results
w(part(4, "results", "Main results", "706 training scenes, balanced training, DINOv2-small. Averages of two seeds unless marked otherwise."))
W, H, L, T, B = 980, 320, 44, 16, 270
y = lambda v: B - v / .9 * (B - T)
b = yaxis(L, W, y, 0, .8); gw = (W - L) / 7
for i, s in enumerate(SPL):
    c_, cx = N[f"{s}|all"], L + gw * (i + .5)
    for k, (m, n, c) in enumerate((("ft", "JEPA", J), ("direct", "Direct", D), ("oracle", "Oracle", O))):
        q = c_[m]; x = cx + (k - 1.5) * 34 + 1
        b += rect(x, y(q["top1"]), 32, B - y(q["top1"]), c, f"{NAME[s]}, {n}: {f2(q['top1'])} (seeds {f2(q['seeds'][0])} and {f2(q['seeds'][1])}; 95% interval {f2(q['ci'][0])} to {f2(q['ci'][1])})")
        b += line(x + 16, y(q["ci"][0]), x + 16, y(q["ci"][1]), "err") + text(x + 16, B - 7, f'<tspan style="fill:#fff;font-weight:600">{f2(q["top1"])}</tspan>')
    for key, dash in (("proposal", "6 3"), ("random", "2 3")):
        b += line(cx - 56, y(c_[key]), cx + 56, y(c_[key]), "axis", stroke_dasharray=dash)
    b += text(cx, B + 20, NAME[s], cls="dl") + text(cx, B + 36, f"n = {c_['n']}")
b += line(L, B, W, B, "axis")
rows = []
for s in ["val"] + SPL + ["P5", "all"]:
    c_ = N[f"{s}|all"]
    rows.append([NAME[s], c_["n"], f2(c_["random"]), f2(c_["proposal"]), cd(f2(t(c_, "direct"))), f2(t(c_, "pred")), cj(f2(t(c_, "ft"))), f2(t(c_, "oracle")), dif(c_), pv(c_["p"])])
w(sec("Results · By test set", "The JEPA leads when the scene changes, but not with a new camera or wording",
    fig(legend([("JEPA", sq(J)), ("Direct", sq(D)), ("Oracle", sq(O)), ("Proposal", DASH), ("Random", DOTS)]) + svg(W, H, b, "Selection success per test split"), "Selection success per test set. Thin lines: 95% intervals.")
    + tbl(["Test set", "n", "Random", "Proposal", "Direct", "JEPA, frozen scorer", "JEPA", "Oracle", "JEPA − direct [95%]", "p"], rows, "Main comparison.", bold=(8, 9))
    + prose(f"<ul><li><b>Pooled over five test sets, the JEPA leads {f2(t(P, 'ft'))} to {f2(t(P, 'direct'))}</b> ({pe(P['p'])}). Both seeds agree.</li>"
        f"<li><b>In distribution alone, it isn't significant:</b> {f2(t(ID, 'ft'))} vs {f2(t(ID, 'direct'))} ({pe(ID['p'])}). On the second seed the two tie.</li>"
        f"<li><b>New families is the only single test set with a significant lead</b> ({sg(N['test_family|all']['diff'])}, {pe(N['test_family|all']['p'])}). The sets are small.</li>"
        f"<li><b>The new camera is the weak spot:</b> {f2(t(CAM, 'ft'))} vs {f2(t(CAM, 'direct'))} ({pe(CAM['p'])}), below even the proposal baseline. The oracle stays at {f2(t(CAM, 'oracle'))}, so the predictor is the likely cause.</li>"
        f"<li><b>New phrasings: a tie</b> at {f2(t(LAN, 'ft'))}. Even the oracle only reaches {f2(t(LAN, 'oracle'))}, so there the language side is the limit.</li></ul>")
    + prose("<h3>Do the seeds agree?</h3>")
    + tbl(["", "Seed 0: JEPA / direct", "p", "Seed 1: JEPA / direct", "p", "Mean difference", "p"],
        [[n] + sum([[f"{cj(f2(c_['ft']['seeds'][j]))} / {cd(f2(c_['direct']['seeds'][j]))}", pv(c_["seed_p"][j][1])] for j in (0, 1)], []) + [sg(c_["diff"]), pv(c_["p"])]
         for n, c_ in (("Pooled", P), ("Pooled, one-step", P1), ("Pooled, two-step", P2), ("In distribution", ID), ("New phrasings", LAN), ("New camera", CAM), ("All 7 test splits", AL))],
        "Each seed retrains all networks. Seed 1 gives smaller leads, mainly because its direct classifier is better.")))

# one vs two
W, RH, T = 980, 30, 36; RO = SPL + ["P5", "all"]; H = T + RH * len(RO) + 36; b = ""
for p, st in enumerate(("one", "two")):
    x0, x1 = 140 + p * 425, 530 + p * 425 + (25 if p else 0)
    xs = lambda v: x0 + (max(-.6, min(.6, v)) + .6) / 1.2 * (x1 - x0)
    b += text(x0, 16, ("One" if st == "one" else "Two") + "-step instructions", "start", "ttl")
    for v in (-.5, -.25, 0, .25, .5):
        b += line(xs(v), T - 8, xs(v), H - 30, "axis" if v == 0 else "grid") + text(xs(v), H - 12, "0" if v == 0 else sg(v))
    for i, s in enumerate(RO):
        q, yy = N[f"{s}|{st}"], T + RH * (i + .5)
        if p == 0: b += text(132, yy + 4, NAME[s], "end", "dl")
        b += line(xs(q["ci"][0]), yy, xs(q["ci"][1]), yy, "", style=f"stroke:{J};stroke-width:2")
        b += dot(xs(q["diff"]), yy, 5.5, J, f"{NAME[s]}, {st}-step (n = {q['n']}): {sg(q['diff'])}, 95% {ci(q['ci'])}, {pl(q['p'])}", J if q["p"] < .05 else "var(--surface)")
rows, grp = [], []
for run, n in ((N, "706 scenes, balanced training, 2 seeds (main result)"), (OLD, "706 scenes, original training mix, 1 seed"), (S3, "348 scenes, original training mix, 3 seeds")):
    grp.append(len(rows)); rows.append([n])
    for g in ("P5", "test_id", "all"):
        for st in ("one", "two"):
            c_ = run[f"{g}|{st}"]
            rows.append([f"{NAME[g]}, {st}-step", c_["n"], f2(c_["proposal"]), cd(f2(t(c_, "direct"))), cj(f2(t(c_, "ft"))), f2(t(c_, "oracle")), dif(c_), pv(c_["p"])])
io, isc = F["bal|own|inter"], F["bal|scene|inter"]
w(sec("Results · One step vs two", "The lead is about the same for one-step and two-step instructions",
    fig(legend([("JEPA minus direct", sq(J) + ";border-radius:50%"), ("hollow: not significant (p ≥ .05)", HOL)]) + svg(W, H, b, "JEPA minus direct, one-step and two-step"), "JEPA minus direct with 95% intervals. Right of zero, the JEPA leads.")
    + tbl(["", "n", "Proposal", "Direct", "JEPA", "Oracle", "JEPA − direct [95%]", "p"], rows, "One-step and two-step results in each setting.", group=grp)
    + prose(f"<ul><li><b>Both leads are modest:</b> two-step {f2(t(P2, 'ft'))} vs {f2(t(P2, 'direct'))} ({pe(P2['p'])}), one-step {f2(t(P1, 'ft'))} vs {f2(t(P1, 'direct'))} ({pe(P1['p'])}).</li>"
        f"<li><b>The extra gain we expected on multi-step plans isn't there.</b> The two-step lead minus the one-step lead is {sg(io['diff'])} {ci(io['ci'])}, so no larger.</li>"
        f"<li><b>The two-step lead is less certain.</b> On seed 1 alone it is {sg(P2['seed_p'][1][0])} ({pe(P2['seed_p'][1][1])}), and over all seven test sets {sg(N['all|two']['diff'])} ({pe(N['all|two']['p'])}).</li>"
        f"<li><b>Against the proposal baseline,</b> the JEPA is far ahead on two-step instructions ({sg(P2['vs_prop']['diff'])} {ci(P2['vs_prop']['ci'])}), but only {sg(P1['vs_prop']['diff'])} {ci(P1['vs_prop']['ci'])} on one-step ones, which could be noise.</li></ul>")))

# scene use
W, H, B, T = 980, 290, 236, 34
y = lambda v: B - v / .8 * (B - T)
b = "<defs>" + "".join(f'<pattern id="h{k}" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="2.5" height="6" style="fill:{c}"/></pattern>' for k, c in (("j", J), ("d", D))) + "</defs>"
for p, (pool_, ttl) in enumerate((("own", "Standard test: 64 candidates"), ("scene", "Harder test: all 256 candidates in the scene"))):
    x0 = 44 + p * 496
    b += yaxis(x0, x0 + 440, y, 0, .8) + text(x0, 16, ttl, "start", "ttl")
    for j, st in enumerate(("one", "two")):
        q, cx = F[f"bal|{pool_}|P5|{st}"], x0 + 115 + j * 215
        for k, (v, n, c, sk) in enumerate(((q["jepa"], "JEPA, right image", J, J), (q["wrong_jepa"], "JEPA, wrong image", "url(#hj)", J), (q["direct"], "Direct, right image", D, D), (q["wrong_direct"], "Direct, wrong image", "url(#hd)", D))):
            x = cx + (k - 2) * 46 + 1
            b += rect(x, y(v), 43, B - y(v), c, f"{n}, {st}-step: {f2(v)}", stroke=sk, stroke_width=1.2) + text(x + 21.5, y(v) - 6, f2(v), cls="val")
        b += line(cx - 96, y(q["random"]), cx + 96, y(q["random"]), "axis", stroke_dasharray="2 3") + text(cx, B + 20, ("One" if st == "one" else "Two") + "-step instructions", cls="dl")
    b += line(x0, B, x0 + 440, B, "axis")
rows = []
for st, n in (("one", "One-step"), ("two", "Two-step"), ("all", "All")):
    for pool_, pn in (("own", "64"), ("scene", "256")):
        q = F[f"bal|{pool_}|P5|{st}"]
        rows.append([f"{n}, {pn} candidates", f2(q["random"]), cd(f2(q["direct"])), f2(q["wrong_direct"]), cj(f2(q["jepa"])), f2(q["wrong_jepa"]), f2(q["oracle"]), dif(q), pv(q["p"])])
rows2 = []
for s in SPL + ["P5", "all"]:
    q = F[f"bal|scene|{s}|all"]
    rows2.append([NAME[s], q["n"], f2(q["random"]), cd(f2(q["direct"])), cj(f2(q["jepa"])), f2(q["oracle"]), dif(q), pv(q["p"])])
oa, sa = own("all"), scn("all")
oc = F["bal|own|test_cam|all"]
w(sec("Results · Does it use the scene?", "The JEPA needs the image; direct scores the same without it", prose(
    f"<p><b>Wrong-image test.</b> We swapped each start image for one from another scene and kept everything else. The JEPA falls from {cj(f2(oa['jepa']))} to {f2(oa['wrong_jepa'])}. Direct does not move ({cd(f2(oa['direct']))} vs {f2(oa['wrong_direct'])}). It has learned to judge whether the actions suit the instruction, for example “open drawer, then drop” for a drawer instruction.</p>"
    f"<p><b>Harder test.</b> That kind of guessing works because most plans were built for their own instruction. So we also rank all 256 candidates in the scene, including plans built for its other instructions, of which only about 1% satisfy a given two-step instruction. The JEPA's lead grows to {f2(sa['jepa'])} vs {f2(sa['direct'])}.</p>")
    + fig(legend([("JEPA", sq(J)), ("JEPA, wrong image", f"border:2px solid {J}"), ("Direct", sq(D)), ("Direct, wrong image", f"border:2px solid {D}"), ("Random", DOTS)]) + svg(W, H, b, "Selection success with the right and wrong image"), "Selection success with the right image (solid) and another scene's image (striped), pooled over five test sets.")
    + tbl(["", "Random", "Direct", "Direct, wrong image", "JEPA", "JEPA, wrong image", "Oracle", "JEPA − direct [95%]", "p"], rows, "Both tests, pooled over five test sets.")
    + tbl(["Harder test, by test set", "n", "Random", "Direct", "JEPA", "Oracle", "JEPA − direct [95%]", "p"], rows2, "All 256 candidates. The JEPA leads significantly on all five scene-based test sets, including in distribution.", bold=(7, 8))
    + prose(f"<p class=\"muted\">We designed the harder test after finding the shortcut, so read it alongside the standard one. Both tests were a separate evaluation run; scores there differ from the main table by up to .02, which shifts borderline p-values (new camera: {pe(CAM['p'])} above, {pe(oc['p'])} here; all seven splits: {pe(AL['p'])} above, {pe(F['bal|own|all|all']['p'])} here).</p>")))

# breakdown
TY = sorted([(k, c_) for k, c_ in A["type"].items() if c_["n"] >= 10], key=lambda kc: -kc[1]["diff"])
TN = {"in_zone": "in a zone", "next_to": "next to", "between": "between", "count_in": "count in container", "lying": "lying down", "touching": "touching", "inside": "inside", "right_of": "right of", "left_of": "left of", "behind": "behind", "on_top": "on top of", "in_front_of": "in front of", "rotated": "rotated"}
W, RH, T = 760, 26, 26; L, Rr = 190, 744; H = T + RH * len(TY) + 26
xs = lambda v: L + v * (Rr - L); b = ""
for v in (0, .25, .5, .75, 1): b += line(xs(v), T - 6, xs(v), H - 22) + text(xs(v), H - 6, f2(v) if 0 < v < 1 else str(int(v)))
for i, (k, c_) in enumerate(TY):
    yy = T + RH * (i + .5); vs = [t(c_, m) for m in ("ft", "direct", "oracle")]
    b += text(L - 12, yy + 4, f"{TN.get(k, k)}  ·  {c_['n']}", "end", "dl") + line(xs(min(vs)), yy, xs(max(vs)), yy, "", style="stroke:var(--line);stroke-width:3")
    for m, n, c in (("oracle", "Oracle", O), ("direct", "Direct", D), ("ft", "JEPA", J)):
        b += dot(xs(t(c_, m)), yy, 5.5, c, f"{n}, {TN.get(k, k)}: {f2(t(c_, m))} (n = {c_['n']})")
KN = {"one": "One-step", "compound": "Compound (A, then B)", "tower": "Tower", "clear": "Clear, then stack", "drawer": "Open drawer, put in", "lid": "Open lid, put in"}
row = lambda n, c_: [n, c_["n"], f2(c_["proposal"]), cd(f2(t(c_, "direct"))), cj(f2(t(c_, "ft"))), f2(t(c_, "oracle")), dif(c_), pv(c_["p"])]
BH = ["n", "Proposal", "Direct", "JEPA", "Oracle", "JEPA − direct [95%]", "p"]
ag = A["agree|P5"]
w(sec("Results · Breakdown", "The JEPA wins on where things end up and loses on rotation",
    fig(legend([("JEPA", sq(J)), ("Direct", sq(D)), ("Oracle", sq(O))]) + svg(W, H, b, "Selection success by goal type"), "One-step instructions by goal type, all seven test sets. The number is how many decisions each type has; types with fewer than 10 are left out. Where dots overlap, the JEPA's is on top.")
    + prose(f"<ul><li><b>JEPA ahead:</b> getting an object into a zone ({sg(A['type']['in_zone']['diff'])}, {pe(A['type']['in_zone']['p'])}), next to something ({sg(A['type']['next_to']['diff'])}) and between two things ({sg(A['type']['between']['diff'])}).</li>"
        f"<li><b>Direct ahead:</b> “rotate in place” ({sg(A['type']['rotated']['diff'])}, {pe(A['type']['rotated']['p'])}). Even the oracle scores {f2(t(A['type']['rotated'], 'oracle'))}, so our scorer misses rotation even in true images, while direct can read it off the action.</li>"
        f"<li><b>Both weak:</b> left, right, behind and in front. The oracle is weak there too.</li>"
        "<li>This breakdown is exploratory. With 13 types tested, only “in a zone” and “rotated” are clearly beyond chance.</li></ul>")
    + tbl(["Instruction kind"] + BH, [row(KN[k], A["kind"][k]) for k in KN], "By instruction kind, all seven test sets. The two-step lead comes from compounds. Drawer and lid have only six decisions each.")
    + tbl(["Scene family"] + BH, [row(k, A["family"][k]) for k in sorted(A["family"], key=lambda k: -A["family"][k]["diff"])], "By scene family, all seven test sets.")
    + fig('<div class="split4">' + "".join(f'<div class="cell"><div class="big" style="color:{c}">{v * 100:.0f}%</div><span>{n}</span></div>' for n, v, c in (("both pick a working candidate", ag["both"], "var(--good)"), ("only the JEPA does", ag["jepa"], J), ("only direct does", ag["direct"], D), ("neither does", ag["none"], "var(--muted)")))
          + '<div class="stackbar">' + "".join(f'<i style="width:{v * 100:.1f}%;background:{c}"></i>' for v, c in ((ag["both"], "var(--good)"), (ag["jepa"], J), (ag["direct"], D), (ag["none"], "var(--muted)"))) + "</div></div>",
          "How often the two methods agree, pooled over five test sets.")
    + tbl(["Pooled (5 splits)", "Top-1", "Top-3", "AUC", "Picks a plan: one-step", "Picks a plan: two-step"], [[n, f2(t(P, m)), f2(P[m]["top3"]), f2(P[m]["auc"]), f"{P1[m]['pick_plan'] * 100:.0f}%", f"{P2[m]['pick_plan'] * 100:.0f}%"] for m, n in (("direct", "Direct"), ("pred", "JEPA, frozen scorer"), ("ft", "JEPA"), ("oracle", "Oracle"))],
        "Other ranking measures. Top-3: a working candidate is in the model's top three. AUC: how well it separates working from failing candidates within a decision.")))

# ================================================================ Part 5: ablations
w(part(5, "ablations", "Ablations", "What changes when we vary one ingredient. Most are single-seed, so gaps under about .05 are not reliable."))
MOD = (("oracle", "Oracle", O), ("ft", "JEPA", J), ("direct", "Direct", D))
M4 = (("oracle", "Oracle"), ("pred", "JEPA, frozen scorer"), ("ft", "JEPA"), ("direct", "Direct"))
W, RH, T = 980, 46, 34; H = T + RH * 3 + 34; b = ""
B0 = lambda m, st: t(OLD[f"P5|{st}"], m)
B1 = lambda m, st: t(N[f"P5|{st}"], m)
for p, st in enumerate(("one", "two")):
    x0 = 90 + p * 460; xs = lambda v: x0 + (v - .4) / .4 * 400
    b += text(x0, 16, ("One" if st == "one" else "Two") + "-step instructions", "start", "ttl")
    for v in (.4, .5, .6, .7, .8): b += line(xs(v), T - 6, xs(v), H - 30) + text(xs(v), H - 12, f2(v))
    for i, (m, n, c) in enumerate(MOD):
        u, v, yy = B0(m, st), B1(m, st), T + RH * (i + .5)
        if p == 0: b += text(x0 - 14, yy + 4, n, "end", "dl")
        tip = f"{n}, {st}-step: {f2(u)} before, {f2(v)} after"
        b += line(xs(u), yy, xs(v), yy, "", style=f"stroke:{c};stroke-width:3") + dot(xs(u), yy, 6, c, tip, "var(--surface)") + dot(xs(v), yy, 7, c, tip)
        if abs(xs(u) - xs(v)) < 12:
            b += text(max(xs(u), xs(v)) + 13, yy + 4, f"{f2(u)} → {f2(v)}", "start", "val")
        else:
            r_ = v > u
            b += text(xs(v) + (13 if r_ else -13), yy + 4, f2(v), "start" if r_ else "end", "val") + text(xs(u) + (-13 if r_ else 13), yy + 4, f2(u), "end" if r_ else "start", "val")
op1, op2, opA = OLD["P5|one"], OLD["P5|two"], OLD["P5|all"]
so = F["orig|scene|P5|all"]
w(sec("Ablation · Training mix", f"Balancing lifted the JEPA on two-step instructions from {f2(t(op2, 'ft'))} to {f2(t(P2, 'ft'))}",
    fig(legend([("JEPA", sq(J)), ("Direct", sq(D)), ("Oracle", sq(O)), ("hollow: before balancing", HOL)]) + svg(W, H, b, "Before and after balancing"), "Selection success before (hollow, one seed) and after balancing (filled, two seeds), pooled over five test sets, 706 scenes.")
    + tbl(["", "One-step", "Two-step", "All", "Picks a plan, one-step", "Picks a plan, two-step"], [[n] + [f"{f2(t(OLD[f'P5|{st}'], m))} → {f2(t(N[f'P5|{st}'], m))}" for st in ("one", "two", "all")] + [f"{OLD[f'P5|{st}'][m]['pick_plan'] * 100:.0f}% → {N[f'P5|{st}'][m]['pick_plan'] * 100:.0f}%" for st in ("one", "two")] for m, n in M4], "Original → balanced training.")
    + prose(f"<ul><li><b>Before balancing, direct led on two-step instructions</b> ({f2(t(op2, 'direct'))} vs {f2(t(op2, 'ft'))}, {pe(op2['p'])}) and the JEPA led by {sg(op1['diff'])} on one-step ones. Direct picked a plan almost every time, which costs nothing on two-step instructions.</li>"
        f"<li><b>The cost is one-step success,</b> where the JEPA drops from {f2(t(op1, 'ft'))} to {f2(t(P1, 'ft'))}. Direct gains there.</li>"
        f"<li><b>Validation favours the original mix slightly overall</b> ({f2(t(OLD['val|all'], 'ft'))} vs {f2(t(N['val|all'], 'ft'))}) and balancing on two-step decisions ({f2(t(OLD['val|two'], 'ft'))} vs {f2(t(N['val|two'], 'ft'))}). We chose balancing because multi-step decisions are the goal.</li>"
        f"<li><b>The JEPA leads pooled either way:</b> {f2(t(opA, 'ft'))} vs {f2(t(opA, 'direct'))} before, {f2(t(P, 'ft'))} vs {f2(t(P, 'direct'))} after. On the 256-candidate test it led {f2(so['jepa'])} vs {f2(so['direct'])} before balancing too.</li></ul>"), "ab-mix"))

# data size
SM, XX = "v7_dinov2_s_seed0", "v7x_dinov2_s"
g1 = lambda run, m, g: S["runs"][run][m][f"{g}|all"]["top1"]
W, H, T, B = 980, 250, 34, 200; y = lambda v: B - (v - .3) / .5 * (B - T); b = ""
for p, (g, n) in enumerate((("test_id", "In distribution"), (R5, "Pooled (5 splits)"), ("test_lang", "New phrasings"), ("test_cam", "New camera"))):
    x0 = 50 + p * 238; xa, xb = x0 + 40, x0 + 150
    b += text(x0, 16, n, "start", "ttl")
    for v in (.3, .4, .5, .6, .7, .8): b += line(x0, y(v), x0 + 190, y(v)) + (text(x0 - 8, y(v) + 4, f2(v), "end") if p == 0 else "")
    for m, mn, c in MOD:
        u, v = g1(SM, m, g), g1(XX, m, g)
        b += line(xa, y(u), xb, y(v), "", style=f"stroke:{c};stroke-width:2")
        for xx, q, sn in ((xa, u, 348), (xb, v, 706)): b += dot(xx, y(q), 4.5, c, f"{n}, {mn}, {sn} scenes: {f2(q)}")
    b += text(xa, B + 20, "348") + text(xb, B + 20, "706")
b += text(W / 2, B + 42, "training scenes", cls="dl")
pdS, pdX = S["paired"][SM][f"{R5}|all"], S["paired"][XX][f"{R5}|all"]
s3i, s3p, s3o, s3t = S3["test_id|all"], S3["P5|all"], S3["P5|one"], S3["P5|two"]
w(sec("Ablation · Amount of data", "Doubling the training scenes helps both methods about equally",
    fig(legend([("JEPA", sq(J)), ("Direct", sq(D)), ("Oracle", sq(O))]) + svg(W, H, b, "348 vs 706 training scenes"), f"348 vs 706 training scenes, original mix, seed 0. The JEPA's pooled lead is {sg(pdS['diff'])} at both sizes.")
    + tbl(["348 → 706 scenes", "Validation", "In distribution", "Pooled (5)", "New phrasings", "New camera"], [[n] + [f"{f2(g1(SM, m, g))} → {f2(g1(XX, m, g))}" for g in ("val", "test_id", R5, "test_lang", "test_cam")] for m, n in M4], "Same test decisions, original training mix, seed 0.")
    + prose("<h3>Three seeds at 348 scenes</h3>" f"<p>Our only three-seed setting agrees with the main result. In distribution the JEPA leads {f2(t(s3i, 'ft'))} to {f2(t(s3i, 'direct'))} ({pe(s3i['p'])}); pooled, {f2(t(s3p, 'ft'))} to {f2(t(s3p, 'direct'))} ({pe(s3p['p'])}). Here the lead is on one-step instructions ({sg(s3o['diff'])}); on two-step ones it is {sg(s3t['diff'])} ({pe(s3t['p'])}).</p>")
    + tbl(["348 scenes", "n", "Proposal", "Direct", "JEPA, frozen scorer", "JEPA", "Oracle", "JEPA per seed", "JEPA − direct [95%]", "p"], [[NAME[s], c_["n"], f2(c_["proposal"]), cd(f2(t(c_, "direct"))), f2(t(c_, "pred")), cj(f2(t(c_, "ft"))), f2(t(c_, "oracle")), " / ".join(f2(v) for v in c_["ft"]["seeds"]), dif(c_), pv(c_["p"])] for s in ["val"] + SPL + ["P5", "all"] for c_ in [S3[f"{s}|all"]]], "348 scenes, original mix, mean of three seeds.", bold=(8, 9)), "ab-data"))

# encoders
EN = [(SM, "DINOv2-small", "images", "22M"), ("v7_dinov3_b", "DINOv3 ViT-B", "images", "86M"), ("v7_vjepa2_l", "V-JEPA 2 ViT-L", "video", "300M"), ("v7_vjepa21_g", "V-JEPA 2.1 ViT-G", "video", "1.8B")]
pr = lambda r, g, st="all": S["paired"][r][f"{g}|{st}"]
W, H, T, B, L = 980, 250, 20, 200, 44; y = lambda v: B - v / .8 * (B - T); b = yaxis(L, W, y, 0, .8); gw = (W - L) / 4
for i, (r, n, a_, sz) in enumerate(EN):
    cx = L + gw * (i + .5)
    for k, (m, mn, c) in enumerate((("ft", "JEPA", J), ("direct", "Direct", D), ("oracle", "Oracle", O))):
        v = g1(r, m, R5); x = cx + (k - 1.5) * 48 + 1
        b += rect(x, y(v), 46, B - y(v), c, f"{n}, {mn}: {f2(v)}") + text(x + 23, y(v) - 6, f2(v), cls="val")
    b += text(cx, B + 20, n, cls="dl") + text(cx, B + 36, f"{sz}, {a_}")
b += line(L, B, W, B, "axis")
e = {r: pr(r, R5) for r, *_ in EN}
VG, VL, D3 = "v7_vjepa21_g", "v7_vjepa2_l", "v7_dinov3_b"
w(sec("Ablation · Image encoder", "The smallest encoder is as good as any", prose("<p>We swapped only the frozen image encoder (348 scenes, original mix, one seed). Two are trained on images and two on video with a JEPA objective.</p>")
    + fig(legend([("JEPA", sq(J)), ("Direct", sq(D)), ("Oracle", sq(O))]) + svg(W, H, b, "Selection success by encoder"), "Selection success by image encoder, pooled over five test sets.")
    + tbl(["Encoder", "Model", "Validation", "In distribution", "Pooled (5)", "New phrasings", "New camera", "All 7 splits"], sum([[[n if j == 0 else "", mn] + [f2(g1(r, m, g)) for g in ("val", "test_id", R5, "test_lang", "test_cam", "all test")] for j, (m, mn) in enumerate(M4)] for r, n, *_ in EN], []), "All encoder results.", left=(1,))
    + tbl(["JEPA − direct", "In distribution", "p", "Pooled (5)", "p", "Pooled, two-step", "p", "New camera", "p"], [[n] + sum([[sg(d_["diff"]), pv(d_["p"])] for d_ in (pr(r, "test_id"), pr(r, R5), pr(r, R5, "two"), pr(r, "test_cam"))], []) for r, n, *_ in EN], "Paired difference with each encoder.")
    + prose(f"<ul><li><b>The JEPA leads clearly with two encoders:</b> DINOv2-small ({sg(e[SM]['diff'])}) and V-JEPA 2.1 ViT-G ({sg(e[VG]['diff'])}), both p &lt; .001 pooled. With DINOv3 the lead is {sg(e[D3]['diff'])} ({pe(e[D3]['p'])}); with V-JEPA 2 ViT-L there is none ({sg(e[VL]['diff'])}).</li>"
        f"<li><b>We kept DINOv2-small:</b> best validation score for the JEPA ({f2(g1(SM, 'ft', 'val'))}; the others .50–.54), at 22M parameters. On the pooled test ViT-G is level with it ({f2(g1(VG, 'ft', R5))} vs {f2(g1(SM, 'ft', R5))}).</li>"
        f"<li><b>The video encoders suffer most from a new camera.</b> The JEPA trails direct by {f2(-pr(VL, 'test_cam')['diff'])} with ViT-L and {f2(-pr(VG, 'test_cam')['diff'])} with ViT-G.</li></ul>"), "ab-enc"))

# scorer fine-tune
w(sec("Ablation · Fine-tuning the scorer", "Training the scorer on predicted frames adds .06",
    tbl(["Setting (pooled, 5 splits)", "Seeds", "Frozen scorer", "Fine-tuned", "Gain [95%]", "p"], [[n, k, f2(t(c_, "pred")), cj(f2(t(c_, "ft"))), f"{sg(c_['ft_gain']['diff'])} {ci(c_['ft_gain']['ci'])}", pv(c_["ft_gain"]["p"])] for n, k, c_ in (("706 scenes, balanced", 2, P), ("706 scenes, original mix", 1, opA), ("348 scenes, original mix", 3, s3p))], "The same predictor with the scorer trained on true frames only, or then fine-tuned on predicted ones.")
    + prose(f"<p>Without fine-tuning, the JEPA and direct are nearly level ({f2(t(P, 'pred'))} vs {f2(t(P, 'direct'))}). Adapting the scorer to imperfect predictions creates most of the lead in our main setting.</p>")))

# text + scorer
OR = A["orc"]; o4 = lambda k: [f2(OR[k][s]["all"]["top1"]) for s in ("val", "test_id", "test_lang", "test_cam")]
HD = ["Validation", "In distribution", "New phrasings", "New camera"]
w(sec("Ablation · Text encoder", "Newer text encoders don't beat T5-base on validation",
    tbl(["Text encoder (oracle scorer)"] + HD, [["T5-base (used)"] + o4("base"), ["Harrier-OSS 0.6B"] + o4("harrier"), ["Qwen3-Embedding 0.6B"] + o4("q06"), ["Qwen3-Embedding 4B"] + o4("q4")], "Oracle selection success, 348 scenes, seed 0.")
    + prose("<p>We select on validation, so T5-base stays. But Harrier and Qwen 4B do better on new phrasings, which suggests the text encoder matters for that weak spot. We only ran the oracle, not the full JEPA, with them.</p>")))
w(sec("Ablation · Scorer size and loss", "A bigger scorer or a ranking loss doesn't help overall",
    tbl(["Scorer (oracle)", "Validation", "Val, one-step", "Val, two-step"] + HD[1:], [[n, *(f2(OR[k]["val"][q]["top1"]) for q in ("all", "one_step", "two_step")), *o4(k)[1:]] for n, k in (("Base, 3.54M (used)", "base"), ("Bigger: 8 layers × 384, 14.8M", "big"), ("Base + ranking loss", "list"))], "Oracle selection success, 348 scenes, seed 0. The ranking loss is a softmax over a decision's 64 candidates.")
    + prose("<p>Both score lower on validation. The ranking loss overfits: only 918 training decisions are solvable at 348 scenes. It is better on new phrasings (.50 vs .42), but that is 62 decisions and one seed.</p>")))

# predictor + oracle diagnosis + curves
lg = lambda p: [(r["step"], r["val_all"]["top1"]) for r in json.load(open(p + "/log.json"))]
W, H, T, B = 980, 260, 34, 206; y = lambda v: B - (v - .3) / .5 * (B - T); b = ""
CU = [("Scorer on true frames (oracle)", O, ["runs_v7b/dinov2_s/oracle", "runs_v7b/dinov2_s/seed1/oracle"], 20000), ("Direct classifier", D, ["runs_v7b/dinov2_s/direct", "runs_v7b/dinov2_s/seed1/direct"], 20000), ("JEPA scorer fine-tuning", J, ["runs_v7b/dinov2_s/ft", "runs_v7b/dinov2_s/seed1/ft"], 5000)]
for p, (n, c, ps, mx) in enumerate(CU):
    x0 = 44 + p * 320; xs = lambda v: x0 + v / mx * 270
    b += text(x0, 16, n, "start", "ttl")
    for v in (.3, .4, .5, .6, .7, .8): b += line(x0, y(v), x0 + 270, y(v)) + (text(x0 - 8, y(v) + 4, f2(v), "end") if p == 0 else "")
    for j, q in enumerate(ps):
        pts = lg(q)
        b += f'<path d="{"".join(("L" if i else "M") + f"{xs(s):.1f},{y(max(.3, v)):.1f}" for i, (s, v) in enumerate(pts))}" style="fill:none;stroke:{c};stroke-width:2{";stroke-dasharray:5 3" if j else ""}"/>'
    for v in (0, mx // 2, mx): b += text(xs(v), B + 18, f"{v // 1000}k" if v % 1000 == 0 else f"{v / 1000}k")
b += text(W / 2, B + 42, "training steps", cls="dl")
w(sec("Analysis · Where errors come from", "Both the predictor and the scorer leave room", prose(
    f"<p>Pooled, the JEPA scores {f2(t(P, 'ft'))} and the oracle {f2(t(P, 'oracle'))}. Better predictions could close those {f2(t(P, 'oracle') - t(P, 'ft'))}; the remaining {f2(1 - t(P, 'oracle'))} is the scorer failing on true images.</p>")
    + tbl(["Predictor error", "Error relative to copying the input frame"], [["Single action", ".58 ± .01"], ["Plan, step 1", ".56 ± .01"], ["Plan, step 2, from the true middle frame", ".62 ± .01"], ["Plan, both steps, from its own prediction", ".57 ± .01"]], "Median feature error on 348-scene models, three seeds. 1.0 means no better than predicting that nothing changes from the frame the predictor started from; 0 is perfect.")
    + prose("<ul><li><b>The predictor removes a bit over 40% of the error</b> of assuming nothing changes. Over a two-step rollout the relative error is about the same.</li>"
        "<li><b>The scorer doesn't generalize fully.</b> On the 348-scene model it scores .81 on training decisions, .73 on validation and .57 in distribution.</li>"
        "<li><b>The scorer's mistakes aren't near-misses.</b> The candidate it wrongly picks usually ends far from any successful outcome.</li></ul>")
    + fig(legend([("solid: seed 0", "background:none;border-top:2px solid var(--muted);border-radius:0;height:0"), ("dashed: seed 1", DASH)]) + svg(W, H, b, "Validation curves"), "Validation selection success during training, balanced runs. We keep each network's best checkpoint.")))

# ================================================================ Part 6: conclusions
w(part(6, "conclusions", "What we can claim", "The four hypotheses from our proposal, and the limits."))
w(sec("Conclusions · Hypotheses", "Where the hypotheses stand", '<div class="verdicts">'
    + V("part", "Partly", "H1. The JEPA beats direct in familiar scenes.", f"The lead is clear pooled over five test sets ({f2(t(P, 'ft'))} vs {f2(t(P, 'direct'))}, p &lt; .001). In familiar scenes alone it is {f2(t(ID, 'ft'))} vs {f2(t(ID, 'direct'))} ({pe(ID['p'])}). The lead there was larger at the midterm, and significant on v7 with 348 scenes and three seeds ({pe(s3i['p'])}).")
    + V("part", "Partly", "H2. The JEPA gains most on multi-step plans.", f"It leads on two-step instructions ({sg(P2['diff'])}, {pe(P2['p'])}), but by no more than on one-step ones ({sg(P1['diff'])}). The midterm's pattern, where all the gain came from two-push plans, did not repeat.")
    + V("part", "Partly", "H3. The JEPA holds up better when things change.", f"It leads with new objects, physics, families and positions, but only new families is significant alone on the standard test. It ties on new phrasings and trails with a new camera ({f2(t(CAM, 'ft'))} vs {f2(t(CAM, 'direct'))}).")
    + V("no", "Not shown", "H4. The JEPA needs less labelled data.", "Doubling the scenes helped both methods about equally. We have not tested v7 with fewer labels.")
    + '</div><div class="callout"><p><b>The clearest difference is how they decide.</b> The JEPA uses the scene: without the right image it falls below random. Direct mostly recognizes which actions suit the instruction. When that shortcut is made less useful, the JEPA\'s lead nearly doubles ('
    + f"{sg(oa['diff'])} to {sg(sa['diff'])}).</p></div>"))
w(sec("Conclusions · Limits", "What to keep in mind", prose("<ul>"
    "<li><b>Two seeds,</b> and small test sets (62–115 decisions each).</li>"
    "<li><b>Choices made after seeing test results:</b> the balanced training and the 256-candidate test. Results without them are above.</li>"
    "<li><b>Direct could be stronger.</b> A direct classifier pushed to use the image might close part of the gap. We haven't tried one.</li>"
    "<li><b>The pool favours guessing.</b> Most plans are built for their own instruction, and only 39% of plans work in solvable two-step training decisions (we wanted 50%).</li>"
    "<li><b>Order isn't checked.</b> “First A, then B” is judged on the final state only.</li>"
    "<li><b>Simulation, no re-planning.</b> Every candidate is simulated in advance, and candidates are built from exact object positions.</li></ul>")))
body = "\n".join(out)

# ================================================================ assemble with the midterm part
src = open(f"{SRC}/index_before.html").read()
head = src[src.index("<title>"):src.index("<main>")]
head = re.sub(r'<meta name="claude:search" content="[^"]*">', '<meta name="claude:search" content="A lab-report style results page comparing a JEPA latent world model with a direct classifier for choosing robot actions from language instructions. Covers the midterm cube-pushing task and the v7 dataset of one-step and two-step plans: method, main results, ablations and conclusions, with charts and tables.">', head)
head = head.replace("\n.part {", "\ndiv.part {").replace("scroll-margin-top: 16px; }\n.part h2", "scroll-margin-top: 16px; }\n.part h2")
head = head.replace("</style>", """.subnav { display: flex; gap: 8px 18px; flex-wrap: wrap; font-size: .95rem; }
.toc { grid-template-columns: repeat(3, minmax(0, 1fr)); }
section[id], div.part { scroll-margin-top: 16px; }
td .c-jepa, td .c-direct { font-weight: 600; }
</style>""", 1)
mid = src[src.index('<div class="part" id="midterm">'):src.index('<div class="part" id="v5">')]
def sub(a, b_):
    global mid
    assert mid.count(a) == 1, a
    mid = mid.replace(a, b_)
sub("Kept as reported. Parts 2 and 3 follow up on the plan at the end of this part.", "Kept as reported in October.")
m_ = re.search(r'<p class="callout" style="margin:0"><b>What happened:</b>.*?</p>', mid, re.S); mid = mid.replace(m_.group(0), '<p class="callout" style="margin:0"><b>Update, December:</b> this was the plan in October. We built the v7 dataset instead (Parts 2–6); RoboJEPA has not been tested on v7.</p>')
sub("<div class=\"eyebrow\">7 · Next</div>", "<div class=\"eyebrow\">7 · Next, as planned in October</div>")
sub("we should rename our project before the final report.", "we should rename our project before the final report.")
js = src[src.index("<script>\nconst D = ") if "<script>\nconst D = " in src else src.index("<script>\n", src.index("</script>", src.index("part5.json"))):src.index("<script>\n// ---- Parts 2 and 3")]
stat = lambda lab, c_, a, b_, tx: f'<div class="stat"><div class="eyebrow">{lab}</div><div class="big"><span class="c-jepa">{f2(a)}</span><span class="vs">vs</span><span class="c-direct">{f2(b_)}</span></div><div class="lab">{tx}</div></div>'
top = f"""<main>
<header style="display:grid;gap:16px">
  <div class="eyebrow">CSE590 project · results as of Dec 10, 2026</div>
  <h1>Predict first, then choose: a latent world model for language-guided manipulation</h1>
  <p class="lede">A simulated robot arm gets an image, an instruction and a set of candidate actions, and must pick one that works. The JEPA imagines each action's result, then scores it. The direct classifier scores the action without predicting anything.</p>
</header>
<section aria-label="Summary">
  <div class="sec-head"><div class="eyebrow">Summary</div><h2>The JEPA picks working actions more often, but not in every setting</h2></div>
  <div class="stats">{stat("Two-step instructions", P2, t(P2, "ft"), t(P2, "direct"), f"JEPA vs direct, 161 decisions pooled over five test sets ({pe(P2['p'])}).")}{stat("One-step instructions", P1, t(P1, "ft"), t(P1, "direct"), f"JEPA vs direct, 290 decisions ({pe(P1['p'])}).")}{stat("All 7 test sets", AL, t(AL, "ft"), t(AL, "direct"), f"All 605 test decisions, both kinds ({pe(AL['p'])}).")}</div>
  <div class="prose"><p>Numbers are <b>selection success</b>: how often the model's top choice really works, when at least one candidate does. They are from v7, our final dataset, averaged over two seeds.</p><ul>
    <li><b>The JEPA uses the scene; direct mostly guesses from the actions.</b> Given another scene's image, the JEPA drops from {f2(oa['jepa'])} to {f2(oa['wrong_jepa'])}; direct stays at {f2(oa['direct'])}.</li>
    <li><b>When guessing is harder, the gap grows.</b> With all 256 candidates in the scene, it is {f2(sa['jepa'])} vs {f2(sa['direct'])}.</li>
    <li><b>The lead is no larger on two-step plans</b> than on single actions, unlike at the midterm.</li>
    <li><b>A new camera breaks the JEPA</b> ({f2(t(CAM, 'ft'))} vs {f2(t(CAM, 'direct'))}, {pe(CAM['p'])}), and new phrasings are a tie.</li>
    <li><b>The training mix matters a lot.</b> Before balancing the training examples, direct led on two-step instructions.</li></ul></div>
  <div class="tbl-wrap"><table class="cmp"><thead><tr><th></th><th><a href="#midterm">Midterm</a> · Oct 25</th><th><a href="#results">v7</a> · Dec 10</th></tr></thead><tbody>
    <tr><td>Scenes</td><td>one red cube between two regions; 400 training scenes</td><td>six scene families with many objects, containers, a ramp, dominoes, a drawer and a lid; 706 training scenes</td></tr>
    <tr><td>Candidates</td><td>48 plans of one or two pushes</td><td>64: 32 single actions and 32 two-step plans, from 14 action types</td></tr>
    <tr><td>Instructions</td><td>4 targets</td><td>22 goal types, plus 5 kinds that need two steps</td></tr>
    <tr><td>Tests</td><td>in distribution + one position shift</td><td>in distribution + six that each change one thing</td></tr>
    <tr><td>In distribution, JEPA vs direct</td><td>{cj('.74')} vs {cd('.55')} (3 seeds)</td><td>{cj(f2(t(ID, 'ft')))} vs {cd(f2(t(ID, 'direct')))} (2 seeds, {pe(ID['p'])})</td></tr>
    <tr><td>Oracle / random pick</td><td>.97 / .10</td><td>{f2(t(ID, 'oracle'))} / {f2(ID['random'])}</td></tr></tbody></table></div>
  <nav class="toc" aria-label="Parts">
    <a href="#midterm"><span class="eyebrow">Part 1</span><b>Midterm</b><span>One cube, 400 scenes, as reported in October</span></a>
    <a href="#dataset"><span class="eyebrow">Part 2</span><b>v7 dataset</b><span>Scenes, candidates, splits and the balancing fix</span></a>
    <a href="#method"><span class="eyebrow">Part 3</span><b>Method</b><span>Models, training and evaluation</span></a>
    <a href="#results"><span class="eyebrow">Part 4</span><b>Main results</b><span>By test set, number of steps, use of the scene, and goal type</span></a>
    <a href="#ablations"><span class="eyebrow">Part 5</span><b>Ablations</b><span>Training mix, data, encoders, scorer, errors</span></a>
    <a href="#conclusions"><span class="eyebrow">Part 6</span><b>Conclusions</b><span>The four hypotheses and the limits</span></a>
  </nav>
</section>
"""
app = """<section><div class="sec-head"><div class="eyebrow">Appendix</div><h2>Setup and reproduction</h2></div>
<dl class="facts panel"><dt>Code</dt><dd><a href="https://github.com/humanwhoexplores/RoboJEPA/tree/wm/midterm-jepa-vs-direct">github.com/humanwhoexplores/RoboJEPA</a>, branch <code>wm/midterm-jepa-vs-direct</code> · <a href="https://github.com/humanwhoexplores/RoboJEPA/blob/wm/midterm-jepa-vs-direct/docs/dataset_v7/README.md">v7 dataset guide</a></dd>
<dt>Hardware</dt><dd>One AMD Radeon RX 9070 XT (16 GB), ROCm 7.2</dd><dt>Software</dt><dd>MuJoCo 3.3.0, robosuite 1.5.2, PyTorch 2.13, transformers 5.20</dd>
<dt>Seeds</dt><dd>Midterm: 3 at 100 and 400 scenes, 1 at 50 and 200. v7 main result: 2. v7 at 348 scenes: 3. Other v7 ablations: 1.</dd></dl>
<pre># Midterm
python -m robojepa.collect && python -m robojepa.features
scripts/run_midterm.sh && scripts/run_extra.sh

# v7 data (MuJoCo 3.3.0 only)
python -m gen_v7.generate --n-scenes 600 --out data/v7 --workers 6 --resume
python -m gen_v7.generate --n-scenes 600 --first 600 --splits train --out data/v7_more --workers 6 --resume
python -m robojepa.v7.exp build --data data/v7x --feat features_v7x/dinov2_s
python -m robojepa.v7.balanced --feat features_v7x/dinov2_s --data data/v7x

# v7 main result
scripts/v7/balanced.sh && scripts/v7/balanced_seed.sh 1     # seeds 0 and 1
python scripts/v7/fair_eval.py                               # wrong-image and 256-candidate tests (seed 0)

# v7 ablations
scripts/v7/main.sh && scripts/v7/seeds.sh                    # 348 scenes, three seeds
scripts/v7/more_data.sh                                      # 706 scenes, original mix
scripts/v7/upgrade.sh && scripts/v7/text.sh                  # encoders, scorer and text encoders</pre></section>
</main>
<div id="tip" hidden></div>
"""
foc = """<script>{
const tp = document.getElementById("tip");
document.addEventListener("focusin", e => { const el = e.target.closest && e.target.closest("[data-tip]"); if (!el) { tp.hidden = true; return; }
  tp.innerHTML = el.getAttribute("data-tip"); tp.hidden = false; const r = el.getBoundingClientRect(), q = tp.getBoundingClientRect();
  tp.style.left = Math.max(8, Math.min(r.left, innerWidth - q.width - 8)) + "px"; tp.style.top = Math.max(8, r.top - q.height - 8) + "px"; });
}</script>"""
doc = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">\n' + head + "</head><body>\n" + top + mid + body + app + js + foc + "</body></html>"
# the wrapper styles the artifact host had added to the saved page
pre = re.search(r"<style>(:root\{color-scheme:light;box-sizing.*?)</style>", src, re.S)
if pre: doc = doc.replace("<head>", "<head><style>" + pre.group(1).replace("background:#fff;color:#000", "") + "</style>", 1)
open(f"{SITE}/index.html", "w").write(doc)
print(len(doc), nf, nt, [x for x in re.findall(r'href="#([^"]+)"', doc) if f'id="{x}"' not in doc and f"id={x}" not in doc])
txt_ = re.sub(r"<script.*?</script>|<style.*?</style>|<svg.*?</svg>", "", doc, flags=re.S)
print("stale:", re.findall(r".{30}\bv[56]\b.{30}", re.sub(r"<[^>]+>", " ", txt_)))
open(f"{SITE}/../site_text.txt", "w").write(re.sub(r"\n\s*\n+", "\n", re.sub(r"<[^>]+>", " ", body.replace("</td>", " | "))))
