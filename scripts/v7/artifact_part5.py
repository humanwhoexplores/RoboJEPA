"""Part 5 of the results artifact (tables + inline SVG charts) from runs_v7/analysis/report_stats.json
-> docs/final/artifact/part5.json {"html": ...}"""
import json, html
S = json.load(open("runs_v7/analysis/report_stats.json"))
R, PR, PL, FA, SA = S["runs"], S["paired"], S["plans"], S["fair"], S["sampler"]
P5, NEW, OLD, S3, SM = "test_id+obj+phys+family+pos", "v7b_dinov2_s", "v7x_dinov2_s", "v7_dinov2_s", "v7_dinov2_s_seed0"
f2 = lambda x: (f"{x:.2f}".replace("0.", ".", 1) if x >= 0 else "−" + f"{-x:.2f}".replace("0.", ".", 1))
sg = lambda x: ("+" if round(x, 2) >= 0 else "−") + f"{abs(x):.2f}".replace("0.", ".", 1)
ci = lambda c: f"[{sg(c[0])}, {sg(c[1])}]"
pv = lambda p: "&lt; .001" if p < .001 else f"{p:.3f}".replace("0.", ".", 1)
t1 = lambda run, m, g, st="all": R[run][m][f"{g}|{st}"]["top1"]
esc = lambda s: html.escape(s, quote=True)
J, D, O, X = "var(--jepa)", "var(--direct)", "var(--oracle)", "var(--random)"
NAME = {"val": "val", "test_id": "In distribution", "test_obj": "New objects", "test_phys": "New physics", "test_family": "New families",
        "test_pos": "New positions", "test_lang": "New phrasings", "test_cam": "New camera", P5: "Pooled (5 splits)", "all test": "All test splits"}
out = []
w = out.append


def tag(n, text="", **a):
    at = " ".join(f'{k.rstrip("_").replace("_", "-")}="{esc(str(v))}"' for k, v in a.items())
    return f"<{n} {at}>{text}</{n}>"


def rect(x, y, ww, h, fill, tip, **k):
    return tag("rect", x=round(x, 1), y=round(y, 1), width=round(ww, 1), height=round(max(h, 0), 1), rx=3, fill=fill, class_="mk", tabindex=0, data_tip=tip, **k)


def line(x1, y1, x2, y2, cls="grid", **k):
    return tag("line", x1=round(x1, 1), y1=round(y1, 1), x2=round(x2, 1), y2=round(y2, 1), class_=cls, **k)


def text(x, y, t, anchor="middle", cls=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" class="{cls}">{t}</text>'


def svg(W, H, body, label):
    return f'<div class="wide"><svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(label)}">{body}</svg></div>'


def yaxis(x0, x1, y, top, step=.2):
    b, v = "", 0
    while v <= top + 1e-9:
        b += line(x0, y(v), x1, y(v)) + text(x0 - 8, y(v) + 4, f2(v) if v else "0", "end"); v = round(v + step, 2)
    return b


def legend(items):
    return '<div class="legend">' + "".join(f'<span><i style="{st}"></i>{n}</span>' for n, st in items) + "</div>"


def fig(n, body, cap):
    return f'<figure><div class="panel" style="display:grid;gap:10px">{body}</div><figcaption><b>Fig. {n}</b>{cap}</figcaption></figure>'


def tbl(n, head, rows, cap, bold=(), group=()):
    k = len(head)
    h = "".join(f"<th>{c}</th>" for c in head)
    b = ""
    for i, r in enumerate(rows):
        if i in group:
            b += f'<tr><td colspan="{k}" style="background:var(--tint);font-weight:600">{r[0]}</td></tr>'
        else:
            b += "<tr>" + "".join(f'<td{" class=win" if i in bold else ""}>{c}</td>' for c in r) + "</tr>"
    return f'<figure><div class="tbl-wrap"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div><figcaption><b>Table {n}</b>{cap}</figcaption></figure>'


def sec(eyebrow, title, body):
    return f'<section><div class="sec-head"><div class="eyebrow">{eyebrow}</div><h2>{title}</h2></div>{body}</section>'


prose = lambda s: f'<div class="prose">{s}</div>'
cj = lambda x: f'<b class="c-jepa">{x}</b>'
cd = lambda x: f'<b class="c-direct">{x}</b>'

# ---------------------------------------------------------------- headline
own, sc = FA["bal|own"], FA["bal|scene"]
m2, m1, mp = PR[NEW][f"{P5}|two"], PR[NEW][f"{P5}|one"], PR[NEW][f"{P5}|all"]
x2, x1, xp = PR[OLD][f"{P5}|two"], PR[OLD][f"{P5}|one"], PR[OLD][f"{P5}|all"]
s2, s1 = sc[f"{P5}|two"], sc[f"{P5}|one"]
stat = lambda lab, a, b, t: f'<div class="stat"><div class="eyebrow">{lab}</div><div class="big"><span class="c-jepa">{f2(a)}</span><span class="vs">vs</span><span class="c-direct">{f2(b)}</span></div><div class="lab">{t}</div></div>'
w('<section aria-label="Headline results"><div class="stats">'
  + stat("Two-step instructions", m2["a"], m2["b"], f"JEPA vs direct, 161 decisions pooled over five splits (p = {pv(m2['p'])}).")
  + stat("One-step instructions", m1["a"], m1["b"], f"JEPA vs direct, 290 decisions (p = {pv(m1['p'])}).")
  + stat("Two-step, harder test", s2["a"], s2["b"], "Ranking all 256 candidates in the scene, so guessing helps less (p &lt; .001).")
  + '</div></section>')

# ---------------------------------------------------------------- data check
share = ('<div class="hbars">' + "".join(
    f'<div class="hbar" style="grid-template-columns:150px minmax(0,1fr) 52px"><span>{n}</span><div><div class="b" style="width:{v}%;background:{c}"></div></div><span class="n">{v}%</span></div>'
    for n, v, c in (("Original training", 0.9, X), ("Balanced training", 50, J))) + "</div>")
w(sec("v7 · Data check", "Two-step instructions were 0.9% of what the models learned from", prose(
    "<p>With 706 training scenes, direct beat the JEPA on two-step instructions (.60 vs .50). Checking the data showed two problems that are ours, not the models'.</p>"
    "<ul><li><b>Training mix.</b> Each scene has about 194 labelled goals, mostly simple ones such as “next to”. Sampling from all of them left two-step instructions at 0.9% of the positive examples.</li>"
    "<li><b>Guessable candidates.</b> Most plans in a decision's pool were built for that instruction, so a model can guess well from the action numbers without looking at the scene.</li></ul>"
    "<p>We fixed the first by relabelling existing training rollouts into <b>9,940 new two-step instructions</b> and balancing the batches, the same way for both methods. We measure the second with two extra tests below.</p>")
    + fig(24, share, "Share of positive training examples that are two-step instructions, before and after balancing.")
    + tbl(7, ["Check", "Result", "Verdict"], [
        ["Single actions vs plans per decision", "32 / 32", '<span class="st done">good</span>'],
        ["Scenes shared between train, val and test", "0", '<span class="st done">good</span>'],
        ["Duplicate or invalid candidates", "0", '<span class="st done">good</span>'],
        ["Compound labels that disagree with their parts", "0 of 138,496", '<span class="st done">good</span>'],
        ["Plans that succeed, solvable two-step training decisions", "39%", '<span class="st run">below our 50% target</span>'],
        ["Two-step training decisions with no working candidate", "50%", '<span class="st run">weak</span>'],
        ["Two-step share of positive training examples", "0.9% → 50%", '<span class="st done">fixed</span>']],
          "Dataset audit at 706 training scenes. Unsolvable decisions are left out of every test score.")))

# ---------------------------------------------------------------- main results
SPL = ["test_id", "test_obj", "test_phys", "test_family", "test_pos", "test_lang", "test_cam"]
W, H, L, T, B = 980, 320, 44, 16, 270
y = lambda v: B - v / .9 * (B - T)
b = yaxis(L, W, y, .8)
gw = (W - L) / len(SPL)
for i, s in enumerate(SPL):
    cx = L + gw * (i + .5)
    for k, (m, n, c) in enumerate((("ft", "JEPA", J), ("direct", "Direct", D), ("oracle", "Oracle", O))):
        q = R[NEW][m][f"{s}|all"]; x = cx + (k - 1.5) * 32 + 1
        b += rect(x, y(q["top1"]), 30, B - y(q["top1"]), c, f"{NAME[s]}, {n}: {f2(q['top1'])} (95% CI {f2(q['ci'][0])} to {f2(q['ci'][1])}), n = {q['n']}")
        b += line(x + 15, y(q["ci"][0]), x + 15, y(q["ci"][1]), "err")
        b += text(x + 15, B - 7, f'<tspan style="fill:#fff;font-weight:600">{f2(q["top1"])}</tspan>')
    for key, dash in (("proposal", "6 3"), ("random", "2 3")):
        v = S["baselines"][f"{s}|all"][key]
        b += line(cx - 54, y(v), cx + 54, y(v), "axis", stroke_dasharray=dash)
    b += text(cx, B + 20, NAME[s], cls="dl") + text(cx, B + 36, f"n = {R[NEW]['ft'][f'{s}|all']['n']}")
b += line(L, B, W, B, "axis")
rows = []
order = ["val"] + SPL + [P5, "all test"]
for s in order:
    d, bl = PR[NEW][f"{s}|all"], S["baselines"][f"{s}|all"]
    rows.append([NAME[s], d["n"], f2(bl["random"]), f2(bl["proposal"]), cd(f2(d["b"])), f2(t1(NEW, "pred", s)), cj(f2(d["a"])), f2(t1(NEW, "oracle", s)), f"{sg(d['diff'])} {ci(d['ci'])}", pv(d["p"])])
vp = PL[NEW]
w(sec("v7 · Main results, 706 scenes", "The JEPA leads everywhere except the new camera", fig(25,
    legend([("JEPA (scorer fine-tuned)", f"background:{J}"), ("Direct", f"background:{D}"), ("Oracle", f"background:{O}"),
            ("Proposal: random aimed candidate (long dashes)", "background:none;border-top:2px dashed var(--muted);border-radius:0;height:0"),
            ("Random pick (dots)", "background:none;border-top:2px dotted var(--muted);border-radius:0;height:0")])
    + svg(W, H, b, "Selection success per test split for JEPA, direct and oracle"),
    "Selection success per test split, balanced training, DINOv2-small, one seed. Thin lines are 95% bootstrap intervals over decisions.")
    + tbl(8, ["Split", "n", "Random", "Proposal", "Direct", "JEPA frozen", "JEPA ft", "Oracle", "JEPA − direct [95% CI]", "p"], rows,
          "Main comparison. “Pooled” is in-distribution plus new objects, physics, families and positions. p: paired Wilcoxon test.", bold=(8,))
    + prose(f"<p>Against the proposal baseline, which is told which candidates were aimed at the target, the JEPA is {sg(vp[f'{P5}|two']['vs_prop']['ft']['diff'])} on two-step instructions but only "
            f"{sg(vp[f'{P5}|one']['vs_prop']['ft']['diff'])} on one-step ones, which is within noise. Most single splits are too small to be significant alone, including in-distribution (p = {pv(PR[NEW]['test_id|all']['p'])}).</p>")))

# ---------------------------------------------------------------- does it use the scene
W, H, B, T = 980, 290, 236, 34
y = lambda v: B - v / .8 * (B - T)
b = '<defs><pattern id="p5hj" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="2.5" height="6" style="fill:var(--jepa)"/></pattern><pattern id="p5hd" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="2.5" height="6" style="fill:var(--direct)"/></pattern></defs>'
for p, (pool, ttl) in enumerate((("own", "Original test: 64 candidates"), ("scene", "Harder test: all 256 candidates in the scene"))):
    x0 = 44 + p * 496
    b += yaxis(x0, x0 + 440, y, .8) + text(x0, 16, ttl, "start", "ttl")
    for j, st in enumerate(("one", "two")):
        q = FA[f"bal|{pool}"][f"{P5}|{st}"]; cx = x0 + 115 + j * 215
        for k, (v, n, c, sk) in enumerate(((q["a"], "JEPA, right image", J, J), (q["wrong_jepa"], "JEPA, wrong image", "url(#p5hj)", J), (q["b"], "Direct, right image", D, D), (q["wrong_direct"], "Direct, wrong image", "url(#p5hd)", D))):
            x = cx + (k - 2) * 46 + 1
            b += rect(x, y(v), 43, B - y(v), c, f"{n}, {st}-step: {f2(v)}", stroke=sk, stroke_width=1.2) + text(x + 21.5, y(v) - 6, f2(v), cls="val")
        b += line(cx - 96, y(q["random"]), cx + 96, y(q["random"]), "axis", stroke_dasharray="2 3")
        b += text(cx, B + 20, "One-step instructions" if st == "one" else "Two-step instructions", cls="dl")
    b += line(x0, B, x0 + 440, B, "axis")
rows = []
for st, n in (("one", "One-step"), ("two", "Two-step"), ("all", "All")):
    for pool, pn in (("own", "64 candidates"), ("scene", "256 candidates")):
        q = FA[f"bal|{pool}"][f"{P5}|{st}"]
        rows.append([f"{n}, {pn}", f2(q["random"]), cd(f2(q["b"])), f2(q["wrong_direct"]), cj(f2(q["a"])), f2(q["wrong_jepa"]), f2(q["oracle"]), f"{sg(q['diff'])} {ci(q['ci'])}", pv(q["p"])])
oa, sa, osa = own[f"{P5}|all"], sc[f"{P5}|all"], FA["orig|scene"][f"{P5}|all"]
w(sec("v7 · Does it use the scene?", "The JEPA needs the image; direct scores the same without it", prose(
    f"<p>We swapped each start image for one from a different scene and kept the instruction and candidates. The JEPA falls from {cj(f2(oa['a']))} to {f2(oa['wrong_jepa'])}. Direct stays where it was ({cd(f2(oa['b']))} vs {f2(oa['wrong_direct'])}): "
    "it mostly judges whether the actions suit the instruction, for example “open drawer, then drop” for an instruction about the drawer.</p>"
    "<p>The harder test makes that guess much less useful. Each instruction ranks every candidate simulated in its scene, including plans built for the scene's other instructions. Those look just as plausible, but only about 1% of them satisfy a given two-step instruction.</p>")
    + fig(26, legend([("JEPA", f"background:{J}"), ("JEPA, wrong image", f"border:2px solid {J}"), ("Direct", f"background:{D}"), ("Direct, wrong image", f"border:2px solid {D}"), ("Random pick (dots)", "background:none;border-top:2px dotted var(--muted);border-radius:0;height:0")])
          + svg(W, H, b, "Selection success with the right and the wrong start image"), "Selection success with the right start image (solid) and another scene's (striped), pooled over five splits.")
    + tbl(9, ["Instructions, test", "Random", "Direct", "Direct, wrong image", "JEPA", "JEPA, wrong image", "Oracle", "JEPA − direct [95% CI]", "p"], rows,
          f"Both tests, pooled over five splits. With the original training mix the JEPA also leads the harder test, {f2(osa['a'])} vs {f2(osa['b'])}. Values can differ from Table 8 by about .01 because this was a separate evaluation run.")))

# ---------------------------------------------------------------- one vs two step
rowsD = SPL + [P5]
W, RH, T = 980, 30, 36
H = T + RH * len(rowsD) + 36
b = ""
for p, st in enumerate(("one", "two")):
    x0, x1_ = 140 + p * 425, 530 + p * 425 + (25 if p else 0)
    xs = lambda v: x0 + (v + .6) / 1.2 * (x1_ - x0)
    b += text(x0, 16, "One-step instructions" if st == "one" else "Two-step instructions", "start", "ttl")
    for v in (-.5, -.25, 0, .25, .5):
        b += line(xs(v), T - 8, xs(v), H - 30, "axis" if v == 0 else "grid") + text(xs(v), H - 12, "0" if v == 0 else sg(v))
    for i, s in enumerate(rowsD):
        yy = T + RH * (i + .5)
        if p == 0:
            b += text(132, yy + 4, NAME[s], "end", "dl")
        for run, c, off, n in ((NEW, J, -6, "balanced"), (OLD, X, 6, "original mix")):
            q = PR[run][f"{s}|{st}"]
            b += line(xs(max(q["ci"][0], -.6)), yy + off, xs(min(q["ci"][1], .6)), yy + off, "", style=f"stroke:{c};stroke-width:2")
            b += tag("circle", cx=round(xs(q["diff"]), 1), cy=yy + off, r=5, style=f"fill:{c if q['p'] < .05 else 'var(--surface)'};stroke:{c};stroke-width:2", class_="mk", tabindex=0,
                     data_tip=f"{NAME[s]}, {st}-step, {n}: {sg(q['diff'])} (95% CI {sg(q['ci'][0])} to {sg(q['ci'][1])}), p {'< .001' if q['p'] < .001 else '= ' + pv(q['p'])}")
rows, grp = [], []
for run, n in ((NEW, "706 scenes, balanced training, 1 seed"), (OLD, "706 scenes, original mix, 1 seed"), (S3, "348 scenes, original mix, 3 seeds")):
    grp.append(len(rows)); rows.append([n])
    for g, gn in ((P5, "Pooled (5 splits)"), ("test_id", "In distribution"), ("all test", "All test splits")):
        for st in ("one", "two"):
            q = PR[run][f"{g}|{st}"]
            rows.append([f"{gn}, {st}-step", q["n"], f2(S["baselines"][f"{g}|{st}"]["proposal"]), cd(f2(q["b"])), cj(f2(q["a"])), f2(t1(run, "oracle", g, st)), f"{sg(q['diff'])} {ci(q['ci'])}", pv(q["p"])])
io, is_ = own["interaction"], sc["interaction"]
w(sec("v7 · One-step vs two-step", "After balancing, the JEPA leads on both", fig(27,
    legend([("balanced training", f"background:{J};border-radius:50%"), ("original training mix", f"background:{X};border-radius:50%"), ("hollow: not significant (p ≥ .05)", "border:2px solid var(--muted);border-radius:50%")])
    + svg(W, H, b, "JEPA minus direct per split"), "JEPA minus direct, with 95% intervals. Right of zero, the JEPA leads.")
    + tbl(10, ["", "n", "Proposal", "Direct", "JEPA ft", "Oracle", "JEPA − direct [95% CI]", "p"], rows, "One-step and two-step instructions, before and after balancing.", group=grp)
    + prose(f"<p>The JEPA's two-step lead is not clearly larger than its one-step lead: the difference between them is {sg(io['diff'])} {ci(io['ci'])} on the original test and {sg(is_['diff'])} {ci(is_['ci'])} on the harder one.</p>")))

# ---------------------------------------------------------------- mix
W, RH, T = 980, 46, 34
MOD = (("oracle", "Oracle", O), ("ft", "JEPA", J), ("direct", "Direct", D))
H = T + RH * 3 + 34
b = ""
for p, st in enumerate(("one", "two")):
    x0 = 90 + p * 460; xs = lambda v: x0 + (v - .4) / .4 * 400
    b += text(x0, 16, "One-step instructions" if st == "one" else "Two-step instructions", "start", "ttl")
    for v in (.4, .5, .6, .7, .8):
        b += line(xs(v), T - 6, xs(v), H - 30) + text(xs(v), H - 12, f2(v))
    for i, (m, n, c) in enumerate(MOD):
        q = SA[m][f"{P5}|{st}"]; yy = T + RH * (i + .5)
        if p == 0:
            b += text(x0 - 14, yy + 4, n, "end", "dl")
        tip = f"{n}, {st}-step: {f2(q['b'])} before, {f2(q['a'])} after ({sg(q['diff'])})"
        b += line(xs(q["b"]), yy, xs(q["a"]), yy, "", style=f"stroke:{c};stroke-width:3")
        b += tag("circle", cx=round(xs(q["b"]), 1), cy=yy, r=6, style=f"fill:var(--surface);stroke:{c};stroke-width:2", class_="mk", tabindex=0, data_tip=tip)
        b += tag("circle", cx=round(xs(q["a"]), 1), cy=yy, r=7, style=f"fill:{c}", class_="mk", tabindex=0, data_tip=tip)
        rgt = q["a"] > q["b"]
        b += text(xs(q["a"]) + (13 if rgt else -13), yy + 4, f2(q["a"]), "start" if rgt else "end", "val")
        b += text(xs(q["b"]) + (-13 if rgt else 13), yy + 4, f2(q["b"]), "end" if rgt else "start", "val")
rows = []
for m, n in (("oracle", "Oracle"), ("pred", "JEPA, frozen scorer"), ("ft", "JEPA, fine-tuned scorer"), ("direct", "Direct")):
    r = [n]
    for st in ("one", "two"):
        q = SA[m][f"{P5}|{st}"]; r += [f"{f2(q['b'])} → {f2(q['a'])}", f"{sg(q['diff'])} {ci(q['ci'])}"]
    for st in ("one", "two"):
        r.append(f"{PL[OLD][f'{P5}|{st}']['pick_plan'][m] * 100:.0f}% → {PL[NEW][f'{P5}|{st}']['pick_plan'][m] * 100:.0f}%")
    rows.append(r)
w(sec("v7 · Training mix", "Balancing lifted the JEPA on two-step instructions from .50 to .70", fig(28,
    legend([("JEPA", f"background:{J}"), ("Direct", f"background:{D}"), ("Oracle", f"background:{O}"), ("hollow: before balancing", "border:2px solid var(--muted);border-radius:50%")])
    + svg(W, H, b, "Selection success before and after balancing"), "Selection success before (hollow) and after (filled) balancing, pooled over five splits.")
    + tbl(11, ["Model", "One-step", "change", "Two-step", "change", "picks a plan, one-step", "picks a plan, two-step"], rows, "Original → balanced training at 706 scenes. Before balancing, direct picked a plan almost every time, which costs nothing on two-step instructions.")
    + prose(f"<p>The cost is one-step success, where the JEPA loses {f2(-SA['ft'][f'{P5}|one']['diff'])}. Overall validation slightly favours the original mix ({f2(t1(OLD, 'ft', 'val'))} vs {f2(t1(NEW, 'ft', 'val'))}), while two-step validation favours balancing "
            f"({f2(t1(OLD, 'ft', 'val', 'two'))} vs {f2(t1(NEW, 'ft', 'val', 'two'))}). We use the balanced runs because multi-step decisions are the target.</p>")))

# ---------------------------------------------------------------- scaling
W, H, T, B = 980, 250, 34, 200
y = lambda v: B - (v - .3) / .5 * (B - T)
G = [("test_id", "In distribution"), (P5, "Pooled (5 splits)"), ("test_lang", "New phrasings"), ("test_cam", "New camera")]
b = ""
for p, (g, n) in enumerate(G):
    x0 = 50 + p * 238; xa, xb = x0 + 40, x0 + 150
    b += text(x0, 16, n, "start", "ttl")
    for v in (.3, .4, .5, .6, .7, .8):
        b += line(x0, y(v), x0 + 190, y(v)) + (text(x0 - 8, y(v) + 4, f2(v), "end") if p == 0 else "")
    for m, mn, c in MOD:
        a_, b_ = t1(SM, m, g), t1(OLD, m, g)
        b += line(xa, y(a_), xb, y(b_), "", style=f"stroke:{c};stroke-width:2")
        for xx, v, sn in ((xa, a_, 348), (xb, b_, 706)):
            b += tag("circle", cx=xx, cy=round(y(v), 1), r=5, style=f"fill:{c}", class_="mk", tabindex=0, data_tip=f"{n}, {mn}, {sn} scenes: {f2(v)}")
    b += text(xa, B + 20, "348") + text(xb, B + 20, "706")
b += text(W / 2, B + 42, "training scenes", cls="dl")
rows = []
for m, n in (("oracle", "Oracle"), ("pred", "JEPA, frozen scorer"), ("ft", "JEPA, fine-tuned scorer"), ("direct", "Direct")):
    rows.append([n] + [f"{f2(t1(SM, m, g))} → {f2(t1(OLD, m, g))}" for g in ("val", "test_id", P5, "test_lang", "test_cam")])
w(sec("v7 · More data", "Doubling the training scenes helped both methods equally", fig(29,
    legend([("JEPA", f"background:{J}"), ("Direct", f"background:{D}"), ("Oracle", f"background:{O}")]) + svg(W, H, b, "Selection success at 348 and 706 training scenes"),
    f"348 vs 706 training scenes, both with the original mix, one seed. The pooled JEPA lead is {sg(PR[SM][f'{P5}|all']['diff'])} at 348 and {sg(xp['diff'])} at 706.")
    + tbl(12, ["Model", "val", "In distribution", "Pooled (5)", "New phrasings", "New camera"], rows, "348 → 706 training scenes.")))

# ---------------------------------------------------------------- verdicts
V = lambda c, p, a, t: f'<div class="verdict"><span class="pill {c}">{p}</span><div><p>{a}</p><p>{t}</p></div></div>'
di = PR[NEW]["test_id|all"]
w(sec("v7 · What it means", "Where the four hypotheses stand", '<div class="verdicts">'
  + V("yes", "Supported", "H1. The JEPA beats direct in distribution.", f"{f2(mp['a'])} vs {f2(mp['b'])} pooled (p &lt; .001). In-distribution alone, {f2(di['a'])} vs {f2(di['b'])} is not significant (p = {pv(di['p'])}); over 3 seeds at 348 scenes it was (p = .017).")
  + V("part", "Partly", "H2. The JEPA gains most on multi-step plans.", f"It now leads on two-step instructions ({sg(m2['diff'])}), but not clearly by more than on one-step ones ({sg(m1['diff'])}).")
  + V("part", "Partly", "H3. The JEPA holds up better under shifts.", f"It leads on new objects, physics, families and positions, though only new families is significant alone. It does not lead under a new camera ({f2(t1(NEW, 'ft', 'test_cam'))} vs {f2(t1(NEW, 'direct', 'test_cam'))}).")
  + V("part", "Inconclusive", "H4. The JEPA needs less labelled data.", "More scenes helped both equally, and v5's 25%-label lead of .02 on test_id came from one seed.")
  + '</div>' + prose("<h3>Limits</h3><ul><li>The 706-scene results use one seed.</li><li>We balanced the training and designed the harder test after seeing test results. Both versions are shown above.</li>"
  "<li>Compound instructions are judged on the final state, so doing the two parts in the wrong order also counts.</li><li>A direct classifier forced to use the image might close part of the gap. We have not tried one.</li>"
  "<li>All candidates are simulated in advance; there is no closed-loop re-planning.</li></ul>")))
h = "\n".join(out)
json.dump({"html": h}, open("docs/final/artifact/part5.json", "w"), ensure_ascii=False)
print(len(h))
