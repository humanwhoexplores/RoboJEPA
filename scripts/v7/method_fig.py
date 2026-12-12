"""Method figure for the final report, in the style of the midterm architecture diagram (SVG -> PDF).
-> docs/final/report_tex/figures/fig_method.pdf (+ .svg). Needs cairosvg:
   uvx --with cairosvg python scripts/v7/method_fig.py"""
import base64, html, os
EX = os.environ.get("EXAMPLE", "compound")  # compound (report) or drawer (slides)

FIG = "docs/final/report_tex/figures"
C = dict(ink="#19202c", ink2="#485263", muted="#768092", line="#dfe3ea", tint="#eef1f6", surface="#ffffff",
         jepa="#2a78d6", direct="#eb6834", patch="#b9c3d2", act="#d79a2b", text="#8a5cc7", bad="#c2413b")
BODY, MONO = "Noto Sans, DejaVu Sans, sans-serif", "DejaVu Sans Mono, monospace"
STY = {"d1": f"fill:{C['ink']};font:600 12.5px {BODY}", "d2": f"fill:{C['muted']};font:10.5px {MONO}",
       "d3": f"fill:{C['ink']};font:11px {MONO}", "dloss": f"fill:{C['bad']};font:600 11px {MONO}",
       "h": "font:700 15px " + BODY}
out = []
w = out.append


def img(name):
    return "data:image/jpeg;base64," + base64.b64encode(open(f"{FIG}/{name}.jpg", "rb").read()).decode()


def txt(x, y, t, cls="d1", anchor="middle", color=None):
    st = STY[cls] + (f";fill:{color}" if color else "")
    w(f'<text x="{x}" y="{y}" text-anchor="{anchor}" style="{st}">{html.escape(t)}</text>')


def box(x, y, bw, bh, t, sub="", kind=None):
    col = {"jepa": C["jepa"], "direct": C["direct"]}.get(kind)
    fill = C["tint"] if kind == "frozen" else C["surface"]
    w(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="7" fill="{fill}" stroke="{col or C["line"]}" stroke-width="{1.8 if col else 1}"/>')
    txt(x + bw / 2, y + bh / 2 + (-2 if sub else 4.5), t, "d1", color=col)
    if sub: txt(x + bw / 2, y + bh / 2 + 12, sub, "d2")


def arrow(pts, faded=False):
    d = "".join(("L" if i else "M") + f"{x},{y}" for i, (x, y) in enumerate(pts))
    w(f'<path d="{d}" fill="none" stroke="{C["muted"]}" stroke-width="1.4" marker-end="url(#ah)" opacity="{0.35 if faded else 1}"/>')


def grid(x, y, sz=34, pred=False):
    n, g = 4, 1.5; c = (sz - g * (n - 1)) / n
    for i in range(n):
        for j in range(n):
            w(f'<rect x="{x + i * (c + g):.1f}" y="{y + j * (c + g):.1f}" width="{c:.1f}" height="{c:.1f}" rx="1.5" '
              f'fill="{C["jepa"] if pred else C["patch"]}" opacity="{0.6 if pred else 1}"/>')


def chip(x, y, cw, t, kind):
    w(f'<rect x="{x}" y="{y}" width="{cw}" height="20" rx="10" fill="{C["surface"]}" stroke="{C[kind]}" stroke-width="1.6"/>')
    txt(x + cw / 2, y + 14, t, "d3")


def frame(x, y, sz, name, faded=False):
    w(f'<g opacity="{0.3 if faded else 1}"><image href="{img(name)}" x="{x}" y="{y}" width="{sz}" height="{sz}"/>'
      f'<rect x="{x}" y="{y}" width="{sz}" height="{sz}" rx="4" fill="none" stroke="{C["line"]}"/></g>')


def loss(x, y1, y2, t, side="end"):
    w(f'<line x1="{x}" x2="{x}" y1="{y1}" y2="{y2}" stroke="{C["bad"]}" stroke-width="1.8" stroke-dasharray="5 4"/>')
    txt(x - 8 if side == "end" else x + 8, (y1 + y2) / 2 + 4, t, "dloss", side)


FS, FX = 84, [30, 300, 570]
FR = [f"{EX}_start", f"{EX}_mid", f"{EX}_final"]
A1, A2 = ("action 1: place can", "action 2: drop lemon") if EX == "compound" else ("action 1: open drawer", "action 2: drop can in")
OUTN = "fig_method" if EX == "compound" else f"fig_method_{EX}"


def filmstrip(y0, used, labels):
    for i, t in enumerate(labels):
        txt(FX[i] + FS / 2, y0 - 8, t, "d2")
        frame(FX[i], y0, FS, FR[i], not used[i])
    for i in (0, 1):
        arrow([(FX[i] + FS + 10, y0 + 42), (FX[i + 1] - 10, y0 + 42)], faded=not used[i + 1])
        txt((FX[i] + FS + FX[i + 1]) / 2, y0 + 34, f"action {i + 1} simulated", "d2")


def encode(i, y0, lab):
    x = FX[i]
    arrow([(x + 42, y0 + FS + 2), (x + 42, y0 + FS + 14)])
    box(x - 3, y0 + FS + 14, 90, 34, "DINOv2-S", "frozen", "frozen")
    arrow([(x + 42, y0 + FS + 48), (x + 42, y0 + FS + 60)])
    grid(x + 25, y0 + FS + 62)
    txt(x + 19, y0 + FS + 83, lab, "d1", "end")


W = 1000
# ------------------------------------------------------------------ (a) JEPA
Y = 0
txt(20, Y + 20, "(a) JEPA world model (ours): predict the latent after every action, then check the instruction", "h", "start", C["jepa"])
fy = Y + 48
filmstrip(fy, [1, 1, 1], ["start frame", "after action 1 (simulated)", "after action 2 (simulated)"])
for i, l in enumerate(["z₀", "z₁", "z₂"]): encode(i, fy, l)
gy = fy + FS + 62          # top of true grids
py = gy + 78               # predictor row (box top)
for i, (bx, act) in enumerate([(140, A1), (410, A2)]):
    src, dst = FX[i], FX[i + 1]
    if i == 0: arrow([(src + 42, gy + 36), (src + 42, py + 20), (bx, py + 20)])
    else: arrow([(src + 59, py + 20), (bx, py + 20)])
    chip(bx - 12, py - 32, 164, act, "act"); arrow([(bx + 70, py - 12), (bx + 70, py)])
    box(bx, py, 140, 40, "Predictor fθ", "", "jepa")
    arrow([(bx + 140, py + 20), (dst + 22, py + 20)])
    grid(dst + 25, py + 3, pred=True)
    txt(dst + 42, py + 54, f"ẑ{'₁₂'[i]} predicted", "d1")
    loss(dst + 42, gy + 36, py + 2, "MSE")
sx = 730
arrow([(FX[2] + 59, py + 20), (sx, py + 20)])
chip(sx + 15, py - 32, 100, "instruction", "text"); arrow([(sx + 65, py - 12), (sx + 65, py)])
box(sx, py, 130, 40, "Scorer sφ", "", "jepa")
arrow([(sx + 130, py + 20), (sx + 150, py + 20)]); txt(sx + 152, py + 24, "p(success)", "d1", "start")
loss(sx + 185, py + 30, py + 58, "BCE", "start"); txt(sx + 185, py + 72, "label: satisfied?", "d2")
HA = py + 84
# ------------------------------------------------------------------ (b) Direct
w(f'<line x1="20" x2="{W - 20}" y1="{HA + 4}" y2="{HA + 4}" stroke="{C["line"]}"/>')
Y = HA + 10
txt(20, Y + 20, "(b) Direct classifier (baseline): one yes/no per candidate, no prediction", "h", "start", C["direct"])
fy = Y + 48
filmstrip(fy, [1, 0, 0], ["start frame", "after action 1 (not used)", "after action 2 (not used)"])
encode(0, fy, "z₀")
gy = fy + FS + 62
dx, dy = 250, gy - 6
arrow([(FX[0] + 59, gy + 17), (dx, gy + 17)])
for t, k, x, cw in [(A1, "act", dx - 14, 164), (A2, "act", dx + 156, 164), ("instruction", "text", dx + 326, 96)]:
    chip(x, dy - 34, cw, t, k); arrow([(x + cw / 2, dy - 14), (x + cw / 2, dy)])
box(dx, dy, 390, 46, "Direct classifier gψ", "sees only the start frame and the candidate", "direct")
arrow([(dx + 390, gy + 17), (sx + 130 + 20, gy + 17)]); txt(sx + 152, gy + 21, "p(success)", "d1", "start")
loss(sx + 185, gy + 27, gy + 55, "BCE", "start"); txt(sx + 185, gy + 69, "label: satisfied?", "d2")
HB = gy + 82
# ------------------------------------------------------------------ legend
ly = HB + 8
w(f'<rect x="20" y="{ly}" width="28" height="14" rx="3" fill="{C["tint"]}" stroke="{C["line"]}"/>'); txt(54, ly + 11, "frozen encoder", "d3", "start")
w(f'<rect x="180" y="{ly}" width="28" height="14" rx="3" fill="none" stroke="{C["ink2"]}" stroke-width="1.5"/>'); txt(214, ly + 11, "trained network", "d3", "start")
grid(350, ly - 1, 16); txt(372, ly + 11, "true features", "d3", "start")
grid(490, ly - 1, 16, pred=True); txt(512, ly + 11, "predicted features", "d3", "start")
w(f'<line x1="660" x2="690" y1="{ly + 7}" y2="{ly + 7}" stroke="{C["bad"]}" stroke-width="1.8" stroke-dasharray="5 4"/>'); txt(698, ly + 11, "training loss", "d3", "start")
H = ly + 22

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {W} {H}" width="{W}" height="{H}">'
       f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
       f'<path d="M0,0L10,5L0,10z" fill="{C["muted"]}"/></marker></defs>'
       f'<rect width="{W}" height="{H}" fill="white"/>' + "".join(out) + "</svg>")
open(f"{FIG}/{OUTN}.svg", "w").write(svg)
import cairosvg
cairosvg.svg2png(bytestring=svg.encode(), write_to=f"{FIG}/{OUTN}.png", output_width=2400)
cairosvg.svg2pdf(bytestring=svg.encode(), write_to=f"{FIG}/{OUTN}.pdf")
print("ok", W, H)
