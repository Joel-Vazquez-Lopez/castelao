import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = sys.argv[1]
plt.rcParams["font.family"] = "Arial"
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#a3a3a3"

fig = plt.figure(figsize=(16, 9), dpi=150, facecolor=SURF)
fig.text(0.04, 0.93, "Castelao v1: a Galician chat model trained only on free Kaggle GPUs",
         fontsize=26, weight="bold", color=INK)
fig.text(0.04, 0.885, "Gemma 4 E4B + a 99 MB Galician add-on  ·  ~28 GPU-hours on 2× T4 for the whole project  ·  "
         "the add-on itself trained in 36 minutes", fontsize=14, color=INK2)

# ---------- panel 1: how it works ----------
ax = fig.add_axes([0.03, 0.12, 0.30, 0.62]); ax.set_xlim(-0.3, 10.3); ax.set_ylim(0, 9); ax.axis("off")
fig.text(0.04, 0.785, "1  How it works", fontsize=17, weight="bold", color=INK)

def box(x, y, w, h, text, edge, fill="#ffffff", weight="normal", size=13):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.25",
                                linewidth=2, edgecolor=edge, facecolor=fill))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, weight=weight)

def arrow(x0, y0, x1, y1, label=None, lx=0, ly=0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=18, linewidth=2, color=INK2))
    if label:
        ax.text((x0 + x1) / 2 + lx, (y0 + y1) / 2 + ly, label, fontsize=12, color=INK2, ha="center")

box(2.0, 7.5, 6.0, 1.2, "Your message", INK2)
arrow(5, 7.5, 5, 6.6)
box(1.5, 5.2, 7.0, 1.4, "Is it Galician?\n(language detector, GlotLID)", INK2)
arrow(3.2, 5.2, 2.2, 3.7, "yes", -0.6, 0)
arrow(6.8, 5.2, 7.8, 3.7, "no", 0.6, 0)
box(0.0, 1.6, 4.6, 2.1, "Gemma 4\n+ Galician add-on\n(trained on 4,816\nGalician conversations)", BLUE, "#eaf2fc", size=12)
box(5.4, 1.6, 4.6, 2.1, "Gemma 4\nexactly as Google\nreleased it", GRAY, "#f4f4f4", size=12)
ax.text(5, 0.6, "Other languages are never touched.", fontsize=12, color=INK2, ha="center", style="italic")

# ---------- panel 2: results ----------
def hbars(rect, title, rows, xmax, note):
    a = fig.add_axes(rect, facecolor=SURF)
    names = [r[0] for r in rows][::-1]; vals = [r[1] for r in rows][::-1]; cols = [r[2] for r in rows][::-1]
    a.barh(names, vals, color=cols, height=0.55, edgecolor=SURF, linewidth=2)
    for i, v in enumerate(vals):
        a.text(v + xmax * 0.015, i, f"{v:g}%", va="center", fontsize=13, color=INK, weight="bold")
    a.set_xlim(0, xmax); a.set_xticks([])
    for s in ("top", "right", "bottom"):
        a.spines[s].set_visible(False)
    a.spines["left"].set_color(GRID)
    a.tick_params(axis="y", length=0, labelsize=13, labelcolor=INK)
    a.set_title(title, loc="left", fontsize=14, color=INK, pad=8)
    a.text(0, -0.95, note, transform=a.get_yaxis_transform(), fontsize=11, color=INK2)
    return a

fig.text(0.37, 0.785, "2  What it does", fontsize=17, weight="bold", color=INK)
hbars([0.46, 0.50, 0.19, 0.20], "Answers Galician questions in Galician",
      [("Gemma 4 alone", 15.5, GRAY), ("Castelao v1", 90.5, BLUE), ("Carballo-Instr3 (8B)", 94.5, ORANGE)], 112,
      "Gemma alone mostly answers in\nPortuguese or Spanish")
hbars([0.46, 0.17, 0.19, 0.17], "Answers that get stuck repeating",
      [("Castelao v1", 1.5, BLUE), ("Carballo-Instr3 (8B)", 46.0, ORANGE)], 112,
      "Same 200 questions, same settings")
fig.text(0.37, 0.045, "Carballo-Instr3 still leads the multiple-choice\nbenchmarks (0.475 vs 0.424).", fontsize=12, color=INK2)

# ---------- panel 3: finding ----------
fig.text(0.70, 0.785, "3  What we found", fontsize=17, weight="bold", color=INK)
fig.text(0.70, 0.735, "We mapped where Galician \"lives\" in the model,\nthen trained those parts vs random parts.",
         fontsize=13, color=INK, va="top")
a = fig.add_axes([0.72, 0.26, 0.25, 0.38], facecolor=SURF)
rows = [("mapped\nparts", 0.217, BLUE), ("random\nset 1", 0.362, GRAY), ("random\nset 2", 0.235, GRAY),
        ("random\nset 3", 0.248, GRAY)]
a.bar([r[0] for r in rows], [r[1] for r in rows], color=[r[2] for r in rows], width=0.6, edgecolor=SURF, linewidth=2)
for i, r in enumerate(rows):
    a.text(i, r[1] + 0.008, f"{r[1]:.2f}", ha="center", fontsize=12, color=INK, weight="bold")
a.set_ylim(0, 0.42); a.set_yticks([])
for s in ("top", "right", "left"):
    a.spines[s].set_visible(False)
a.spines["bottom"].set_color(GRID)
a.tick_params(axis="x", length=0, labelsize=12, labelcolor=INK)
a.set_title("Galician gained (bits per character saved)", loc="left", fontsize=12, color=INK2, pad=8)
fig.text(0.70, 0.13, "The mapped parts gained the least:\nwhere a skill is used is not\nwhere training it helps.",
         fontsize=13, color=INK, weight="bold", va="top")

fig.savefig(OUT, facecolor=SURF)
print(OUT)
