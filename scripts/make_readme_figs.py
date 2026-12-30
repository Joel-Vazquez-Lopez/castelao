"""Make the README figures: banner and results dot plot, light and dark. Usage: python scripts/make_readme_figs.py . results/full-2026-12-30"""
import json, os, sys

pub, res = sys.argv[1], sys.argv[2]
out = os.path.join(pub, "docs", "img")
os.makedirs(out, exist_ok=True)

TASKS = [("belebele_glg_Latn", "Belebele · reading"), ("xstorycloze_gl_fixed", "XStoryCloze · stories"),
         ("paws_gl", "PAWS · paraphrase"), ("parafrases_gl_fixed", "Parafrases"),
         ("galcola_fixed", "GalCoLA · grammar"), ("xnli_gl", "XNLI · inference"),
         ("truthfulqa_gl_mc2", "TruthfulQA mc2"), ("truthfulqa_gl_mc1", "TruthfulQA mc1"),
         ("openbookqa_gl", "OpenBookQA · science")]
MODELS = [("gemma_it", "Gemma 4 E4B-it"), ("carballo_instr3", "Carballo-Instr3 (8B)"), ("v1", "Castelao v1")]
score = {}
for m, _ in MODELS:
    r = json.load(open(os.path.join(res, m + ".bench.json")))["results"]
    score[m] = {t: r[t]["acc,none"] for t, _ in TASKS}
    score[m]["mean"] = sum(score[m].values()) / len(TASKS)

THEMES = {
    "light": dict(bg="#ffffff", text="#191919", sub="#5c5c5c", grid="#e6e6e6", band="#f4f7fb",
                  gemma="#9a9a9a", carballo="#f47230", v1="#257de0", flag="#0a8fd1"),
    "dark": dict(bg="#0d1117", text="#efefef", sub="#9c9c9c", grid="#262c36", band="#151b24",
                 gemma="#7a7a7a", carballo="#e76624", v1="#338ced", flag="#2fa8e6"),
}
FONT = "font-family=\"-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif\""


def results_svg(c):
    W, left, right, top, row = 860, 210, 40, 96, 34
    rows = [("mean", "Mean of 9 tasks")] + TASKS
    H = top + row * len(rows) + 46
    x0, x1 = 0.2, 0.9
    X = lambda v: left + (v - x0) / (x1 - x0) * (W - left - right)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" {FONT}>',
         f'<rect width="{W}" height="{H}" rx="12" fill="{c["bg"]}"/>',
         f'<text x="24" y="38" font-size="20" font-weight="700" fill="{c["text"]}">Galician benchmarks: every item, zero-shot</text>',
         f'<text x="24" y="62" font-size="13" fill="{c["sub"]}">galician_bench in lm-eval 0.4.13 · accuracy · higher is better</text>']
    # legend
    lx = 24
    for m, name in MODELS:
        s.append(f'<circle cx="{lx + 6}" cy="82" r="6" fill="{c[m if m != "carballo_instr3" else "carballo"] if m != "gemma_it" else c["gemma"]}"/>')
        s.append(f'<text x="{lx + 18}" y="86.5" font-size="13" fill="{c["text"]}">{name}</text>')
        lx += 18 + len(name) * 7.4 + 26
    # grid
    gy0, gy1 = top - 4, top + row * len(rows)
    for v in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        s.append(f'<line x1="{X(v):.1f}" y1="{gy0}" x2="{X(v):.1f}" y2="{gy1}" stroke="{c["grid"]}" stroke-width="1"/>')
        s.append(f'<text x="{X(v):.1f}" y="{gy1 + 18}" font-size="11" fill="{c["sub"]}" text-anchor="middle">{v:.1f}</text>')
    col = {"gemma_it": c["gemma"], "carballo_instr3": c["carballo"], "v1": c["v1"]}
    for i, (t, label) in enumerate(rows):
        y = top + row * i + row / 2
        if i == 0:
            s.append(f'<rect x="12" y="{top + 1}" width="{W - 24}" height="{row - 2}" rx="6" fill="{c["band"]}"/>')
        w = "700" if i == 0 else "400"
        s.append(f'<text x="{left - 16}" y="{y + 4.5}" font-size="13" font-weight="{w}" fill="{c["text"]}" text-anchor="end">{label}</text>')
        vals = [score[m][t] for m, _ in MODELS]
        s.append(f'<line x1="{X(min(vals)):.1f}" y1="{y}" x2="{X(max(vals)):.1f}" y2="{y}" stroke="{c["grid"]}" stroke-width="2"/>')
        for m, _ in MODELS:  # Castelao drawn last, on top
            v = score[m][t]
            r = 7 if m == "v1" else 6
            s.append(f'<circle cx="{X(v):.1f}" cy="{y}" r="{r}" fill="{col[m]}" stroke="{c["bg"]}" stroke-width="2">'
                     f'<title>{dict(MODELS)[m]}: {v:.3f}</title></circle>')
        v = score["v1"][t]
        best = max(vals) == v
        s.append(f'<text x="{X(max(vals)) + 14:.1f}" y="{y + 4.5}" font-size="12" font-weight="{"700" if best else "400"}" '
                 f'fill="{c["text"] if best else c["sub"]}">{v:.3f}{"" if best else ""}</text>')
    s.append(f'<text x="{W - 24}" y="{H - 10}" font-size="11" fill="{c["sub"]}" text-anchor="end">number = Castelao v1 · bold where it leads</text>')
    s.append('</svg>')
    return "\n".join(s)


def banner_svg(c):
    W, H = 860, 200
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" {FONT}>',
         '<defs><clipPath id="r"><rect width="860" height="200" rx="14"/></clipPath></defs>',
         f'<g clip-path="url(#r)"><rect width="{W}" height="{H}" fill="{c["bg"]}"/>',
         # Galician flag: a light-blue diagonal band, top-left to bottom-right, across the right side
         f'<polygon points="590,0 680,0 930,200 840,200" fill="{c["flag"]}" opacity="0.9"/></g>',
         f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="14" fill="none" stroke="{c["grid"]}"/>',
         f'<text x="44" y="96" font-size="58" font-weight="800" letter-spacing="-1" fill="{c["text"]}">Castelao</text>',
         f'<text x="46" y="132" font-size="20" font-style="italic" fill="{c["sub"]}">Un modelo de linguaxe para o galego.</text>',
         f'<text x="46" y="166" font-size="14" fill="{c["sub"]}">Gemma 4 E4B + a 99 MB Galician adapter · trained on free Kaggle GPUs · runs on a laptop</text>',
         '</svg>']
    return "\n".join(s)


for mode, c in THEMES.items():
    open(os.path.join(out, f"results-{mode}.svg"), "w").write(results_svg(c))
    open(os.path.join(out, f"banner-{mode}.svg"), "w").write(banner_svg(c))
print({m: round(score[m]["mean"], 3) for m, _ in MODELS})
