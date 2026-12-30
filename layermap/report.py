"""Save and load layer maps: JSON (all numbers), PNG heatmap, markdown summary."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from layermap.map import LayerMap, select_targets  # noqa: E402
from layermap.stats import normalize  # noqa: E402

ARRAYS = ("ablation", "ablation_relative", "ci_low", "ci_high", "gradient")
UNSTABLE = 0.5


def _num(x: float):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def _stem(m: LayerMap) -> str:
    return f"{m.model_id.replace('/', '__')}@{m.revision[:12]}"


def to_json(m: LayerMap) -> dict:
    d = {"model_id": m.model_id, "revision": m.revision, "parts": [list(p) for p in m.parts],
         "skills": m.skills, "n_items": m.n_items,
         "stability": {k: _num(v) for k, v in m.stability.items()},
         "agreement": {k: _num(v) for k, v in m.agreement.items()}}
    for f in ARRAYS:
        d[f] = {k: [_num(x) for x in v] for k, v in getattr(m, f).items()}
    return d


def load_map(path) -> LayerMap:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    nan = lambda v: float("nan") if v is None else v  # noqa: E731
    arrays = {f: {k: np.array([nan(x) for x in v], dtype=float) for k, v in d[f].items()} for f in ARRAYS}
    return LayerMap(d["model_id"], d["revision"], [tuple(p) for p in d["parts"]], d["skills"],
                    stability={k: nan(v) for k, v in d["stability"].items()},
                    agreement={k: nan(v) for k, v in d["agreement"].items()}, n_items=d["n_items"], **arrays)


def _heatmap(m: LayerMap, path: Path) -> None:
    grid = np.stack([normalize(m.ablation[s]) for s in m.skills], axis=1)
    fig, ax = plt.subplots(figsize=(1.2 * len(m.skills) + 2, 0.22 * len(m.parts) + 1.5))
    im = ax.imshow(grid, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(m.skills)), m.skills, rotation=45, ha="right")
    ax.set_yticks(range(len(m.parts)), [f"L{l} {k}" for l, k in m.parts], fontsize=6)
    ax.set_title(f"{m.model_id}\nablation, normalized per skill", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _markdown(m: LayerMap) -> str:
    lines = [f"# Layer map: {m.model_id}", "", f"Revision `{m.revision}`; {len(m.parts)} parts.", "",
             "| skill | items | stability | ablation–gradient agreement | most specific parts |",
             "|---|---|---|---|---|"]
    for s in m.skills:
        st = m.stability[s]
        flag = "" if (st is not None and not math.isnan(st) and st >= UNSTABLE) else " (unstable: add items)"
        ag = m.agreement[s]
        tops = ", ".join(f"L{l} {k}" for l, k in select_targets(m, s, 5))
        lines.append(f"| {s} | {m.n_items[s]} | {st:.2f}{flag} | "
                     f"{'—' if ag is None or math.isnan(ag) else f'{ag:.2f}'} | {tops} |")
    return "\n".join(lines) + "\n"


def save_map(m: LayerMap, out_dir) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = _stem(m)
    paths = {"json": out / f"{stem}.json", "png": out / f"{stem}.png", "md": out / f"{stem}.md"}
    paths["json"].write_text(json.dumps(to_json(m), indent=1), encoding="utf-8")
    _heatmap(m, paths["png"])
    paths["md"].write_text(_markdown(m), encoding="utf-8")
    return paths
