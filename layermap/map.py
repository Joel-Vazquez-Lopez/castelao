"""The layer map: per part and skill, how much the skill depends on that part."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from layermap.parts import Part
from layermap.stats import agreement, bootstrap_ci, contrast_score, normalize, split_half


@dataclass(eq=False)
class LayerMap:
    model_id: str
    revision: str
    parts: list[tuple[int, str]]
    skills: list[str]
    ablation: dict[str, np.ndarray]           # contrast score, Δ bits/char
    ablation_relative: dict[str, np.ndarray]  # ablation ÷ mean unablated bits/char of the skill items
    ci_low: dict[str, np.ndarray]
    ci_high: dict[str, np.ndarray]
    gradient: dict[str, np.ndarray]           # skill/contrast gradient-norm ratio; empty if not measured
    stability: dict[str, float]               # split-half Spearman of the ablation scores
    agreement: dict[str, float]               # Spearman between ablation and gradient
    n_items: dict[str, int]                   # skill items per skill


def build_map(model_id: str, revision: str, parts: list[Part],
              deltas: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
              grads: dict[str, np.ndarray] | None = None, n_boot: int = 1000) -> LayerMap:
    grads = grads or {}
    skills = list(deltas)
    abl, rel, lo, hi, stab, agr, n = {}, {}, {}, {}, {}, {}, {}
    for s in skills:
        d_s, d_c, base = deltas[s]
        abl[s] = contrast_score(d_s, d_c)
        rel[s] = abl[s] / float(np.mean(base))
        lo[s], hi[s] = bootstrap_ci(d_s, d_c, n_boot=n_boot)
        stab[s] = split_half(d_s, d_c)
        agr[s] = agreement(abl[s], grads[s]) if s in grads else float("nan")
        n[s] = int(len(d_s))
    return LayerMap(model_id, revision, [(p.layer, p.kind) for p in parts], skills, abl, rel, lo, hi,
                    dict(grads), stab, agr, n)


def specificity(m: LayerMap, skill: str) -> np.ndarray:
    """Normalized ablation of `skill` minus the highest normalized ablation of any other skill."""
    if skill not in m.skills:
        raise ValueError(f"unknown skill {skill!r}; map has {m.skills}")
    own = normalize(m.ablation[skill])
    others = [normalize(m.ablation[s]) for s in m.skills if s != skill]
    return own - np.max(others, axis=0) if others else own


def select_targets(m: LayerMap, skill: str, k: int) -> list[tuple[int, str]]:
    """The k parts most specific to `skill`, best first."""
    order = np.argsort(-specificity(m, skill), kind="stable")
    return [m.parts[i] for i in order[:k]]
