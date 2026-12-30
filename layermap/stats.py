"""Statistics for layer maps. Inputs are [items, parts] arrays of Δ bits per character."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def contrast_score(d_skill: np.ndarray, d_contrast: np.ndarray) -> np.ndarray:
    """Per part: mean Δ on skill items minus mean Δ on contrast items."""
    return d_skill.mean(axis=0) - d_contrast.mean(axis=0)


def bootstrap_ci(d_skill: np.ndarray, d_contrast: np.ndarray, n_boot: int = 1000,
                 seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """95% range per part, resampling skill and contrast items independently."""
    rng = np.random.default_rng(seed)
    ns, nc = len(d_skill), len(d_contrast)
    boots = np.empty((n_boot, d_skill.shape[1]))
    for b in range(n_boot):
        boots[b] = contrast_score(d_skill[rng.integers(0, ns, ns)], d_contrast[rng.integers(0, nc, nc)])
    return np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)


def agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation across parts (nan if either is constant)."""
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def split_half(d_skill: np.ndarray, d_contrast: np.ndarray, seed: int = 0) -> float:
    """Spearman across parts between scores from two random halves of the items."""
    rng = np.random.default_rng(seed)
    ps, pc = rng.permutation(len(d_skill)), rng.permutation(len(d_contrast))
    hs, hc = len(ps) // 2, len(pc) // 2
    a = contrast_score(d_skill[ps[:hs]], d_contrast[pc[:hc]])
    b = contrast_score(d_skill[ps[hs:]], d_contrast[pc[hc:]])
    return agreement(a, b)


def normalize(scores: np.ndarray) -> np.ndarray:
    """Divide by the largest absolute value; all-zero input stays zero."""
    m = np.max(np.abs(scores)) if scores.size else 0.0
    return scores / m if m > 0 else np.zeros_like(scores, dtype=float)
