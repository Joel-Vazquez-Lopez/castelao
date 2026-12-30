"""The two measurements per part: ablation (switch it off) and gradient size."""
from __future__ import annotations

import math

import numpy as np
import torch

from layermap.parts import Part, ablate
from layermap.probes import ProbeItem, ProbeSet
from layermap.score import batch_target_nats, bits_per_char


def _halves(items: list[ProbeItem]) -> tuple[list[ProbeItem], list[ProbeItem]]:
    return [i for i in items if i.role == "skill"], [i for i in items if i.role == "contrast"]


def ablation_deltas(model, tokenizer, probes: ProbeSet, parts: list[Part], batch_size: int = 8,
                    max_length: int | None = None, progress=None
                    ) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per skill: (Δbpc of skill items [items, parts], Δbpc of contrast items, unablated bpc of skill items)."""
    order = [(s, *_halves(items)) for s, items in probes.items()]
    flat = [i for _, sk, co in order for i in sk + co]
    base = bits_per_char(model, tokenizer, flat, batch_size, max_length)
    deltas = np.empty((len(flat), len(parts)))
    for j, part in enumerate(parts):
        with ablate(part):
            deltas[:, j] = bits_per_char(model, tokenizer, flat, batch_size, max_length) - base
        if progress:
            progress(j + 1, len(parts))
    out, k = {}, 0
    for skill, sk, co in order:
        ns, nc = len(sk), len(co)
        out[skill] = (deltas[k : k + ns], deltas[k + ns : k + ns + nc], base[k : k + ns])
        k += ns + nc
    return out


def _mean_grad_norms(model, tokenizer, items, parts, batch_size, max_length) -> np.ndarray:
    """Mean gradient norm per part. Each gradient is measured and freed as soon as it arrives:
    keeping them all until the backward pass ends needs as much memory again as the parts' weights."""
    owners: dict[torch.nn.Parameter, list[int]] = {}
    for j, part in enumerate(parts):
        for p in part.module.parameters():
            owners.setdefault(p, []).append(j)
    sq = np.zeros(len(parts))

    def take(p):
        sq[owners[p]] += float(p.grad.float().pow(2).sum())
        p.grad = None

    total = np.zeros(len(parts))
    model.zero_grad(set_to_none=True)
    hooks = [p.register_post_accumulate_grad_hook(take) for p in owners]
    try:
        for i in range(0, len(items), batch_size):
            batch = items[i : i + batch_size]
            sq[:] = 0
            nats = batch_target_nats(model, tokenizer, batch, max_length)
            chars = torch.tensor([len(it.target) for it in batch], device=nats.device, dtype=nats.dtype)
            (nats / chars / math.log(2)).sum().backward()
            total += np.sqrt(sq) * len(batch)
    finally:
        for h in hooks:
            h.remove()
    return total / len(items)


def gradient_scores(model, tokenizer, probes: ProbeSet, parts: list[Part], batch_size: int = 4,
                    max_length: int | None = None) -> dict[str, np.ndarray]:
    """Per skill: mean gradient norm per part on skill items ÷ the same on contrast items."""
    flags = {p: p.requires_grad for p in model.parameters()}
    was_training = model.training
    part_params = {p for part in parts for p in part.module.parameters()}
    try:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(p in part_params)
        out = {}
        for skill, items in probes.items():
            sk, co = _halves(items)
            g_s = _mean_grad_norms(model, tokenizer, sk, parts, batch_size, max_length)
            g_c = _mean_grad_norms(model, tokenizer, co, parts, batch_size, max_length)
            out[skill] = g_s / np.where(g_c > 0, g_c, np.nan)
        return out
    finally:
        model.zero_grad(set_to_none=True)
        for p, f in flags.items():
            p.requires_grad_(f)
        model.train(was_training)
