"""Weight blending: model <- (1 - alpha) * model + alpha * other, parameter by parameter.

Used to mix Gemma's base and instruct models (same architecture) without saving a merged copy:
the other model is loaded on CPU, blended into the loaded one wherever it lives, then dropped."""
from __future__ import annotations

import torch


def parse_blend(spec: str) -> tuple[str, str | None, float]:
    """'repo@revision:alpha' or 'local/dir:alpha'."""
    where, alpha = spec.rsplit(":", 1)
    repo, _, rev = where.partition("@")
    return repo, (rev or None), float(alpha)


@torch.no_grad()
def blend_into(model, other, alpha: float) -> int:
    mine, theirs = dict(model.named_parameters()), dict(other.named_parameters())
    if set(mine) != set(theirs) or any(mine[k].shape != theirs[k].shape for k in mine):
        raise ValueError("models do not match: different parameter names or shapes")
    for k, p in mine.items():
        p.mul_(1 - alpha).add_(theirs[k].to(p.device, p.dtype), alpha=alpha)
    return len(mine)


def blend_from(model, repo: str, revision: str | None, alpha: float, dtype) -> int:
    from transformers import AutoModelForCausalLM

    other = AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=dtype, device_map="cpu")
    try:
        return blend_into(model, other, alpha)
    finally:
        del other
