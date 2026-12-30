"""Find each decoder layer's attention and MLP parts, and switch one off."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from itertools import combinations
from typing import Iterator

import torch
from torch import nn

LAYER_PATHS = ("model.model.layers", "model.model.language_model.layers",
               "model.language_model.model.layers", "model.transformer.h")
ATTN_NAMES = ("self_attn", "attn")
MLP_NAMES = ("mlp",)
OUT_NAMES = ("o_proj", "out_proj", "c_proj", "dense")  # attention output projection


@dataclass(frozen=True, eq=False)
class Part:
    layer: int
    kind: str                            # "attn", "mlp", or for heads "attn.h3", "attn.h0+3", "attn.-h3"
    name: str
    module: nn.Module
    heads: tuple[int, ...] | None = None  # switch off only these heads of an attention part


def _get(obj, dotted: str):
    for attr in dotted.split("."):
        obj = getattr(obj, attr, None)
        if obj is None:
            return None
    return obj


def decoder_layers(model: nn.Module) -> tuple[str, nn.ModuleList]:
    """(dotted path, the list of decoder layers)."""
    for path in LAYER_PATHS:
        rel = path.removeprefix("model.")
        layers = _get(model, rel)
        if isinstance(layers, (nn.ModuleList, list)) and len(layers) > 0:
            return rel, layers
    raise ValueError(f"no decoder layers found; tried {', '.join(LAYER_PATHS)}")


def find_parts(model: nn.Module) -> list[Part]:
    """All (layer, attn|mlp) parts, ordered by layer, attention before MLP."""
    rel, layers = decoder_layers(model)
    parts = []
    for i, block in enumerate(layers):
        for kind, names in (("attn", ATTN_NAMES), ("mlp", MLP_NAMES)):
            name = next((n for n in names if isinstance(getattr(block, n, None), nn.Module)), None)
            if name is None:
                raise ValueError(f"layer {i} at {rel} has none of {names}")
            parts.append(Part(i, kind, f"{rel}.{i}.{name}", getattr(block, name)))
    return parts


def _out_proj(attn: nn.Module) -> nn.Linear:
    for n in OUT_NAMES:
        m = getattr(attn, n, None)
        if isinstance(m, nn.Linear):
            return m
    raise ValueError(f"attention module has none of {OUT_NAMES}")


def _head_dim(attn: nn.Module) -> int:
    d = getattr(attn, "head_dim", None)
    if not d:
        raise ValueError("attention module has no head_dim")
    return int(d)


def head_parts(model: nn.Module, layers: list[int]) -> list[Part]:
    """For each layer: the whole attention part, each head, every pair of heads, and all heads but one."""
    attn = {p.layer: p for p in find_parts(model) if p.kind == "attn"}
    out = []
    for layer in layers:
        if layer not in attn:
            raise ValueError(f"no attention part in layer {layer}")
        a = attn[layer]
        n = _out_proj(a.module).in_features // _head_dim(a.module)
        out.append(a)
        out += [Part(layer, f"attn.h{h}", a.name, a.module, (h,)) for h in range(n)]
        out += [Part(layer, f"attn.h{i}+{j}", a.name, a.module, (i, j)) for i, j in combinations(range(n), 2)]
        out += [Part(layer, f"attn.-h{h}", a.name, a.module, tuple(k for k in range(n) if k != h)) for h in range(n)]
    return out


def _zero(output):
    if isinstance(output, tuple):
        return (torch.zeros_like(output[0]),) + output[1:]
    return torch.zeros_like(output)


@contextmanager
def ablate(part: Part) -> Iterator[None]:
    """Within the block, the part's output is zero, so the residual stream passes it by."""
    if part.heads is not None:  # zero those heads' slices of the input to the output projection
        d = _head_dim(part.module)

        def cut(_m, args):
            x = args[0].clone()
            for h in part.heads:
                x[..., h * d : (h + 1) * d] = 0
            return (x, *args[1:])

        handle = _out_proj(part.module).register_forward_pre_hook(cut)
    else:
        handle = part.module.register_forward_hook(lambda _m, _i, out: _zero(out))
    try:
        yield
    finally:
        handle.remove()
