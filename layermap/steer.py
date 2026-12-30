"""Find the direction inside the model that separates Galician from close languages, and push
generation along it (activation steering: no training, one vector per layer, can be switched off)."""
from __future__ import annotations

from contextlib import contextmanager

import torch

from layermap.parts import decoder_layers


def _hidden(output):
    return output[0] if isinstance(output, tuple) else output


def mean_states(model, tok, texts: list[str], batch_size: int = 8) -> torch.Tensor:
    """Mean output of every decoder layer over all real (non-padding) tokens: [layers, hidden]."""
    _, layers = decoder_layers(model)
    sums = [None] * len(layers)
    count = 0
    mask_holder = {}

    def hook(i):
        def f(_m, _inp, out):
            h = _hidden(out).float()
            m = mask_holder["m"].to(h.device).unsqueeze(-1)
            s = (h * m).sum(dim=(0, 1)).cpu()
            sums[i] = s if sums[i] is None else sums[i] + s
        return f

    hs = [layer.register_forward_hook(hook(i)) for i, layer in enumerate(layers)]
    side, pad = tok.padding_side, tok.pad_token
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dev = model.get_input_embeddings().weight.device
    try:
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i : i + batch_size], return_tensors="pt", padding=True)
            mask_holder["m"] = enc["attention_mask"].float()
            count += int(enc["attention_mask"].sum())
            with torch.no_grad():
                model(**{k: v.to(dev) for k, v in enc.items()}, use_cache=False)
    finally:
        for h in hs:
            h.remove()
        tok.padding_side, tok.pad_token = side, pad
    return torch.stack(sums) / count


def language_directions(model, tok, target: list[str], others: list[str], batch_size: int = 8) -> torch.Tensor:
    """Per layer: mean state on the target language minus mean state on the others."""
    return mean_states(model, tok, target, batch_size) - mean_states(model, tok, others, batch_size)


@contextmanager
def steering(model, layer: int, vector: torch.Tensor, strength: float):
    """Add strength * vector to the output of one decoder layer, at every position, while inside."""
    _, layers = decoder_layers(model)
    block = layers[layer]
    p = next(block.parameters())
    v = (vector * strength).to(device=p.device, dtype=p.dtype)

    def hook(_m, _inp, out):
        if isinstance(out, tuple):
            return (out[0] + v.to(out[0].device),) + tuple(out[1:])
        return out + v.to(out.device)

    h = block.register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()
