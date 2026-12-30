import pytest
import torch
from torch import nn

from layermap.parts import ablate, find_parts

IDS = torch.tensor([[1, 15, 200, 3000, 42, 7]])


def logits(model):
    with torch.no_grad():
        return model(IDS).logits.clone()


def test_tiny_llama_parts(tiny):
    model, _ = tiny
    parts = find_parts(model)
    assert len(parts) == 2 * model.config.num_hidden_layers
    assert (parts[0].layer, parts[0].kind) == (0, "attn")
    assert (parts[1].layer, parts[1].kind) == (0, "mlp")


def test_ablate_changes_logits(tiny):
    model, _ = tiny
    base = logits(model)
    with ablate(find_parts(model)[1]):
        assert not torch.allclose(logits(model), base)


def test_restored_after_exit(tiny):
    model, _ = tiny
    base = logits(model)
    with ablate(find_parts(model)[0]):
        pass
    assert torch.equal(logits(model), base)


def test_restored_after_exception(tiny):
    model, _ = tiny
    base = logits(model)
    with pytest.raises(RuntimeError):
        with ablate(find_parts(model)[0]):
            raise RuntimeError("boom")
    assert torch.equal(logits(model), base)


def test_unknown_architecture():
    with pytest.raises(ValueError, match="model.model.layers"):
        find_parts(nn.Linear(2, 2))


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Linear(2, 2)
        self.mlp = nn.Linear(2, 2)


def test_wrapped_layers_found():
    wrapper = nn.Module()
    wrapper.model = nn.Module()
    wrapper.model.language_model = nn.Module()
    wrapper.model.language_model.layers = nn.ModuleList([_Block(), _Block(), _Block()])
    parts = find_parts(wrapper)
    assert [(p.layer, p.kind) for p in parts][-1] == (2, "mlp")
    assert parts[0].name == "model.language_model.layers.0.self_attn"


def test_head_parts_for_one_layer(tiny):
    from layermap.parts import head_parts

    model, _ = tiny
    n = model.config.num_attention_heads
    parts = head_parts(model, [0])
    kinds = [p.kind for p in parts]
    assert kinds[0] == "attn"                                   # the whole layer, for reference
    assert sum(k.count("+") == 0 and k.startswith("attn.h") for k in kinds) == n
    assert sum("+" in k for k in kinds) == n * (n - 1) // 2   # every pair
    assert sum(k.startswith("attn.-h") for k in kinds) == n    # all but one
    assert len(parts) == 1 + n + n * (n - 1) // 2 + n and all(p.layer == 0 for p in parts)


def test_head_ablation_zeroes_only_its_slice(tiny):
    from layermap.parts import head_parts

    model, _ = tiny
    o = model.model.layers[0].self_attn.o_proj
    seen = []
    h = o.register_forward_hook(lambda m, args, out: seen.append(args[0].detach().clone()))  # input as received
    try:
        logits(model)
        part = next(p for p in head_parts(model, [0]) if p.kind == "attn.h1")
        with ablate(part):
            logits(model)
    finally:
        h.remove()
    base, cut = seen
    d = model.config.hidden_size // model.config.num_attention_heads
    assert torch.all(cut[..., d : 2 * d] == 0)
    assert torch.equal(cut[..., :d], base[..., :d]) and torch.equal(cut[..., 2 * d :], base[..., 2 * d :])


def test_all_heads_off_equals_whole_attention_off(tiny):
    from layermap.parts import Part

    model, _ = tiny
    whole = find_parts(model)[0]
    n = model.config.num_attention_heads
    every = Part(0, "attn.all", whole.name, whole.module, heads=tuple(range(n)))
    with ablate(whole):
        a = logits(model)
    with ablate(every):
        b = logits(model)
    torch.testing.assert_close(a, b)


def test_head_ablation_restored_after_exit(tiny):
    from layermap.parts import head_parts

    model, _ = tiny
    base = logits(model)
    part = head_parts(model, [0])[1]
    with ablate(part):
        assert not torch.allclose(logits(model), base)
    assert torch.equal(logits(model), base)
