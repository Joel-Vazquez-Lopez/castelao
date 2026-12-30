import torch

from layermap.parts import find_parts
from layermap.train import (LoRALinear, add_lora, parse_max_memory, pick_parts, random_parts,
                            lora_state, remove_lora, text_chunks, train_steps)

IDS = torch.tensor([[1, 15, 200, 3000, 42, 7]])


def logits(model):
    with torch.no_grad():
        return model(IDS).logits.clone()


def test_lora_starts_as_identity():
    base = torch.nn.Linear(6, 4)
    lora = LoRALinear(base, rank=2, alpha=4)
    x = torch.randn(3, 6)
    torch.testing.assert_close(lora(x), base(x))
    assert [n for n, p in lora.named_parameters() if p.requires_grad] == ["A", "B"]


def test_add_lora_only_on_chosen_parts_and_remove_restores(tiny):
    model, _ = tiny
    before = logits(model)
    parts = find_parts(model)
    params = add_lora(model, [parts[1]], rank=2, alpha=4)       # layer 0 MLP only
    wrapped = [n for n, m in model.named_modules() if isinstance(m, LoRALinear)]
    assert wrapped and all(n.startswith("model.layers.0.mlp.") for n in wrapped)
    assert all(p.requires_grad for p in params)
    assert sum(p.requires_grad for p in model.parameters()) == len(params)   # everything else frozen
    torch.testing.assert_close(logits(model), before)          # B = 0, so no change yet
    remove_lora(model)
    assert not any(isinstance(m, LoRALinear) for m in model.modules())
    assert all(p.requires_grad for p in model.parameters())     # flags as they were
    assert torch.equal(logits(model), before)


def test_training_lowers_loss_and_moves_only_lora(tiny):
    model, tok = tiny
    frozen = {n: p.detach().clone() for n, p in model.named_parameters()}
    params = add_lora(model, [find_parts(model)[1]], rank=4, alpha=8)
    chunks = text_chunks(["Ola, que tal estás? " * 20] * 4, tok, seq_len=16)
    try:
        losses = train_steps(model, params, chunks, steps=30, lr=1e-2, batch_size=2)
        assert losses[-1] < losses[0]
        assert all(torch.equal(p, frozen[n]) for n, p in model.named_parameters() if n in frozen)
    finally:
        remove_lora(model)


def test_text_chunks_are_full_length(tiny):
    _, tok = tiny
    chunks = text_chunks(["un dous tres catro cinco seis sete oito"] * 10, tok, seq_len=8)
    assert chunks and all(len(c) == 8 for c in chunks)


def test_pick_and_random_parts(tiny):
    model, _ = tiny
    parts = find_parts(model)
    chosen = pick_parts(parts, "1:mlp,0:attn")
    assert [(p.layer, p.kind) for p in chosen] == [(1, "mlp"), (0, "attn")]
    r = random_parts(parts, k=1, kind="mlp", seed=0, exclude=chosen)
    assert len(r) == 1 and r[0].kind == "mlp" and r[0] not in chosen
    assert random_parts(parts, 1, "mlp", 0, chosen) == r      # same seed, same draw


def test_parse_max_memory():
    assert parse_max_memory("0=9GiB,1=14GiB,cpu=30GiB") == {0: "9GiB", 1: "14GiB", "cpu": "30GiB"}
    assert parse_max_memory(None) is None


def test_non_finite_loss_stops_training(tiny, monkeypatch):
    import pytest

    model, tok = tiny
    params = add_lora(model, [find_parts(model)[1]], rank=2, alpha=4)

    class Out:
        loss = torch.tensor(float("nan"), requires_grad=True)

    monkeypatch.setattr(model, "forward", lambda *a, **k: Out())
    try:
        with pytest.raises(RuntimeError, match="not finite"):
            train_steps(model, params, [[1, 2, 3, 4]] * 2, steps=3, lr=1e-3, batch_size=1)
    finally:
        monkeypatch.undo()
        remove_lora(model)


def test_checkpointing_gives_the_same_losses(tiny):
    from layermap.train import enable_checkpointing

    model, tok = tiny
    chunks = text_chunks(["Ola, que tal estás? " * 20] * 4, tok, seq_len=16)
    runs = []
    for ckpt in (False, True):
        params = add_lora(model, [find_parts(model)[1]], rank=4, alpha=8)
        if ckpt:
            enable_checkpointing(model)
        try:
            runs.append(train_steps(model, params, chunks, steps=3, lr=1e-2, batch_size=2, checkpointing=ckpt))
        finally:
            remove_lora(model)
            model.gradient_checkpointing_disable()
    assert runs[0] == runs[1]
    assert not model.training


def test_checkpointing_is_really_on(tiny):
    from layermap.train import enable_checkpointing

    model, tok = tiny
    counts = {}
    for ckpt in (False, True):
        calls = []
        # count starts: the recomputation stops early, once backward has what it needs
        h = model.model.layers[0].mlp.register_forward_pre_hook(lambda *a: calls.append(1))
        params = add_lora(model, [find_parts(model)[1]], rank=4, alpha=8)
        if ckpt:
            enable_checkpointing(model)
        try:
            train_steps(model, params, [[1, 2, 3, 4]] * 2, steps=1, lr=1e-3, batch_size=1, checkpointing=ckpt)
        finally:
            h.remove()
            remove_lora(model)
            model.gradient_checkpointing_disable()
        counts[ckpt] = len(calls)
    assert counts == {False: 1, True: 2}   # recomputed on the way back


def test_offloaded_parts_are_found():
    from layermap.train import offloaded

    assert offloaded({"model.embed": 0, "model.layers.0": 1}) == []
    assert offloaded({"model.embed": 0, "model.layers.0": "cpu", "lm_head": "disk"}) == ["model.layers.0", "lm_head"]
    assert offloaded(None) == []


def test_even_split_is_balanced_and_in_order():
    from transformers import AutoConfig, AutoModelForCausalLM

    from layermap.train import even_device_map

    cfg = AutoConfig.from_pretrained("hf-internal-testing/tiny-random-LlamaForCausalLM")
    cfg.num_hidden_layers = 8
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    dm = even_device_map(model, 2)
    assert set(dm.values()) == {0, 1}
    layer_dev = [dm[f"model.layers.{i}"] for i in range(8)]
    assert layer_dev == sorted(layer_dev)                      # GPU 0 first, then GPU 1
    names = {n for n, _ in model.named_parameters()}
    assert all(any(n == k or n.startswith(k + ".") for k in dm) for n in names)   # every weight placed


def test_load_lora_reproduces_trained_outputs(tiny, tmp_path):
    import json

    from layermap.train import load_lora

    model, tok = tiny
    parts = [find_parts(model)[1]]
    params = add_lora(model, parts, rank=4, alpha=8)
    for p in params:                       # make the adapter do something
        torch.nn.init.normal_(p, std=0.05)
    x = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        want = model(input_ids=x).logits
    torch.save(lora_state(model), tmp_path / "a.lora.pt")
    (tmp_path / "a.json").write_text(json.dumps({"parts": [f"{p.layer}:{p.kind}" for p in parts], "rank": 4, "alpha": 8}))
    remove_lora(model)
    with torch.no_grad():
        assert not torch.allclose(model(input_ids=x).logits, want)
    try:
        meta = load_lora(model, tmp_path / "a.lora.pt")
        with torch.no_grad():
            got = model(input_ids=x).logits
        assert meta["rank"] == 4
        assert torch.allclose(got, want)
        assert not any(p.requires_grad for p in model.parameters())
    finally:
        remove_lora(model)


def test_load_lora_strength_scales_the_change(tiny, tmp_path):
    import json

    from layermap.train import load_lora

    model, tok = tiny
    parts = [find_parts(model)[1]]
    x = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        plain = model(input_ids=x).logits
    params = add_lora(model, parts, rank=4, alpha=8)
    for p in params:
        torch.nn.init.normal_(p, std=0.05)
    with torch.no_grad():
        full = model(input_ids=x).logits
    torch.save(lora_state(model), tmp_path / "a.lora.pt")
    (tmp_path / "a.json").write_text(json.dumps({"parts": [f"{p.layer}:{p.kind}" for p in parts], "rank": 4, "alpha": 8}))
    remove_lora(model)
    got = {}
    for s in (0.0, 0.5, 1.0):
        try:
            meta = load_lora(model, tmp_path / "a.lora.pt", strength=s)
            with torch.no_grad():
                got[s] = model(input_ids=x).logits
            assert meta["strength"] == s
        finally:
            remove_lora(model)
    assert torch.allclose(got[0.0], plain, atol=1e-6)
    assert torch.allclose(got[1.0], full, atol=1e-6)
    assert not torch.allclose(got[0.5], plain) and not torch.allclose(got[0.5], full)
