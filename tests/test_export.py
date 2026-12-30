import json

import pytest
import torch
from transformers import AutoModelForCausalLM

from layermap.parts import find_parts
from layermap.train import add_lora, lora_state, remove_lora

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def _trained_adapter(tmp_path):
    model = AutoModelForCausalLM.from_pretrained(TINY)
    parts = [find_parts(model)[1], find_parts(model)[0]]
    params = add_lora(model, parts, rank=4, alpha=8)
    for p in params:
        torch.nn.init.normal_(p, std=0.05)
    x = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        want = model(input_ids=x).logits
    torch.save(lora_state(model), tmp_path / "a.lora.pt")
    (tmp_path / "a.json").write_text(json.dumps({
        "parts": [f"{p.layer}:{p.kind}" for p in parts], "rank": 4, "alpha": 8,
        "model_id": TINY, "revision": "main"}))
    remove_lora(model)
    return x, want


def test_peft_export_gives_the_same_outputs(tmp_path):
    peft = pytest.importorskip("peft")
    from layermap.export import to_peft

    x, want = _trained_adapter(tmp_path)
    out = to_peft(tmp_path / "a.lora.pt", tmp_path / "peft")
    cfg = json.loads((out / "adapter_config.json").read_text())
    assert cfg["r"] == 4 and cfg["lora_alpha"] == 8 and cfg["peft_type"] == "LORA"
    base = AutoModelForCausalLM.from_pretrained(TINY)
    model = peft.PeftModel.from_pretrained(base, str(out))
    with torch.no_grad():
        got = model(input_ids=x).logits
        with model.disable_adapter():
            off = model(input_ids=x).logits
    assert torch.allclose(got, want, atol=1e-5)
    assert not torch.allclose(off, want, atol=1e-5)       # the switch: adapter off = original model
