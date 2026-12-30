import torch
from transformers import AutoModelForCausalLM

from layermap.blend import blend_into, parse_blend

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def test_blend_is_a_weighted_average_of_every_weight():
    a = AutoModelForCausalLM.from_pretrained(TINY)
    b = AutoModelForCausalLM.from_pretrained(TINY)
    torch.manual_seed(0)
    with torch.no_grad():
        for p in b.parameters():
            p.add_(torch.randn_like(p))
    before = {k: v.clone() for k, v in a.state_dict().items()}
    n = blend_into(a, b, 0.25)
    assert n == len(list(a.parameters()))
    for k, v in a.state_dict().items():
        assert torch.allclose(v, 0.75 * before[k] + 0.25 * b.state_dict()[k], atol=1e-6), k


def test_blend_refuses_models_that_do_not_match():
    a = AutoModelForCausalLM.from_pretrained(TINY)
    b = torch.nn.Linear(2, 2)
    try:
        blend_into(a, b, 0.5)
    except ValueError as e:
        assert "do not match" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_parse_blend():
    assert parse_blend("google/gemma-4-E4B@11b8250ef59e:0.5") == ("google/gemma-4-E4B", "11b8250ef59e", 0.5)
    assert parse_blend("/tmp/m:0.3") == ("/tmp/m", None, 0.3)
