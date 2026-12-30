import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from layermap.steer import language_directions, steering

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


@pytest.fixture(scope="module")
def tiny():
    tok = AutoTokenizer.from_pretrained(TINY)
    model = AutoModelForCausalLM.from_pretrained(TINY).eval()
    return model, tok


def test_one_direction_per_layer_pointing_toward_the_target(tiny):
    model, tok = tiny
    gl = ["Ola, como estás hoxe?", "Gústame moito traballar."]
    other = ["Olá, como estás hoje?", "Gosto muito de trabalhar."]
    d = language_directions(model, tok, gl, other, batch_size=2)
    n_layers = model.config.num_hidden_layers
    assert d.shape == (n_layers, model.config.hidden_size)
    # moving a Portuguese state by the direction brings it closer to the Galician mean
    from layermap.steer import mean_states

    g, o = mean_states(model, tok, gl, 2), mean_states(model, tok, other, 2)
    assert torch.allclose(o + d, g, atol=1e-5)


def test_strength_zero_changes_nothing_and_the_hook_is_removed(tiny):
    model, tok = tiny
    x = torch.tensor([[1, 2, 3, 4]])
    vec = torch.randn(model.config.hidden_size)
    with torch.no_grad():
        plain = model(input_ids=x).logits
        with steering(model, layer=1, vector=vec, strength=0.0):
            zero = model(input_ids=x).logits
        with steering(model, layer=1, vector=vec, strength=4.0):
            pushed = model(input_ids=x).logits
        after = model(input_ids=x).logits
    assert torch.allclose(zero, plain)
    assert not torch.allclose(pushed, plain)
    assert torch.allclose(after, plain)
