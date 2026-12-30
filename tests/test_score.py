import math

import numpy as np
import torch

from layermap.probes import ProbeItem
from layermap.score import bits_per_char, encode


def item(i, prompt, target):
    return ProbeItem(id=f"t{i}", skill="x", role="skill", prompt=prompt, target=target)


ITEMS = [item(0, "Bos días.", " Ben, grazas."), item(1, "", " A casa está preto do río."),
         item(2, "Choveu toda a noite e o vento soprou forte.", " Hoxe tamén.")]


def test_shape_and_positive(tiny):
    model, tok = tiny
    out = bits_per_char(model, tok, ITEMS)
    assert out.shape == (3,)
    assert np.all(np.isfinite(out)) and np.all(out > 0)


def test_prompt_not_scored(tiny):
    model, tok = tiny
    it = ITEMS[0]
    ids, n_prompt = encode(tok, it)
    with torch.no_grad():
        logits = model(torch.tensor([ids])).logits[0]
    logp = torch.log_softmax(logits[:-1].float(), -1)
    tgt = torch.tensor(ids[1:])
    nats = -logp[torch.arange(len(tgt)), tgt][n_prompt - 1:].sum().item()
    expected = nats / math.log(2) / len(it.target)
    assert abs(bits_per_char(model, tok, [it])[0] - expected) < 1e-4


def test_batch_equals_single(tiny):
    model, tok = tiny
    alone = bits_per_char(model, tok, [ITEMS[1]], batch_size=1)[0]
    batched = bits_per_char(model, tok, ITEMS, batch_size=3)[1]
    assert abs(alone - batched) < 1e-4


def test_long_prompt_truncated_left(tiny):
    model, tok = tiny
    long = item(9, "palabra " * 200, " Fin do texto.")
    ids, n_prompt = encode(tok, long, max_length=32)
    assert len(ids) <= 32
    assert tok.decode(ids[n_prompt:]).strip() == "Fin do texto."
    assert np.isfinite(bits_per_char(model, tok, [long], max_length=32)[0])


def test_deterministic(tiny):
    model, tok = tiny
    assert np.array_equal(bits_per_char(model, tok, ITEMS), bits_per_char(model, tok, ITEMS))


class _NoBos:
    """Wraps a tokenizer so that it adds no start token (like Qwen's)."""

    def __init__(self, tok):
        self.tok, self.bos_token_id, self.eos_token_id, self.pad_token_id = tok, None, 2, None

    def __call__(self, text, add_special_tokens=True):
        return self.tok(text, add_special_tokens=False)


def test_empty_prompt_without_bos(tiny):
    model, tok = tiny
    nobos = _NoBos(tok)
    it = item(5, "", " A casa está preto do río.")
    ids, n_prompt = encode(nobos, it)
    assert ids[0] == 2 and n_prompt == 1
    assert np.isfinite(bits_per_char(model, nobos, [it])[0])


def test_inputs_go_to_the_embedding_device(tiny, monkeypatch):
    # With a model split over devices, the first parameter need not sit where the inputs go.
    model, tok = tiny
    stray = torch.nn.Parameter(torch.empty(1, device="meta"))
    real = model.parameters
    monkeypatch.setattr(model, "parameters", lambda *a, **k: iter([stray, *real(*a, **k)]))
    out = bits_per_char(model, tok, ITEMS)
    assert np.all(np.isfinite(out))
