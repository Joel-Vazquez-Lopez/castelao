import math
from pathlib import Path

import numpy as np
import torch

from layermap.measure import _mean_grad_norms, ablation_deltas, gradient_scores
from layermap.parts import find_parts
from layermap.probes import load_probes
from layermap.score import batch_target_nats, bits_per_char

PROBES = load_probes(str(Path(__file__).parent / "fixtures" / "probes"))


def test_ablation_shapes(tiny):
    model, tok = tiny
    parts = find_parts(model)
    out = ablation_deltas(model, tok, PROBES, parts, batch_size=4)
    assert set(out) == set(PROBES)
    d_s, d_c, base = out["gl_lang"]
    n_s = sum(i.role == "skill" for i in PROBES["gl_lang"])
    n_c = sum(i.role == "contrast" for i in PROBES["gl_lang"])
    assert d_s.shape == (n_s, len(parts)) and d_c.shape == (n_c, len(parts)) and base.shape == (n_s,)
    assert np.all(np.isfinite(d_s)) and np.any(d_s != 0)


def test_ablation_restores_model(tiny):
    model, tok = tiny
    items = PROBES["gl_lang"]
    before = bits_per_char(model, tok, items)
    ablation_deltas(model, tok, PROBES, find_parts(model))
    assert np.array_equal(before, bits_per_char(model, tok, items))


def test_gradient_positive_and_shape(tiny):
    model, tok = tiny
    parts = find_parts(model)
    out = gradient_scores(model, tok, PROBES, parts, batch_size=2)
    assert set(out) == set(PROBES)
    assert out["es_lang"].shape == (len(parts),)
    assert np.all(np.isfinite(out["es_lang"])) and np.all(out["es_lang"] > 0)


def test_gradient_leaves_no_trace(tiny):
    model, tok = tiny
    flags = {n: p.requires_grad for n, p in model.named_parameters()}
    gradient_scores(model, tok, PROBES, find_parts(model), batch_size=2)
    assert all(p.grad is None for p in model.parameters())
    assert {n: p.requires_grad for n, p in model.named_parameters()} == flags
    assert not model.training


def test_gradients_are_freed_during_backward(tiny, monkeypatch):
    # Holding every part's gradient at once costs as much memory as the weights (ran out on 2x T4).
    model, tok = tiny
    held, real = [], torch.Tensor.backward

    def backward(self, *a, **k):
        real(self, *a, **k)
        held.append(sum(p.grad is not None for p in model.parameters()))

    monkeypatch.setattr(torch.Tensor, "backward", backward)
    gradient_scores(model, tok, PROBES, find_parts(model), batch_size=2)
    assert held and max(held) == 0


def test_gradient_norms_match_autograd(tiny):
    model, tok = tiny
    parts = find_parts(model)
    items = PROBES["gl_lang"][:2]
    nats = batch_target_nats(model, tok, items, None)
    loss = (nats / torch.tensor([float(len(i.target)) for i in items]) / math.log(2)).sum()
    want = [math.sqrt(sum(float(g.pow(2).sum()) for g in torch.autograd.grad(loss, list(p.module.parameters()), retain_graph=True)))
            for p in parts]
    got = _mean_grad_norms(model, tok, items, parts, batch_size=2, max_length=None)
    np.testing.assert_allclose(got, want, rtol=1e-4)
